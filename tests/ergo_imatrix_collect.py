#!/usr/bin/env python3
"""Imatrix collection for the Amazon Ergo iQ-MLX pack.

The imatrix is the per-INPUT-channel mean-squared activation, `sum(x^2)/rows` over
the calibration corpus, keyed by SOURCE checkpoint weight name (the contract
`tests/dsv4_imatrix.py` states and both Qwen collectors keep): an error dW_j in
input channel j contributes `dW_j^2 * E[x_j^2]` to the output, so the channel
weight IS the mean-squared activation — no square rooting.

Ergo needs three things the Qwen collectors do not:

1.  **transformers has Ergo but no mxfp4 path for it.** `ErgoExperts` declares plain
    `nn.Parameter` up/down projections, so the packed FP4+e8m0 checkpoint has to be
    dequantized before the module sees it. A full dequant is 2.2 TB, so this streams
    ONE layer at a time: build on `torch.device("meta")`, materialize layer N on the
    accelerator, load and dequant its experts, run, free. Peak resident is one layer
    (~35 GB) plus the embedding/lm_head tables.

2.  **The checkpoint's names are not transformers'.** Only one key of 1275 overlaps.
    `NAME_MAP` below is the whole translation, including the two transposes:
    `gate_kernel` ships [hidden, experts] against the module's [experts, hidden], and
    both routed banks ship transposed (`is_transposed=True` on ErgoExperts).

3.  **The routed experts' two projections have DIFFERENT input channels.** Inside
    `ErgoExperts.forward`, `up_proj` consumes the expert input `x` (hidden_size wide)
    and `down_proj` consumes the post-`relu2` intermediate (moe_intermediate_size
    wide). So the imatrix entry for a bank is [E * in_dim] with each projection's own
    in_dim, accumulated per expert from the tokens the router actually sent it —
    "a busy expert keeps its larger vote", normalized by the LAYER's token count.

`ErgoExperts.forward` is replaced by an instrumented copy that does the same math and
records the two accumulators; `--self-test` asserts the instrumented forward returns
bit-identical output to the original before any statistics are trusted.

    venv/bin/python tests/ergo_imatrix_collect.py \
        --src /Volumes/wdexternal/Ergo-mxfp4 --out imatrix.safetensors \
        --max-tokens 160000 --seq-len 4096

    venv/bin/python tests/ergo_imatrix_collect.py --self-test   # no weights needed
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_iq_allocate import ROUTED, dequant_mxfp4_np, read_headers  # noqa: E402

# checkpoint name -> (transformers state-dict key, transform)
# Transforms: None | "T" (2-D transpose) | "bank_up" | "bank_down"
NAME_MAP = {}
for _n in range(64):
    L, P = f"layers.{_n}", f"model.layers.{_n}"
    NAME_MAP.update({
        f"{L}.attention.wqkv.weight":            (f"{P}.self_attn.qkv_proj.weight", None),
        f"{L}.attention.wo.weight":              (f"{P}.self_attn.o_proj.weight", None),
        f"{L}.attention.q_norm.weight":          (f"{P}.self_attn.q_norm.weight", None),
        f"{L}.attention.k_norm.weight":          (f"{P}.self_attn.k_norm.weight", None),
        f"{L}.attention_norm.weight":            (f"{P}.input_layernorm.weight", None),
        f"{L}.post_attention_norm.weight":       (f"{P}.post_attention_layernorm.weight", None),
        f"{L}.ffn_norm.weight":                  (f"{P}.pre_feedforward_layernorm.weight", None),
        f"{L}.post_ffn_norm.weight":             (f"{P}.post_feedforward_layernorm.weight", None),
        f"{L}.post_attention_residual.scale":    (f"{P}.attention_residual_gate.weight", None),
        f"{L}.post_ffn_residual.scale":          (f"{P}.feedforward_residual_gate.weight", None),
        f"{L}.feed_forward.gate_kernel":         (f"{P}.mlp.gate.linear.weight", "T"),
        f"{L}.feed_forward.router_bias":         (f"{P}.mlp.gate.e_score_correction_bias", None),
        f"{L}.feed_forward.shared_up_proj":      (f"{P}.mlp.shared_experts.up_proj.weight", None),
        f"{L}.feed_forward.shared_down_proj":    (f"{P}.mlp.shared_experts.down_proj.weight", None),
        f"{L}.feed_forward.expert_output_norm.scale": (f"{P}.mlp.experts.post_expert_norm.weight", None),
        f"{L}.feed_forward.shared_expert_output_norm.scale": (f"{P}.mlp.shared_experts.norm.weight", None),
    })
    if _n == 0:   # num_dense_blocks = 1: layer 0 carries the dense FFN
        NAME_MAP[f"{L}.feed_forward.up.weight"] = (f"{P}.mlp.up_proj.weight", None)
        NAME_MAP[f"{L}.feed_forward.down.weight"] = (f"{P}.mlp.down_proj.weight", None)
    else:         # routed MXFP4 banks; the _scale sibling is consumed at dequant
        NAME_MAP[f"{L}.feed_forward.up_proj"] = (f"{P}.mlp.experts.up_proj", "bank_up")
        NAME_MAP[f"{L}.feed_forward.down_proj"] = (f"{P}.mlp.experts.down_proj", "bank_down")
NAME_MAP.update({
    "tok_embeddings.weight": ("model.embed_tokens.weight", None),
    "output.weight":         ("lm_head.weight", None),
    "norm.weight":           ("model.norm.weight", None),
})

# Which source weights get an imatrix entry, and over how many input channels.
# The router is deliberately absent: `gate_kernel` ships transposed, so its
# contraction axis is not the checkpoint's last dim, and at 0.132 B parameters
# pinned at 4-bit its contribution to the objective is noise. It converts
# uncalibrated, and says so.
COLLECT_2D = ("attention.wqkv.weight", "attention.wo.weight",
              "feed_forward.shared_up_proj", "feed_forward.shared_down_proj",
              "feed_forward.up.weight", "feed_forward.down.weight",
              "output.weight")


def sliding_causal_mask(seq, window, device):
    """Additive [1,1,seq,seq] mask: 0 where j<=i and j>i-window, finfo.min elsewhere.

    `finfo.min` rather than -inf: a fully-masked row would softmax to NaN. No row in a
    causal band is fully masked, but the guard costs nothing.
    """
    i = torch.arange(seq, device=device)[:, None]
    j = torch.arange(seq, device=device)[None, :]
    allowed = (j <= i) & (j > i - window)
    m = torch.zeros(seq, seq, device=device, dtype=torch.float32)
    m.masked_fill_(~allowed, torch.finfo(torch.float32).min)
    return m.view(1, 1, seq, seq)


class Stats:
    """sum(x^2) per input channel, plus the row count that produced it.

    A 2-D weight accumulates one [in_dim] vector. A routed bank accumulates
    [E, in_dim] — one row per expert, fed only by the tokens the router sent it —
    so "a busy expert keeps its larger vote" and the layer's total row count is
    what normalizes it.
    """

    def __init__(self):
        self.acc = {}        # source name -> np.f32 [in_dim], a 2-D weight
        self.bank = {}       # source name -> [np.f32 (E, in_dim), np.f64 (E,) counts]
        self.rows = {}       # source name -> float, tokens forwarded
        self._bank_dev = {}  # source name -> [torch (E,in) on device, torch (E,) counts]

    def observe(self, name, x, per_expert=None, n_experts=None):
        """x: [*, in_dim] tensor. per_expert: expert id per row, or None for 2-D.

        A bank accumulates on the ACCELERATOR and is flushed once per layer. Doing
        the transfer per expert instead would be ~256 syncs x 63 layers x every
        window — hundreds of thousands of round trips for 12 MB of statistics.
        """
        xf = x.detach().float().reshape(-1, x.shape[-1])
        if xf.shape[0] == 0:
            return
        if per_expert is None:
            sq = (xf * xf).sum(0).cpu().numpy().astype(np.float32)
            self.acc[name] = self.acc.get(name, np.zeros_like(sq)) + sq
            self.rows[name] = self.rows.get(name, 0.0) + xf.shape[0]
            return
        pe = per_expert.reshape(-1)
        d = self._bank_dev.get(name)
        if d is None:
            d = (torch.zeros(n_experts, xf.shape[1], dtype=torch.float32, device=xf.device),
                 torch.zeros(n_experts, dtype=torch.float32, device=xf.device))
            self._bank_dev[name] = d
        d[0].index_add_(0, pe, xf * xf)
        d[1].index_add_(0, pe, torch.ones_like(pe, dtype=torch.float32))

    def flush_banks(self):
        """Move the device accumulators into numpy. Called once per layer."""
        for name, (acc, cnt) in self._bank_dev.items():
            a, c = self.bank.get(name, (None, None))
            if a is None:
                a = np.zeros(acc.shape, dtype=np.float32)
                c = np.zeros(acc.shape[0], dtype=np.float64)
            a += acc.cpu().numpy()
            c += cnt.cpu().numpy().astype(np.float64)
            self.bank[name] = (a, c)
        self._bank_dev.clear()

    def finalize(self):
        """({source name: np.f32}, {source name + '.rows': np.f32 [E]}).

        Values are mean-squared activations, `sum(x^2)/rows`, per the contract
        tests/dsv4_imatrix.py states. A 2-D weight divides by its own row count.
        A bank divides EVERY expert by the layer's total slot count, not by each
        expert's own — that is what keeps a busy expert's larger vote larger, which
        is the whole point of weighting per expert. Banks are concatenated
        [E * in_dim], expert e's channels at [e*in_dim, (e+1)*in_dim) — the
        Flash-Next convention the allocator reads.
        """
        out = {k: (v / max(self.rows.get(k, 0.0), 1.0)).astype(np.float32)
               for k, v in self.acc.items()}
        side = {}
        for k, (acc, cnt) in self.bank.items():
            out[k] = (acc / max(float(cnt.sum()), 1.0)).reshape(-1).astype(np.float32)
            side[k + ".rows"] = cnt.astype(np.float32)
        return out, side


def instrument_experts(cls, stats, names):
    """Replace ErgoExperts.forward with a copy that records the two accumulators.

    Same math as transformers 5.26's, plus `sum(x^2)` for up_proj's input (the expert
    input x, hidden_size wide) and for down_proj's input (the post-relu2
    intermediate, moe_intermediate_size wide). Verified bit-identical by --self-test.

    `names` is a mutable {"up": source_name, "down": source_name} so the caller can
    re-point it at each layer without re-patching the class.
    """
    orig = cls.forward

    def slab(self, param, e, attr):
        """One expert's weights copied into a standalone buffer.

        MPSGraph refuses `x @ bank[e]` for most e on a bank whose storage is larger
        than INT_MAX elements — e=0 and e=255 happen to work and e=1..128 all fail,
        so it is a view/offset bug in the graph compiler, not an overflow we can
        reason our way out of. Copying the slice into its own allocation (offset 0,
        67 MB for a 8192x4096 bf16 expert) compiles fine, and the buffer is reused
        across experts so there is no allocation churn."""
        buf = getattr(self, attr, None)
        src = param[e]
        if buf is None or buf.shape != src.shape or buf.dtype != src.dtype:
            buf = torch.empty(src.shape, dtype=src.dtype, device=src.device)
            # a non-persistent BUFFER, so free()'s pass over layer.buffers() reclaims
            # it with the rest of the layer instead of leaking 134 MB per layer
            self.register_buffer(attr, buf, persistent=False)
        buf.copy_(src)
        return buf

    def forward(self, hidden_states, top_k_index, top_k_weights):
        num_tokens, num_top_k = top_k_index.shape
        proj_out = hidden_states.new_zeros(num_tokens, num_top_k, hidden_states.size(-1))
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        up_name, dn_name = names["up"], names["down"]
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            x = hidden_states[token_idx]
            if os.environ.get("ERGODEBUG") and int(expert_idx) == 0:
                print(f"    DBG hs={tuple(hidden_states.shape)} x={tuple(x.shape)} "
                      f"up={tuple(self.up_proj.shape)} up.dtype={self.up_proj.dtype} "
                      f"x.dtype={x.dtype} e={int(expert_idx)}", flush=True)
            if stats is not None:
                stats.observe(up_name, x,
                              per_expert=torch.full((x.shape[0],), int(expert_idx),
                                                    device=x.device, dtype=torch.long),
                              n_experts=self.num_experts)
            act = self.act_fn(x @ slab(self, self.up_proj, int(expert_idx), "_up_slab"))
            if stats is not None:
                stats.observe(dn_name, act,
                              per_expert=torch.full((act.shape[0],), int(expert_idx),
                                                    device=act.device, dtype=torch.long),
                              n_experts=self.num_experts)
            proj_out[token_idx, top_k_pos] = act @ slab(self, self.down_proj,
                                                        int(expert_idx), "_dn_slab")
        expert_ids = top_k_index.reshape(-1).clamp(max=self.num_experts - 1)
        proj_out = self._apply_post_expert_norm(proj_out.view(num_tokens * num_top_k, -1), expert_ids)
        final = (proj_out.view(num_tokens, num_top_k, -1) * top_k_weights.unsqueeze(-1)).sum(1)
        return final.to(hidden_states.dtype)

    cls.forward = forward
    return orig


def self_test():
    """The instrumented forward must return bit-identical output to the original."""
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoExperts
    cfg = ErgoConfig(num_experts=8, hidden_size=64, moe_intermediate_size=32,
                     num_experts_per_tok=2, moe_routed_scaling_factor=2.8284271247461903)
    torch.manual_seed(0)
    ex = ErgoExperts(cfg)
    with torch.no_grad():
        ex.up_proj.normal_(0, 0.02)
        ex.down_proj.normal_(0, 0.02)
        ex.post_expert_norm.weight.normal_(1, 0.01)
    x = torch.randn(37, 64)
    idx = torch.randint(0, 8, (37, 2))
    w = torch.rand(37, 2)
    ref = ex(x, idx, w).clone()

    stats = Stats()
    orig = instrument_experts(ErgoExperts, stats,
                              {"up": "layers.1.feed_forward.up_proj",
                               "down": "layers.1.feed_forward.down_proj"})
    got = ex(x, idx, w).clone()
    ErgoExperts.forward = orig
    same = torch.equal(ref, got)
    print(f"{'PASS' if same else 'FAIL'} instrumented forward is bit-identical")
    stats.flush_banks()          # banks land on the device until flushed
    up = stats.bank.get("layers.1.feed_forward.up_proj")
    dn = stats.bank.get("layers.1.feed_forward.down_proj")
    routed = torch.unique(idx).numel()
    ok_b = up is not None and dn is not None
    print(f"{'PASS' if ok_b else 'FAIL'} both banks accumulated "
          f"(up {up[0].shape if ok_b else None}, down {dn[0].shape if ok_b else None}, "
          f"{routed} distinct experts routed)")
    tot_up = float(up[0].sum()) if ok_b else 0.0
    tot_dn = float(dn[0].sum()) if ok_b else 0.0
    hit_up = int((up[1] > 0).sum()) if ok_b else 0
    print(f"       sum(x^2) up={tot_up:.4f} over {hit_up} experts, down={tot_dn:.4f} "
          f"(down differs: post-relu2 intermediate, not the input)")
    # The band must actually bind. `sdpa_attention_forward` never reads
    # `sliding_window`, so this mask is the ONLY thing enforcing Ergo's local window;
    # for the last position i=S-1 the allowed j are (S-1-W, S-1]. Perturb strictly
    # outside it and the output must not move; perturb inside and it must.
    S, W = 64, 16
    m = sliding_causal_mask(S, W, torch.device("cpu"))
    torch.manual_seed(1)
    q = torch.randn(1, 1, S, 32)
    k = torch.randn(1, 1, S, 32)
    v = torch.randn(1, 1, S, 32)

    def attn(vv):
        a = (q @ k.transpose(2, 3)) / (32 ** 0.5) + m
        return torch.softmax(a, dim=-1, dtype=torch.float32) @ vv

    base = attn(v)[0, 0, S - 1]
    v_out = v.clone(); v_out[:, :, :S - W - 1] += 100.0        # outside the band
    v_in = v.clone(); v_in[:, :, S - 1 - W // 2] += 100.0      # inside the band
    out_ok = bool(torch.allclose(base, attn(v_out)[0, 0, S - 1], atol=1e-4))
    in_ok = bool(not torch.allclose(base, attn(v_in)[0, 0, S - 1], atol=1e-3))
    print(f"{'PASS' if out_ok else 'FAIL'} band binds: tokens outside the window "
          f"do not move the last position")
    print(f"{'PASS' if in_ok else 'FAIL'} band passes: tokens inside it do")

    ok = (same and ok_b and hit_up == routed and abs(tot_up - tot_dn) > 1e-6
          and out_ok and in_ok)
    print("\nALL SELF-TESTS PASS" if ok else "\nSELF-TESTS FAILED")
    return 0 if ok else 1


def swebench_parquet(glob_dir, limit=300):
    """Real SWE-bench Lite issue text + patches, read from parquet.

    The house `swebench_rows()` globs Arrow IPC out of the old `datasets` cache; the
    repo now ships parquet, so that reader finds nothing and returns [] silently —
    which would degrade the `code` and `prose` slices to repo sources without saying
    so. Same three columns the slices consume: problem_statement, patch, test_patch.
    """
    import glob

    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(os.path.join(glob_dir, "*.parquet"))):
        t = pq.read_table(f)
        rows.extend(t.select(["problem_statement", "patch", "test_patch"]).to_pylist())
        if len(rows) >= limit:
            break
    return rows[:limit]


def build_windows(tok, src, args, rng):
    """Calibration windows as a list of [seq_len] LongTensors.

    The house corpus (tests/qwen38_imatrix_collect.py) is model-agnostic and
    reusable: real captured tool traffic, repo sources, SWE-bench patches and
    generated arithmetic, rendered through the model's OWN chat template. For a
    reasoning/code-quality pack the mix is weighted toward `agent` and `code` —
    those two slices are what the 2-bit experts actually have to carry.

    `--holdout` collects on the HELD-OUT half instead, so a battery scored against
    this file is not scoring the imatrix on documents it was fit to.
    """
    import pathlib

    import qwen38_imatrix_collect as corpus

    sweb = []
    if getattr(args, "swebench", None):
        try:
            sweb = swebench_parquet(args.swebench, 300)
            print(f"  swebench: {len(sweb)} rows from {args.swebench}", flush=True)
        except Exception as e:                                # noqa: BLE001
            print(f"  swebench parquet unreadable ({type(e).__name__}); "
                  f"trying the house arrow cache", flush=True)
    if not sweb:
        try:
            sweb = corpus.swebench_rows(limit=300)
            print(f"  swebench: {len(sweb)} rows from the house arrow cache", flush=True)
        except Exception as e:                                # noqa: BLE001
            print(f"  swebench unavailable ({type(e).__name__}); code/prose fall back "
                  f"to repo sources only", flush=True)
    traffic = []
    tf = pathlib.Path(corpus.__file__).resolve().parent.parent / "src/fixtures/tool_traffic.jsonl"
    if tf.exists():
        traffic = [json.loads(l) for l in tf.read_text().splitlines() if l.strip()][:600]

    w = args.weights
    docs = []
    if w["agent"]:
        docs += corpus.slice_agent(tok, rng, traffic, sweb, w["agent"])
    if w["code"]:
        docs += corpus.slice_code(tok, rng, sweb, w["code"])
    if w["prose"]:
        docs += corpus.slice_prose(tok, rng, sweb, w["prose"])
    if w["math"]:
        docs += corpus.slice_math(tok, rng, w["math"])
    docs = corpus.split_docs(docs, holdout=args.holdout)
    print(f"  corpus: {len(docs)} documents "
          f"({ {k: v for k, v in w.items() if v} }, holdout={args.holdout})", flush=True)

    seq = args.seq_len
    windows, buf = [], []
    for d in docs:
        # the house slices return RENDERED TEXT through the model's own chat template,
        # not token ids — tokenize here
        if isinstance(d, str):
            ids = tok(d, add_special_tokens=False)["input_ids"]
        elif isinstance(d, (list, tuple)):
            ids = list(d)
        else:
            ids = list(d["input_ids"])
        buf += list(ids)
        while len(buf) >= seq:
            windows.append(buf[:seq])
            buf = buf[seq:]
            if len(windows) * seq >= args.max_tokens:
                break
        if len(windows) * seq >= args.max_tokens:
            break
    if buf and not windows:
        windows.append((buf + [0] * seq)[:seq])
    windows = windows[:max(1, args.max_tokens // seq)]
    print(f"  {len(windows)} windows of {seq} = {len(windows)*seq} tokens", flush=True)
    return [torch.tensor(w, dtype=torch.long) for w in windows]


def synthetic_windows(n, seq, vocab, seed=0):
    """Smoke input: random token ids. Exercises the streaming machinery, not the model."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (seq,), generator=g) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/Volumes/wdexternal/Ergo-mxfp4")
    ap.add_argument("--out", required=False)
    ap.add_argument("--max-tokens", type=int, default=160_000)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--layers", type=int, nargs="+", help="smoke: only these layer numbers")
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic tokens instead of the corpus (machinery check only)")
    ap.add_argument("--weights", default="agent=200,code=300,prose=100,math=50",
                    help="per-slice document counts; reasoning/code focus = agent+code heavy")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--swebench", default="/Volumes/NVME/ergo/swebench/data",
                    help="dir of SWE-bench Lite parquet; the house arrow cache is the fallback")
    ap.add_argument("--holdout", action="store_true",
                    help="collect on the HELD-OUT half instead (diagnostic only)")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.out:
        ap.error("--out is required unless --self-test")

    from safetensors.numpy import save_file
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoExperts

    src = Path(os.path.expanduser(a.src))
    cfg = ErgoConfig.from_pretrained(str(src))
    headers = read_headers(src)
    dev = torch.device(a.device)
    dtype = torch.bfloat16
    # The house corpus slices call rng.randrange / rng.sample — stdlib random, not a
    # numpy Generator.
    import random
    rng = random.Random(a.seed)

    stats = Stats()
    names = {"up": None, "down": None}          # re-pointed per layer
    instrument_experts(ErgoExperts, stats, names)

    t0 = time.time()
    # ErgoExperts declares its banks with a bare `torch.empty(...)`, so they take the
    # DEFAULT dtype — float32 unless told otherwise — and then `x @ up_proj[e]` fails
    # against the bf16 activation. The modules that genuinely want f32 (the router's
    # ErgoLinearWithFP32Output, both residual gates, the expert norms) name their
    # dtype explicitly and are unaffected.
    _prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = ErgoForCausalLM(cfg)
    finally:
        torch.set_default_dtype(_prev_dtype)
    print(f"built on meta: {sum(p.numel() for p in model.parameters())/1e12:.3f} T params",
          flush=True)

    # ---- checkpoint -> module translation ----
    rev = {v[0]: (k, v[1]) for k, v in NAME_MAP.items()}
    NPDT = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "U32": np.uint32}

    def read_src(ckpt_name, expert0=0, n_experts=None):
        """Raw checkpoint tensor, optionally a range of experts.

        The routed banks are 4.3 GB each; reading a whole one per 16-expert chunk
        would be 16x the I/O for nothing, so the expert range is a byte slice."""
        path, dt, shape, off, nbytes = headers[ckpt_name]
        if expert0 or n_experts is not None:
            E = shape[0]
            n = E if n_experts is None else min(n_experts, E - expert0)
            per = nbytes // E
            off += expert0 * per
            nbytes = n * per
            shape = (n,) + tuple(shape[1:])
        with open(path, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        assert len(raw) == nbytes, f"{ckpt_name}: short read"
        return np.frombuffer(raw, dtype=NPDT[dt]).reshape(shape), dt

    def to_torch(arr, dt):
        """Widen to f32 on the CPU; the CALLER casts to the destination param's own
        dtype. Ergo keeps some tensors f32 on purpose (both residual gates, the four
        norms per layer, the expert norms) and rounding those through bf16 on the way
        in would quietly change the forward."""
        if dt == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr))

    def fill_bank(param_up, param_dn, ckpt_up, ckpt_dn, chunk=16):
        """Dequant a routed MXFP4 bank pair into the module's params, expert by expert.

        The checkpoint stores both banks transposed against the module
        (`is_transposed=True` on ErgoExperts), and a full bank is 34 GB as f32, so
        this never materializes one: chunk experts, dequant, transpose, cast, copy.
        """
        E = param_up.shape[0]
        for e0 in range(0, E, chunk):
            n = min(chunk, E - e0)
            b_up, _ = read_src(ckpt_up, e0, n)
            s_up, _ = read_src(ckpt_up + "_scale", e0, n)
            b_dn, _ = read_src(ckpt_dn, e0, n)
            s_dn, _ = read_src(ckpt_dn + "_scale", e0, n)
            du = dequant_mxfp4_np(b_up, s_up)          # [n, moe_inter, hidden]
            dd = dequant_mxfp4_np(b_dn, s_dn)          # [n, hidden, moe_inter]
            # copy_ casts to the param's own dtype; the banks are bf16 under the
            # default set above the meta build.
            param_up[e0:e0 + n].copy_(torch.from_numpy(
                np.ascontiguousarray(du.transpose(0, 2, 1))))
            param_dn[e0:e0 + n].copy_(torch.from_numpy(
                np.ascontiguousarray(dd.transpose(0, 2, 1))))
            del du, dd

    def materialize(i):
        """Bring layers[i] off meta and fill every weight it owns from the checkpoint."""
        layer = model.model.layers[i]
        layer.to_empty(device=dev)
        prefix = f"model.layers.{i}."
        for pname, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
            hit = rev.get(prefix + pname)
            if hit is None or hit[1] in ("bank_up", "bank_down"):
                continue                       # banks are filled below, both at once
            ck, tr = hit
            arr, dt = read_src(ck)
            if tr == "T":
                arr = arr.T
            tgt = layer
            for part in pname.split(".")[:-1]:
                tgt = getattr(tgt, part)
            leaf = pname.split(".")[-1]
            cur = getattr(tgt, leaf)
            t = to_torch(arr, dt).to(dev)
            if isinstance(cur, torch.nn.Parameter):
                cur.data = t.to(cur.dtype)
            else:
                cur.copy_(t.to(cur.dtype))
        if cfg.mlp_layer_types[i] == "sparse":
            ex = layer.mlp.experts
            names["up"] = f"layers.{i}.feed_forward.up_proj"
            names["down"] = f"layers.{i}.feed_forward.down_proj"
            fill_bank(ex.up_proj.data, ex.down_proj.data,
                      f"layers.{i}.feed_forward.up_proj",
                      f"layers.{i}.feed_forward.down_proj")
        return layer

    def free(layer):
        """Drop this layer's accelerator tensors so the next one fits.

        `set_data` rejects a meta tensor outright ("incompatible tensor type"), so the
        release is an empty tensor on the SAME device — which does drop the storage
        (67 MB -> 0.016 MB on a 4096x4096 probe). Each layer is materialized exactly
        once, so there is nothing to cache between windows.
        """
        for p in list(layer.parameters()) + list(layer.buffers()):
            p.data = torch.empty(0, device=p.device, dtype=p.dtype)

    # ---- tail hooks: every quantizable 2-D weight is an nn.Linear subclass ----
    TAIL = (("self_attn.qkv_proj", "attention.wqkv.weight"),
            ("self_attn.o_proj", "attention.wo.weight"),
            ("mlp.shared_experts.up_proj", "feed_forward.shared_up_proj"),
            ("mlp.shared_experts.down_proj", "feed_forward.shared_down_proj"),
            ("mlp.up_proj", "feed_forward.up.weight"),
            ("mlp.down_proj", "feed_forward.down.weight"))

    def hook_tail(layer, i):
        hs = []
        for mod_path, ck_suffix in TAIL:
            ck = f"layers.{i}.{ck_suffix}"
            if ck not in headers:
                continue
            mod = layer
            for part in mod_path.split("."):
                mod = getattr(mod, part)
            hs.append(mod.register_forward_pre_hook(
                lambda _m, args, _n=ck: stats.observe(_n, args[0]) if args else None))
        return hs

    # ---- resident parts ----
    model.model.embed_tokens.to_empty(device=dev)
    arr, dt = read_src("tok_embeddings.weight")
    et = model.model.embed_tokens.weight
    # F32 in the checkpoint, but the reference pack is bf16: land it in the param's
    # own dtype rather than pinning f32 and doubling the resident hidden states.
    et.data = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=et.dtype)
    model.model.norm.to_empty(device=dev)
    arr, dt = read_src("norm.weight")
    nw = model.model.norm.weight
    nw.data = to_torch(arr, dt).to(dev, dtype=nw.dtype)
    # `to_empty` would leave inv_freq UNINITIALIZED: it is computed from the config in
    # __init__, and under torch.device("meta") that computation produced a meta tensor
    # which to_empty then filled with garbage. Build it for real instead.
    from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding
    model.model.rotary_emb = ErgoRotaryEmbedding(config=cfg).to(dev)
    # MPS has no float64 and ErgoRotaryEmbedding computes freqs in double. The rope
    # math is tiny ([seq, head_dim/2]) and happens twice — once per layer_type, not
    # per layer — so do it on the CPU and move the cos/sin back.
    _rope_fwd = ErgoRotaryEmbedding.forward

    def _rope_cpu(self, x, position_ids, layer_type):
        out = _rope_fwd(self, x.cpu(), position_ids.cpu(), layer_type)
        if isinstance(out, tuple):
            return tuple(o.to(x.device) for o in out)
        return out.to(x.device)

    ErgoRotaryEmbedding.forward = _rope_cpu
    print(f"resident parts loaded, {time.time()-t0:.0f}s", flush=True)

    # ---- corpus ----
    if a.smoke:
        windows = synthetic_windows(2, min(a.seq_len, 512), cfg.vocab_size, a.seed)
        print(f"SMOKE: {len(windows)} synthetic windows", flush=True)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(src))
        w = {}
        for part in a.weights.split(","):
            k, _, v = part.partition("=")
            w[k.strip()] = int(v)
        a.weights = w
        windows = build_windows(tok, src, a, rng)
    seq = windows[0].shape[0]

    with torch.no_grad():
        H = [model.model.embed_tokens(w_[None].to(dev)).to(dev) for w_ in windows]
    print(f"embedded {len(H)} windows of {seq} -> "
          f"{sum(h.numel()*h.element_size() for h in H)/1e9:.2f} GB resident, "
          f"{time.time()-t0:.0f}s", flush=True)

    # ---- masks and rope: both depend only on (seq_len, layer_type), so 2 of each ----
    pos = torch.arange(seq, device=dev).unsqueeze(0)
    # transformers' masking utils return None for BOTH layer types here (no padding,
    # no cache), and `sdpa_attention_forward` — the implementation that resolves once
    # the model is built — never reads `sliding_window`: ErgoAttention passes it down
    # and sdpa swallows it into **kwargs. Left alone, the 60 local layers would attend
    # over the whole sequence instead of their 512-token window, and nothing would
    # error. Causality is fine (`is_causal` covers it); the window is not. Build the
    # banded mask explicitly and hand it to sdpa, which then sets is_causal=False and
    # applies the additive mask.
    win = getattr(cfg, "sliding_window", None) or getattr(cfg, "local_attention_window", 0)
    masks = {"full_attention": None}
    if win:
        masks["sliding_attention"] = sliding_causal_mask(seq, win, dev)
    print(f"masks: full=None (is_causal) | sliding=band({win}) "
          f"{tuple(masks['sliding_attention'].shape) if win else ''}", flush=True)
    rope = {lt: model.model.rotary_emb(H[0], pos, lt)
            for lt in getattr(model.model.rotary_emb, "rope_type", ("full_attention",))}
    print(f"masks+rope built, {time.time()-t0:.0f}s", flush=True)

    # ---- LAYER-MAJOR streaming ----
    # Materialize each layer ONCE and run every window through it. Window-major
    # would re-read the 584 GB source per window: 39 windows x 64 layers is
    # 22.8 TB of I/O (~42 h), against one 584 GB pass (~1.1 h) here. The only cost
    # is holding the hidden states, 2.6 GB for 160K tokens at 8192 wide bf16.
    want = sorted(set(a.layers)) if a.layers else list(range(cfg.num_hidden_layers))
    for n_done, i in enumerate(want, 1):
        layer = materialize(i)
        hs = hook_tail(layer, i)
        lt = cfg.layer_types[i]
        with torch.no_grad():
            for j in range(len(H)):
                H[j] = layer(H[j], attention_mask=masks.get(lt),
                             position_embeddings=rope.get(lt), cache=None,
                             position_ids=pos)
        stats.flush_banks()
        for h in hs:
            h.remove()
        free(layer)
        got = sorted(k for k in stats.acc if k.startswith(f"layers.{i}."))
        bank = sorted(k for k in stats.bank if k.startswith(f"layers.{i}."))
        print(f"  layer {i:2d}/{want[-1]} [{lt[:5]}] {time.time()-t0:.0f}s "
              f"tail={len(got)} banks={len(bank)}", flush=True)

    # ---- lm_head: its input is the final normed hidden, so the imatrix needs no
    # GEMM at all — projecting 160K rows through a 262144-wide head would be 3.4e14
    # FLOPs for statistics that are already in H. ----
    with torch.no_grad():
        Hf = [model.model.norm(h) for h in H]
    stride = max(1, len(Hf) // 64)
    for h in Hf[::stride]:
        stats.observe("output.weight", h)
    print(f"lm_head input stats from {len(Hf[::stride])} positions", flush=True)

    arrays, side = stats.finalize()
    meta = {
        "source": str(src),
        "seed": str(a.seed),
        "seq_len": str(seq),
        "total_tokens": str(len(windows) * seq),
        # safetensors metadata values must all be STRINGS; a dict here raises
        # "argument 'metadata': 'dict' object is not an instance of 'str'" — after
        # the whole collection has run, which is the worst possible time to find out.
        "composition": json.dumps(a.weights),
        "values": "mean-squared activation per INPUT channel (sum(x^2)/rows)",
        "keys": "SOURCE checkpoint weight names",
        "banks": "routed banks are [E * in_dim], expert e at [e*in_dim,(e+1)*in_dim); "
                 "up_proj's input is hidden_size, down_proj's is the post-relu2 "
                 "moe_intermediate — different widths, accumulated separately",
        "streaming": "layer-major: each layer materialized once, all windows run "
                     "through it, hidden states resident between layers",
        "holdout": f"collected on split_docs(holdout={a.holdout})",
        "layers": str(want),
    }
    out = Path(os.path.expanduser(a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({**{k: v for k, v in arrays.items()}, **side}, str(out), metadata=meta)
    print(f"\nwrote {out}: {len(arrays)} weight entries + {len(side)} .rows sidecars, "
          f"{out.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s")
    zero = [k for k, v in arrays.items() if not float(np.abs(v).sum())]
    if zero:
        print(f"  !! {len(zero)} entries accumulated nothing: {zero[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
