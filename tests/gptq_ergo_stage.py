#!/usr/bin/env python3
"""GPTQ expert-bank staging for the Ergo pack.

Streams the source model layer by layer (the ergo_imatrix_collect machinery),
captures per-expert Hessians H = X^T X for the routed up/down banks, runs GPTQ
per expert at the pack's allocated width, and writes the resulting MLX affine
triples as one safetensors per layer under --stage-dir:

    layers.<i>.feed_forward.up_proj.{weight,scales,biases}
    layers.<i>.feed_forward.down_proj.{weight,scales,biases}

tests/convert_ergo_weights.py --gptq-stage <dir> then consumes them instead of
round-to-nearest while it builds the pack.

    venv/bin/python tests/gptq_ergo_stage.py --src /Volumes/wdexternal/Ergo-mxfp4 \
        --alloc alloc.json --stage-dir /Volumes/NVME/ergo/gptq-stage \
        --max-tokens 2048 --seq-len 512

    ... --layers 0 1 2 3      # smoke: a few layers
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# ergo_iq_allocate is numpy-only; torch and the collector (which imports it) are
# imported INSIDE main() after the GPTQ pool is forked from a clean parent.
from ergo_iq_allocate import dequant_mxfp4_np, read_headers  # noqa: E402

GPTQ_BLOCK = 128
GPTQ_DAMP = 0.01


class HessianStats:
    """Per-expert H = sum(x x^T), accumulated on the accelerator, flushed per layer."""

    def __init__(self):
        self.H = {}          # source name -> {expert: host np.f32 [in, in]}
        self._dev = {}       # source name -> {expert: torch f32 [in, in] on device}

    def observe(self, name, x, per_expert, n_experts):
        # Bucket rows by expert with ONE host sync per call (the counts): the
        # per-expert unique().tolist() loop synced the MPS queue per expert
        # per window and wedged the calibration for hours on layer 1.
        import torch
        xf = x.detach().float().reshape(-1, x.shape[-1])
        if xf.shape[0] == 0:
            return
        pe = per_expert.reshape(-1)
        d = self._dev.setdefault(name, {})
        counts = torch.bincount(pe, minlength=n_experts).tolist()
        xs = xf[torch.argsort(pe, stable=True)]
        at = 0
        for e, cnt in enumerate(counts):
            if cnt:
                seg = xs[at:at + cnt]
                h = seg.T @ seg
                d[e] = d[e] + h if e in d else h
            at += cnt

    def flush(self):
        for name, experts in self._dev.items():
            out = self.H.setdefault(name, {})
            for e, h in experts.items():
                hn = h.cpu().numpy().astype(np.float32)
                out[e] = out[e] + hn if e in out else hn
        self._dev.clear()

    def take_layer(self, i):
        """Pop the layer's Hessians: {'up': {e: H}, 'down': {e: H}}."""
        got = {"up": {}, "down": {}}
        for name in list(self.H):
            if not name.startswith(f"layers.{i}."):
                continue
            kind = "up" if name.endswith("up_proj") else "down"
            got[kind] = self.H.pop(name)
        return got


def _inv_chol(H, damp=GPTQ_DAMP):
    # f32-accumulated Hessians can be indefinite by rounding; escalate the
    # jitter until the Cholesky succeeds instead of losing the whole run.
    d = np.diag(H).mean()
    d = d if d > 0 else 1.0
    eye = np.eye(H.shape[0], dtype=H.dtype)
    last = None
    for scale in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        try:
            L = np.linalg.cholesky(H + (damp * d * scale) * eye)
            break
        except np.linalg.LinAlgError as e:
            last = e
    else:
        raise last
    Li = np.linalg.inv(L)
    Hinv = Li.T @ Li
    return np.linalg.cholesky(Hinv).T


def gptq_quant(W, H, bits, gs, blocksize=GPTQ_BLOCK):
    """GPTQ for one expert weight W [out, in] under Hessian H [in, in]."""
    out, inn = W.shape
    W = W.astype(np.float32).copy()
    Q = np.zeros_like(W)
    Hinv = _inv_chol(H.astype(np.float64)).astype(np.float32)
    Wg = W.reshape(out, inn // gs, gs)
    mx_ = Wg.max(-1)
    mn = Wg.min(-1)
    scale = np.where((mx_ - mn) == 0, 1e-8, (mx_ - mn) / (2**bits - 1)).astype(np.float32)
    # Round (scale, bias) to the stored bf16 dtype BEFORE quantizing: the pack
    # stores bf16 sides, and quantizing against unrounded f32 sides then
    # rounding them for storage hands back a systematic ~0.5% error (the house
    # rule the converter's weighted quantizer already follows).
    scale = (_bf16_bits(scale).astype(np.uint32) << 16).view(np.float32)
    mn = (_bf16_bits(mn).astype(np.uint32) << 16).view(np.float32)
    scale = np.repeat(scale, gs, axis=1)
    mn = np.repeat(mn, gs, axis=1)
    qmax = 2**bits - 1
    for i1 in range(0, inn, blocksize):
        i2 = min(i1 + blocksize, inn)
        W1 = W[:, i1:i2].copy()
        Err = np.zeros_like(W1)
        H1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            d = H1[i, i]
            q = np.clip(np.rint((w - mn[:, i1 + i]) / scale[:, i1 + i]), 0, qmax)
            dq = q * scale[:, i1 + i] + mn[:, i1 + i]
            Q[:, i1 + i] = dq
            err = (w - dq) / d
            W1[:, i + 1:] -= np.outer(err, H1[i, i + 1:])
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return Q


def _affine_triple(W, bits, gs):
    from convert_dsv4_weights import mlx_affine_quant
    return mlx_affine_quant(W, bits, group_size=gs)


def _attach(name, shape, dtype):
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    return np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf), shm


def _bf16_bits(x):
    """f32 -> bf16 bits, round-to-nearest-even (MLX's cast)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _numpy_affine(W, bits, gs):
    """f32 [out,in] -> packed u32, bf16 scale bits, bf16 bias bits (group-wise)."""
    out, inn = W.shape
    Wg = W.reshape(out, inn // gs, gs)
    mx_ = Wg.max(-1)
    mn = Wg.min(-1)
    scale = np.where((mx_ - mn) == 0, 1e-8, (mx_ - mn) / (2**bits - 1)).astype(np.float32)
    scale = (_bf16_bits(scale).astype(np.uint32) << 16).view(np.float32)
    mn = (_bf16_bits(mn).astype(np.uint32) << 16).view(np.float32)
    q = np.clip(np.rint((Wg - mn[..., None]) / scale[..., None]), 0, 2**bits - 1).astype(np.uint32)
    qf = (q * scale[..., None] + mn[..., None]).reshape(out, inn)
    # pack along the input dim exactly like mlx: a little-endian bitstream, so
    # 3-bit values cross u32 word boundaries
    q = q.reshape(out, inn)
    if 32 % bits == 0:
        v = 32 // bits
        packed = np.zeros((out, inn // v), dtype=np.uint32)
        for j in range(v):
            packed |= q.reshape(out, -1, v)[..., j] << (j * bits)
    else:
        bitarr = np.zeros((out, inn * bits), dtype=np.uint8)
        for k in range(bits):
            bitarr[:, k::bits] = (q >> k) & 1
        packed = np.packbits(bitarr, axis=1, bitorder="little").view(np.uint32).reshape(out, -1)
    return packed, _bf16_bits(scale), _bf16_bits(mn)


def _gptq_worker(task):
    """One expert, numpy only: never touches torch, MLX or Metal."""
    h_name, h_shape, w_name, w_shape, s_name, s_shape, bits, gs, pos, e = task
    H3, sh1 = _attach(h_name, h_shape, "float32")
    W8, sh2 = _attach(w_name, w_shape, "uint8")
    S8, sh3 = _attach(s_name, s_shape, "uint8")
    W = dequant_mxfp4_np(W8[e][None], S8[e][None])[0]
    try:
        Q = gptq_quant(W, H3[pos], bits, gs)
    except np.linalg.LinAlgError:
        Q = W  # pathological Hessian: round-to-nearest beats losing the bank
    pw, ps, pb = _numpy_affine(Q, bits, gs)
    sh1.close(); sh2.close(); sh3.close()
    return e, (pw, ps, pb)


def gptq_bank(w_blk, w_sc, Hs, bits, gs, pool):
    """All experts of one bank -> concatenated raw triples.

    The Hessians and the source bank go through shared memory (tens of GB per
    bank: pickling them per task would be most of the runtime) and the pool was
    forked from a clean pre-torch parent, so the children never touch MPS."""
    from multiprocessing import shared_memory
    E = w_blk.shape[0]
    experts = sorted(Hs)
    segs = []
    def new_seg(shape, dtype):
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        segs.append(shm)
        return shm, np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    h_shape = (len(experts),) + Hs[experts[0]].shape
    h_shm, h_buf = new_seg(h_shape, np.float32)
    for pos, e in enumerate(experts):  # fill without a second 68 GB stack
        h_buf[pos] = Hs[e]
    w_shm, w_buf = new_seg(w_blk.shape, np.uint8)
    w_buf[:] = w_blk
    s_shm, s_buf = new_seg(w_sc.shape, np.uint8)
    s_buf[:] = w_sc
    h_name, w_name, s_name = h_shm.name, w_shm.name, s_shm.name
    w_shape, s_shape = w_blk.shape, w_sc.shape
    tasks = [(h_name, h_shape, w_name, w_shape, s_name, s_shape, bits, gs, pos, e)
             for pos, e in enumerate(experts)]
    if pool is not None:
        res = dict(pool.map(_gptq_worker, tasks))
    else:
        res = dict(_gptq_worker(t) for t in tasks)
    for shm in segs:
        shm.close(); shm.unlink()
    ws, ss, bs = [], [], []
    for e in range(E):
        if e not in res:
            W = dequant_mxfp4_np(w_blk[e][None], w_sc[e][None])[0]
            res[e] = _numpy_affine(W, bits, gs)
        w, s, b = res[e]
        ws.append(w)
        ss.append(s)
        bs.append(b)
    # U16 for the bf16 scales/biases: safetensors.numpy cannot read BF16 back, and
    # the converter only forwards the raw bytes.
    return (("U32", np.stack(ws).shape, np.stack(ws).tobytes()),
            ("U16", np.stack(ss).shape, np.stack(ss).tobytes()),
            ("U16", np.stack(bs).shape, np.stack(bs).tobytes()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/Volumes/wdexternal/Ergo-mxfp4")
    ap.add_argument("--alloc", required=True)
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--layers", type=int, nargs="+")
    ap.add_argument("--weights", default="agent=200,code=300,prose=100,math=50")
    ap.add_argument("--swebench", default="/Volumes/NVME/ergo/swebench/data")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()

    from convert_dsv4_weights import write_safetensors_raw
    import multiprocessing as mp
    # SPAWN, not fork: forking after torch/MPS/Accelerate are up deadlocks the
    # children in BLAS, and forking BEFORE Metal is initialized deadlocks the
    # parent's first MPS copy instead. Spawned workers are fresh processes that
    # only ever touch numpy; Hessians and weights reach them through shared
    # memory (pickling 68 GB per bank would dominate the runtime).
    pool = mp.get_context("spawn").Pool(a.jobs) if a.jobs > 1 else None
    import torch
    from ergo_imatrix_collect import (
        NAME_MAP, build_windows, instrument_experts, sliding_causal_mask,
    )
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoExperts, ErgoRotaryEmbedding

    src = Path(os.path.expanduser(a.src))
    stage = Path(a.stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    cfg = ErgoConfig.from_pretrained(str(src))
    headers = read_headers(src)
    alloc = json.load(open(a.alloc))["allocation"]
    dev = torch.device(a.device)
    rng = random.Random(a.seed)

    stats = HessianStats()
    names = {"up": None, "down": None}
    instrument_experts(ErgoExperts, stats, names)

    t0 = time.time()
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = ErgoForCausalLM(cfg)
    finally:
        torch.set_default_dtype(_prev)

    rev = {v[0]: (k, v[1]) for k, v in NAME_MAP.items()}
    NPDT = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "U32": np.uint32}

    def read_src(ckpt_name, expert0=0, n_experts=None):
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
        if dt == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr))

    def fill_bank(param_up, param_dn, ckpt_up, ckpt_dn, chunk=16):
        E = param_up.shape[0]
        for e0 in range(0, E, chunk):
            n = min(chunk, E - e0)
            b_up, _ = read_src(ckpt_up, e0, n)
            s_up, _ = read_src(ckpt_up + "_scale", e0, n)
            b_dn, _ = read_src(ckpt_dn, e0, n)
            s_dn, _ = read_src(ckpt_dn + "_scale", e0, n)
            du = dequant_mxfp4_np(b_up, s_up)
            dd = dequant_mxfp4_np(b_dn, s_dn)
            param_up[e0:e0 + n].copy_(torch.from_numpy(np.ascontiguousarray(du.transpose(0, 2, 1))))
            param_dn[e0:e0 + n].copy_(torch.from_numpy(np.ascontiguousarray(dd.transpose(0, 2, 1))))
            del du, dd

    def materialize(i):
        layer = model.model.layers[i]
        layer.to_empty(device=dev)
        prefix = f"model.layers.{i}."
        for pname, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
            hit = rev.get(prefix + pname)
            if hit is None or hit[1] in ("bank_up", "bank_down"):
                continue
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
                      names["up"], names["down"])
        return layer

    def free(layer):
        for p in list(layer.parameters()) + list(layer.buffers()):
            p.data = torch.empty(0, device=p.device, dtype=p.dtype)

    # root embed only (the final norm and lm_head are never needed: calibration
    # stops at the last layer's output)
    model.model.embed_tokens.to_empty(device=dev)
    arr, dt = read_src("tok_embeddings.weight")
    et = model.model.embed_tokens.weight
    et.data = torch.from_numpy(np.array(arr, copy=True)).to(dev, dtype=et.dtype)
    model.model.rotary_emb = ErgoRotaryEmbedding(config=cfg).to(dev)
    _rope_fwd = ErgoRotaryEmbedding.forward

    def _rope_cpu(self, x, position_ids, layer_type):
        out = _rope_fwd(self, x.cpu(), position_ids.cpu(), layer_type)
        if isinstance(out, tuple):
            return tuple(o.to(x.device) for o in out)
        return out.to(x.device)

    ErgoRotaryEmbedding.forward = _rope_cpu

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
    pos = torch.arange(seq, device=dev).unsqueeze(0)
    win = getattr(cfg, "sliding_window", None) or getattr(cfg, "local_attention_window", 0)
    masks = {"full_attention": None}
    if win:
        masks["sliding_attention"] = sliding_causal_mask(seq, win, dev)
    rope = {lt: model.model.rotary_emb(H[0], pos, lt)
            for lt in getattr(model.model.rotary_emb, "rope_type", ("full_attention",))}
    print(f"windows: {len(windows)} x {seq} tokens; ready {time.time()-t0:.0f}s", flush=True)

    want = sorted(set(a.layers)) if a.layers else list(range(cfg.num_hidden_layers))
    for i in want:
        # A staged layer still has to run: the hidden states advance through
        # every layer in order, so skipping the forward would feed the next
        # layer raw embeddings and corrupt its Hessians. Only the GPTQ (and
        # the write) is skipped for an already-staged layer.
        staged = (stage / f"layers.{i}.safetensors").exists()
        layer = materialize(i)
        lt = cfg.layer_types[i]
        with torch.no_grad():
            for j in range(len(H)):
                H[j] = layer(H[j], attention_mask=masks.get(lt),
                             position_embeddings=rope.get(lt), cache=None,
                             position_ids=pos)
        stats.flush()
        free(layer)
        got = stats.take_layer(i)
        if staged:
            print(f"layer {i:2d}: already staged, forward only", flush=True)
            continue
        out = {}
        for kind, tname in (("up", names["up"]), ("down", names["down"])):
            if not got[kind]:
                print(f"  !! layer {i} {kind}: no Hessians", flush=True)
                continue
            bits = alloc[tname]["bits"]
            gs = alloc[tname]["group_size"]
            w_blk, _ = read_src(tname)
            w_sc, _ = read_src(tname + "_scale")
            tq = time.time()
            wt, st, bt = gptq_bank(w_blk, w_sc, got[kind], bits, gs, pool)
            del w_blk, w_sc
            k = f"layers.{i}.feed_forward.{'up_proj' if kind == 'up' else 'down_proj'}"
            out[k + ".weight"], out[k + ".scales"], out[k + ".biases"] = wt, st, bt
            print(f"  layer {i:2d} {kind} {bits}x{gs}: GPTQ {time.time()-tq:.0f}s", flush=True)
        write_safetensors_raw(str(stage / f"layers.{i}.safetensors"), out)
        print(f"layer {i:2d} [{lt[:5]}] done, {time.time()-t0:.0f}s", flush=True)
    if pool is not None:
        pool.close(); pool.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
