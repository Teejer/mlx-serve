#!/usr/bin/env python3
"""Per-weight error measurement + greedy bit allocation for the Amazon Ergo iQ-MLX pack.

Same two-phase split as `qwen38_iq_allocate.py`, so the expensive half runs once:

  measure   For every quantizable weight, quantize a sample at each candidate
            (bits, group_size) with `weighted_affine_quant` (tests/dsv4_imatrix.py —
            the measured, mx.quantize-byte-compatible implementation) and record the
            imatrix-weighted reconstruction error, scaled back to the full tensor.

  allocate  Spend a byte budget greedily: start every free weight at the floor and
            repeatedly buy the upgrade with the best error-reduction-per-byte until
            the budget runs out. Re-runnable at a new budget in seconds.

Ergo differs from the Qwen family in three ways this file has to absorb:

1.  The routed experts are STACKED MXFP4 banks, not bf16 2-D weights.
    `layers.N.feed_forward.{up,down}_proj` ship as uint8 nibble pairs
    ([256, 4096, 4096] and [256, 8192, 2048]) with a sibling `_scale` tensor holding
    e8m0 exponents (2^(u8-127)) every 32 values along the input dim. Measuring one
    means dequantizing a SAMPLE of experts — a full bank is 256 x 4096 x 8192 f32 =
    34 GB, so `--experts` and `--rows` bound it and the error is scaled back by the
    sampled fraction.

2.  Their imatrix entry is therefore per-expert-concatenated, [E * in_dim], expert
    e's channels at [e*in_dim, (e+1)*in_dim) — the Flash-Next convention — with a
    `.rows` sidecar recording tokens-routed-per-expert.

3.  The tail guard is structural, not measured. `src/plugins/AGENTS.md`: "uniform
    <=2-bit experts to the LAST layer cause agent loops (4-bit tail fixes it)". The
    last `--tail-layers` routed banks are PINNED at 4-bit/gs-64 before the greedy
    walk starts, so the budget spends what is left on the layers that measurably
    benefit. That is the reasoning/code-quality lever this pack is built around.

The objective (`--objective`, default rel) divides each tensor's weighted error
by its own weighted signal energy before weighting by size: activation scale is not
uniform with depth, and the ABSOLUTE objective is dominated by the late layers.

  venv/bin/python tests/ergo_iq_allocate.py measure  --src <mxfp4 dir> \
      --imatrix im.safetensors --out err.json
  python3 tests/ergo_iq_allocate.py allocate --errors err.json --budget-gb 400 \
      --tail-layers 2 --tail-width 4x64 --out alloc.json
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv4_imatrix import weighted_affine_quant  # noqa: E402
from convert_dsv4_weights import bf16_to_f32  # noqa: E402

DEFAULT_SRC = "/Volumes/wdexternal/Ergo-mxfp4"
GROUP_SIZES = (64, 128)
# `dsv4_imatrix.pack_bits` implements 2/3/4/8 (plus a 5/6 branch). 5/6 keep the
# spec-decode verify lanes; nothing in this pack asks for them, so the candidate
# set stays 2/3/4 and the floor is 2.
BIT_WIDTHS = (2, 3, 4)
CANDIDATES = ()

# transformers/integrations/mxfp4.py: FP4 nibbles, low nibble first.
FP4_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

# layers.N.feed_forward.{up,down}_proj are the stacked routed banks; the sibling
# *_scale holds their e8m0 exponents. Layer 0 instead carries the dense
# {up,down}.weight (first_dense_intermediate_size), and shared_{up,down}_proj are
# the always-on shared expert. None of those three are routed.
ROUTED = re.compile(r"^layers\.(\d+)\.feed_forward\.(up|down)_proj$")


def set_bit_widths(widths):
    global BIT_WIDTHS, CANDIDATES
    BIT_WIDTHS = tuple(widths)
    CANDIDATES = tuple(sorted(
        ((b, g) for b in BIT_WIDTHS for g in GROUP_SIZES),
        key=lambda bg: bg[0] + 32.0 / bg[1]))


set_bit_widths(BIT_WIDTHS)


def cand_key(bits, gs):
    return f"{bits}x{gs}"


def width(key):
    b, g = key.split("x")
    return (int(b), int(g))


def bytes_for(params, bits, gs):
    """Exactly what the converter writes: packed weights + bf16 scales + bf16 biases."""
    return params * (bits * 8 + 256 // gs) // 64


# ============================================================
# Weight inventory
# ============================================================

def classify(name):
    """(class, quantizable, pinned) for a SOURCE weight name.

    Pinned = starts at 4-bit/gs-64 and is not a candidate for further upgrade: the
    attention projections (wqkv/wo, 9.7 GB of cheap insurance across 64 layers) and
    the router. Everything that is not a 2-D weight or a routed bank — every norm,
    every `*_residual.scale`, `router_bias`, the per-expert output norms — is dense
    and passes through at source precision.

    `tok_embeddings.weight` is quantizable but NOT calibratable: it is gather-read,
    so no activation flows through it as a matmul input and the collector never sees
    it. It measures (and converts) under uniform channel weights."""
    if ROUTED.match(name):
        return "routed_expert", True, False
    # The e8m0 exponents beside a routed bank are CONSUMED by the dequant and never
    # written: 33.8 GB of them. Counting them in the dense residue would charge the
    # budget for bytes the converter drops. The other `*_residual.scale` /
    # `*_output_norm.scale` tensors are real and do pass through.
    if name.endswith("_scale") and ROUTED.match(name[: -len("_scale")]):
        return "mxfp4_scale", False, False
    if name.endswith("_scale"):
        return "dense", False, False
    if name == "tok_embeddings.weight":
        return "embed", True, False
    if name == "output.weight":
        return "lm_head", True, False
    if name == "norm.weight":
        return "dense", False, False
    if ".attention." in name:
        if name.endswith(("wqkv.weight", "wo.weight")):
            return "attn", True, True                       # PINNED at 4/64
        return "dense", False, False                        # q_norm / k_norm
    if ".feed_forward." in name:
        if name.endswith("gate_kernel"):
            # DENSE, not quantized. The router picks the top-k experts, so its 4-bit
            # quantization was a routing-quality risk — and it was uncalibrated (absent
            # from the imatrix, so it missed the whole measure/allocate pipeline and got
            # a default width). At ~1 MB/layer, dense bf16 at source precision is cheap
            # insurance; the dequantized 4-bit values were never the original anyway.
            return "router", False, False
        if name.endswith(("shared_up_proj", "shared_down_proj")):
            return "shared_expert", True, False
        if name.endswith(("feed_forward.up.weight", "feed_forward.down.weight")):
            return "dense_ffn", True, False                 # layer 0 only
    return "dense", False, False


def read_headers(src):
    """{name: (shard, dtype, shape, byte_offset_in_data, nbytes)} over every shard."""
    src = Path(src)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(weight_map.values())):
        path = src / shard
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen))
        data_off = 8 + hlen
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            out[name] = (str(path), meta["dtype"], tuple(meta["shape"]),
                         data_off + begin, end - begin)
    return out


def _read_at(path, off, nbytes):
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    assert len(raw) == nbytes, f"{path}: short read at {off}"
    return raw


def dequant_mxfp4_np(blocks, scales):
    """numpy twin of scripts/convert_ergo_weights.py:dequant_mxfp4.

    blocks (E, out, in/2) uint8 nibble pairs + scales (E, out, in/32) uint8 e8m0
    -> (E, out, in) float32. Low nibble first, per transformers/integrations/mxfp4.py.
    """
    lo = FP4_VALUES[(blocks & 0xF).astype(np.int32)]
    hi = FP4_VALUES[(blocks >> 4).astype(np.int32)]
    e = np.stack([lo, hi], axis=-1).reshape(blocks.shape[0], blocks.shape[1], -1)
    exp = scales.astype(np.float32) - 127.0
    # The broadcast leaves (E, out, in/32, 32); collapse it back to (E, out, in).
    # scripts/convert_ergo_weights.py:dequant_mxfp4 forgets this reshape, so it
    # hands mx.quantize a 4-D matrix whose last dim is 32 and dies on group_size 64.
    return (e.reshape(*e.shape[:2], -1, 32) * np.exp2(exp)[..., None]).reshape(*e.shape)


def read_bank_sample(entry, scale_entry, experts, rows, seed):
    """A dequantized sample of a routed MXFP4 bank: (n_e, rows, in_dim) f32.

    Rows are sampled inside each expert because a full expert is out_dim x in_dim
    f32 (4096 x 8192 = 134 MB) and the metric is a mean over output rows."""
    _, _, bshape, boff, _ = entry
    _, _, sshape, soff, _ = scale_entry
    E, out_dim, cols = bshape
    in_dim = cols * 2
    assert sshape == (E, out_dim, in_dim // 32), f"scale {sshape} vs bank {bshape}"
    rng = random.Random(seed)
    e_idx = sorted(rng.sample(range(E), min(experts, E)))
    r_idx = sorted(rng.sample(range(out_dim), min(rows, out_dim)))
    row_bytes = cols                       # one packed row of one expert
    expert_stride = out_dim * row_bytes
    out = np.empty((len(e_idx), len(r_idx), in_dim), dtype=np.float32)
    for i, e in enumerate(e_idx):
        # the whole expert's nibble rows for the sampled output rows, then its scales
        blk = np.frombuffer(_read_at(entry[0], boff + e * expert_stride,
                                     out_dim * row_bytes), dtype=np.uint8)
        blk = blk.reshape(out_dim, cols)[r_idx]
        sc = np.frombuffer(_read_at(scale_entry[0], soff + e * out_dim * (in_dim // 32),
                                    out_dim * (in_dim // 32)), dtype=np.uint8)
        sc = sc.reshape(out_dim, in_dim // 32)[r_idx]
        out[i] = dequant_mxfp4_np(blk[None], sc[None])[0]
    return out, e_idx, in_dim


def read_rows(entry, row_idx):
    """Read only the sampled OUTPUT rows of a 2-D weight, as f32 [len(row_idx), in].

    Ergo ships `tok_embeddings.weight` as F32 and everything else quantizable as
    BF16; both are read here and widened to f32 for the search."""
    path, dtype, shape, off, _ = entry
    assert dtype in ("BF16", "F32") and len(shape) == 2, f"{path}: unexpected {dtype} {shape}"
    in_dim = shape[1]
    itemsize = 2 if dtype == "BF16" else 4
    row_bytes = in_dim * itemsize
    buf = np.empty((len(row_idx), in_dim), dtype=np.uint16 if itemsize == 2 else np.float32)
    with open(path, "rb") as f:
        for i, r in enumerate(sorted(row_idx)):
            f.seek(off + r * row_bytes)
            raw = f.read(row_bytes)
            assert len(raw) == row_bytes, f"{path}: short row read at {r}"
            buf[i] = np.frombuffer(raw, dtype=np.uint16 if itemsize == 2 else np.float32)
    return bf16_to_f32(buf) if itemsize == 2 else buf


# ============================================================
# measure
# ============================================================

_JOB = {}


def _init_worker(headers, imatrix_path, rows, experts, seed, widths):
    set_bit_widths(widths)
    _JOB["headers"] = headers
    _JOB["rows"] = rows
    _JOB["experts"] = experts
    _JOB["seed"] = seed
    # numpy ShardReader, not mx.load: this pool is forked, and a forked child that
    # touches an initialized MLX state parks forever (0% CPU, every worker hung).
    if imatrix_path and imatrix_path != "none":
        from convert_dsv4_weights import ShardReader
        r = ShardReader(imatrix_path)
        _JOB["im"] = {n: r.read(n)[0] for n in r.names()}
    else:
        _JOB["im"] = {}


def _measure_one(name):
    headers = _JOB["headers"]
    cls, quantizable, _ = classify(name)
    entry = headers[name]
    _, dtype, shape, _, _ = entry
    seed = hash((_JOB["seed"], name)) & 0xFFFFFFFF

    if cls == "routed_expert":
        scale_entry = headers.get(name + "_scale")
        assert scale_entry is not None, f"{name}: no _scale sibling"
        E, out_dim, cols = shape
        in_dim = cols * 2
        w, e_idx, in_dim = read_bank_sample(entry, scale_entry,
                                            _JOB["experts"], _JOB["rows"], seed)
        n_e, n_rows = len(e_idx), w.shape[1]
        params = E * out_dim * in_dim
        # per-expert-concatenated imatrix [E * in_dim]; take the sampled experts' slices
        im = _JOB["im"].get(name)
        if im is None:
            ch = np.ones((n_e, in_dim), dtype=np.float32)
            calibrated = False
        else:
            assert im.shape == (E * in_dim,), f"{name}: imatrix {im.shape} != ({E * in_dim},)"
            ch = im.reshape(E, in_dim)[e_idx].astype(np.float32)
            calibrated = True
        # weighted_affine_quant is 2-D; measure each sampled expert under its own
        # channels and average the RELATIVE error (scale-free across experts).
        errs, rels = {}, {}
        scale_back = params / (n_e * n_rows * in_dim)
        for bits, gs in CANDIDATES:
            if in_dim % gs != 0:
                continue
            tot, nrm = 0.0, 0.0
            for i in range(n_e):
                _, st = weighted_affine_quant(w[i], bits, gs, ch[i], return_stats=True)
                tot += st["weighted_err"]
                nrm += st["weighted_rel_err"]
            errs[cand_key(bits, gs)] = tot * scale_back
            rels[cand_key(bits, gs)] = nrm / n_e
        return name, {"shape": [E, out_dim, in_dim], "params": params, "bank": True,
                      "calibrated": calibrated, "err": errs, "rel": rels}

    out_dim, in_dim = shape
    n_rows = min(_JOB["rows"], out_dim)
    rng = random.Random(seed)
    row_idx = rng.sample(range(out_dim), n_rows)
    w = read_rows(entry, row_idx)
    im = _JOB["im"].get(name)
    if im is None:
        ch = np.ones(in_dim, dtype=np.float32)
        calibrated = False
    else:
        assert im.shape == (in_dim,), f"{name}: imatrix {im.shape} != ({in_dim},)"
        ch = im.astype(np.float32)
        calibrated = True
    errs, rels = {}, {}
    for bits, gs in CANDIDATES:
        if in_dim % gs != 0:
            continue
        _, st = weighted_affine_quant(w, bits, gs, ch, return_stats=True)
        errs[cand_key(bits, gs)] = st["weighted_err"] * (out_dim / n_rows)
        rels[cand_key(bits, gs)] = st["weighted_rel_err"]
    return name, {"shape": list(shape), "params": out_dim * in_dim, "bank": False,
                  "calibrated": calibrated, "err": errs, "rel": rels}


def cmd_measure(args):
    set_bit_widths(int(b) for b in args.bits.split(","))
    headers = read_headers(args.src)
    todo, dense_bytes, skipped = [], 0, {}
    for name, (_, dtype, shape, _, nbytes) in sorted(headers.items()):
        cls, quantizable, _ = classify(name)
        if cls == "mxfp4_scale":
            continue                                  # consumed by the dequant, never written
        if not quantizable:
            dense_bytes += nbytes
            skipped[cls] = skipped.get(cls, 0) + nbytes
            continue
        if cls == "routed_expert":
            todo.append(name)
        elif len(shape) == 2 and shape[1] % 64 == 0:
            todo.append(name)
        else:
            dense_bytes += nbytes
            skipped[cls] = skipped.get(cls, 0) + nbytes

    print(f"{len(todo)} quantizable weights, dense residue {dense_bytes/1e9:.3f} GB "
          f"({ {k: round(v/1e9, 3) for k, v in skipped.items()} })", flush=True)

    t0 = time.time()
    results = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(args.jobs, initializer=_init_worker,
                  initargs=(headers, args.imatrix, args.rows, args.experts,
                            args.seed, BIT_WIDTHS)) as pool:
        for i, (name, rec) in enumerate(pool.imap_unordered(_measure_one, todo, chunksize=1), 1):
            results[name] = rec
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)

    uncal = [n for n, r in results.items() if not r["calibrated"]]
    out = {
        "src": args.src,
        "imatrix": args.imatrix,
        "sample_rows": args.rows,
        "sample_experts": args.experts,
        "dense_bytes": dense_bytes,
        "uncalibrated": uncal,
        "weights": results,
    }
    Path(os.path.expanduser(args.out)).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} — {len(results)} weights, {len(uncal)} uncalibrated, "
          f"{time.time()-t0:.0f}s", flush=True)


# ============================================================
# allocate
# ============================================================

def objective_table(rec, mode):
    """`abs` is the raw imatrix-weighted squared error; `rel` divides by the
    tensor's own signal energy first, then scales by parameter count — scale-free
    with depth, still size-aware. Default rel, as in the Qwen allocator."""
    if mode == "abs":
        return rec["err"]
    return {k: v * rec["params"] for k, v in rec["rel"].items()}


def cmd_allocate(args):
    data = json.loads(Path(os.path.expanduser(args.errors)).read_text())
    weights = data["weights"]
    measured = sorted({int(k.split("x")[0]) for rec in weights.values() for k in rec["err"]})
    set_bit_widths(measured)
    for rec in weights.values():
        rec["err"] = objective_table(rec, args.objective)
    budget = int(args.budget_gb * 1e9)
    floor = (args.floor_bits, args.floor_group)
    pin = width(args.tail_width)

    # The agent-loop guard: the LAST --tail-layers routed banks start at the pin and
    # are not upgrade candidates. Structural, decided before anything is measured.
    routed_layers = sorted({int(ROUTED.match(n).group(1)) for n in weights
                            if classify(n)[0] == "routed_expert"})
    guard = set(routed_layers[-args.tail_layers:]) if args.tail_layers else set()
    print(f"tail guard: layers {sorted(guard)} pinned at {args.tail_width}", flush=True)

    state, order = {}, {}
    spent = data["dense_bytes"]
    for name, rec in weights.items():
        cls, _, pinned = classify(name)
        m = ROUTED.match(name)
        tail = bool(m) and int(m.group(1)) in guard
        avail = [c for c in CANDIDATES if cand_key(*c) in rec["err"]]
        assert avail, f"{name}: no candidate fits its geometry"
        if pinned or tail:
            start = pin if pin in avail else avail[-1]
            steps = []
        else:
            start = floor if floor in avail else avail[0]
            # Only forward steps that actually reduce error are purchasable: a
            # wider weight that measures WORSE is not an upgrade at any price.
            steps = [c for c in avail
                     if bytes_for(rec["params"], *c) > bytes_for(rec["params"], *start)
                     and rec["err"][cand_key(*c)] < rec["err"][cand_key(*start)]]
            steps.sort(key=lambda c: bytes_for(rec["params"], *c))
        state[name] = start
        order[name] = steps
        spent += bytes_for(rec["params"], *start)

    print(f"floor {floor[0]}b/gs{floor[1]}: {spent/1e9:.3f} GB, budget {budget/1e9:.3f} GB",
          flush=True)
    if spent > budget:
        raise SystemExit(f"floor alone exceeds the budget by {(spent-budget)/1e9:.3f} GB")

    def best_step():
        best = None
        for name, steps in order.items():
            rec = weights[name]
            cur = state[name]
            cur_b = bytes_for(rec["params"], *cur)
            cur_e = rec["err"][cand_key(*cur)]
            for c in steps:
                nb = bytes_for(rec["params"], *c)
                if nb <= cur_b:
                    continue
                de = cur_e - rec["err"][cand_key(*c)]
                if de <= 0:
                    continue
                if nb - cur_b > budget - spent:
                    continue
                gain = de / (nb - cur_b)
                if best is None or gain > best[0]:
                    best = (gain, name, c, nb - cur_b)
        return best

    bought = 0
    while True:
        step = best_step()
        if step is None:
            break
        _, name, cand, cost = step
        state[name] = cand
        spent += cost
        bought += 1
        if bought % 25 == 0:
            print(f"  {bought} upgrades, {spent/1e9:.3f} GB", flush=True)

    per_class, total_err = {}, 0.0
    for name, cand in state.items():
        rec = weights[name]
        cls, _, _ = classify(name)
        d = per_class.setdefault(cls, {"params": 0, "bytes": 0, "widths": {}})
        d["params"] += rec["params"]
        d["bytes"] += bytes_for(rec["params"], *cand)
        d["widths"][cand_key(*cand)] = d["widths"].get(cand_key(*cand), 0) + 1
        total_err += rec["err"][cand_key(*cand)]

    alloc = {
        "errors_from": args.errors,
        "budget_gb": args.budget_gb,
        "floor": list(floor),
        "tail_layers": args.tail_layers,
        "tail_width": args.tail_width,
        "objective_mode": args.objective,
        "predicted_bytes": spent,
        "dense_bytes": data["dense_bytes"],
        "upgrades": bought,
        "objective": total_err,
        "per_class": per_class,
        "allocation": {n: {"bits": c[0], "group_size": c[1]} for n, c in sorted(state.items())},
    }
    Path(os.path.expanduser(args.out)).write_text(json.dumps(alloc, indent=1))

    print(f"\npredicted pack {spent/1e9:.3f} GB after {bought} upgrades "
          f"(objective {total_err:.4g})")
    print(f"{'class':16s} {'params':>10s} {'GB':>8s}  widths")
    for cls in sorted(per_class, key=lambda c: -per_class[c]["bytes"]):
        d = per_class[cls]
        print(f"{cls:16s} {d['params']/1e9:9.3f}B {d['bytes']/1e9:8.3f}  "
              + " ".join(f"{k}:{v}" for k, v in sorted(d["widths"].items())))
    print(f"{'dense':16s} {'':10s} {data['dense_bytes']/1e9:8.3f}")
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure")
    m.add_argument("--src", default=DEFAULT_SRC)
    m.add_argument("--imatrix", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--rows", type=int, default=64, help="output rows sampled per expert/tensor")
    m.add_argument("--experts", type=int, default=16, help="routed experts sampled per bank")
    m.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    m.add_argument("--seed", type=int, default=20261204)
    m.add_argument("--bits", default="2,3,4")
    m.set_defaults(fn=cmd_measure)

    a = sub.add_parser("allocate")
    a.add_argument("--errors", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--budget-gb", type=float, default=400.0)
    a.add_argument("--floor-bits", type=int, default=2)
    a.add_argument("--floor-group", type=int, default=64)
    a.add_argument("--tail-layers", type=int, default=2,
                   help="last N routed layers pinned at --tail-width (agent-loop guard)")
    a.add_argument("--tail-width", default="4x64")
    a.add_argument("--objective", choices=("abs", "rel"), default="rel")
    a.set_defaults(fn=cmd_allocate)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
