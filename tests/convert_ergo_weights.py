#!/usr/bin/env python3
"""Amazon Ergo MXFP4 -> MLX iQ pack: imatrix-weighted mixed precision, 2/3/4-bit.

Ergo ships three precisions; the smallest (Amazon-FMR/Ergo, 626 GB) is MXFP4: the 256
routed experts per MoE layer are packed FP4 nibbles (low nibble first) with e8m0 scales
(2^(u8-127)) every 32 values along the input dim, per transformers/integrations/mxfp4.py.
That pack is too big for any Mac's memory, so this dequantizes the experts and
re-quantizes them under a byte budget chosen by `ergo_iq_allocate.py allocate`.

The budget is the whole point. 1.0823 T of the 1.1056 T parameters are the routed
experts, so on a 512 GB Ultra they set the floor: 2-bit/g64 with **bf16** scales and
biases is 338 GB, and every other width for them busts memory (3-bit is 473 GB). What
the budget buys is therefore *which* experts leave the floor, and how much precision
the 23 B-parameter tail carries. Two things are structural rather than measured:

  * the tail guard — the last `--tail-layers` routed banks are pinned at 4-bit/g64.
    `src/plugins/AGENTS.md`: "uniform <=2-bit experts to the LAST layer cause agent
    loops (4-bit tail fixes it)". That is the reasoning/code-quality failure mode.
  * bf16 side tensors. `mx.quantize` returns scales/biases in the INPUT dtype, so
    feeding it f32 stores 8 bytes per group instead of 4 and costs 67.6 GB on the
    routed bank alone. The house rule is to round (s,b) to the STORED dtype before
    the final q, which `weighted_affine_quant` does; the uncalibrated path below
    casts to bf16 first for the same reason.

Per-tensor bits stay solvable from the packed geometry (uint32 words), so mlx-serve
loads the result unmodified; `--verify` re-solves every weight the way
`affineParamsFromGeometry` will and refuses the build on a mismatch.

    venv/bin/python tests/convert_ergo_weights.py \
        --src /Volumes/wdexternal/Ergo-mxfp4 --dst /Volumes/NVME/ergo/Ergo-1.1T-MLX-iQ \
        --alloc alloc.json --imatrix imatrix.safetensors --verify

    ... --layers 1        # smoke: one MoE layer, no imatrix needed
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv4_imatrix import weighted_affine_quant  # noqa: E402
# `mx` is the lazy accessor in convert_dsv4_weights: mlx is imported on first use,
# never at module scope, because the worker pool is FORKED and forking a process
# with MLX state already initialized hangs it (0% CPU, every worker parked).
from convert_dsv4_weights import (ShardReader, bf16_to_f32, f32_to_bf16_u16,  # noqa: E402
                                  mlx_affine_quant, mx, write_safetensors_raw)
from ergo_iq_allocate import (ROUTED, bytes_for, cand_key, classify,  # noqa: E402
                              dequant_mxfp4_np, read_headers)

SHARD_BYTES = 5 * 1000 ** 3
EXPERT_CHUNK = 16          # experts dequantized per worker task

README = """\
---
base_model: Amazon-FMR/Ergo
base_model_relation: quantized
library_name: mlx-serve
pipeline_tag: text-generation
tags:
- mlx
- mlx-serve
- ergo
- moe
---

# Amazon Ergo 1.1T MLX Serve iQ pack

Imatrix-weighted mixed-precision re-pack of [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo)
(MXFP4, 626 GB): the 1.0823 T routed-expert parameters (`layers.*.feed_forward.{up,down}_proj`,
256 experts over 63 MoE layers) are dequantized from packed FP4 + e8m0 and re-quantized
under a byte budget, while the 23.2 B-parameter tail — attention, shared expert, dense
layer 0, embeddings, lm_head, router, norms — is quantized or passed through per the
same allocation.

Per-tensor bits are solvable from the packed geometry (uint32 words, bf16 scales and
biases), so mlx-serve loads this pack unmodified. See `ergo-quant.json` for the
provenance: budget, floor, tail guard, objective and the measured error table.

Built with `tests/convert_ergo_weights.py` from `tests/ergo_iq_allocate.py`'s
allocation; scales and biases are stored bf16, and the (scale, bias) pair is rounded
to the stored dtype before the final quantization step.
"""


# ============================================================
# worker side
# ============================================================

_JOB = {}


def _init_worker(headers, alloc, imatrix_path, jobs, gptq_stage=None):
    _JOB["headers"] = headers
    _JOB["alloc"] = alloc
    _JOB["gptq_stage"] = gptq_stage
    _JOB["im"] = {}
    if imatrix_path:
        # numpy, not mx.load: the pool is forked, and a forked child that touches
        # an initialized MLX state parks forever. The house converters read the
        # imatrix through ShardReader for the same reason.
        r = ShardReader(imatrix_path)
        _JOB["im"] = {n: r.read(n)[0] for n in r.names()}


def _quant_2d(name):
    """One 2-D quantizable weight -> (bits, gs, calibrated, triples)."""
    path, dtype, shape, off, _ = _JOB["headers"][name]
    bits, gs = _JOB["alloc"][name]["bits"], _JOB["alloc"][name]["group_size"]
    out_dim, in_dim = shape
    itemsize = 2 if dtype == "BF16" else 4
    np_dt = np.uint16 if itemsize == 2 else np.float32
    with open(path, "rb") as f:
        f.seek(off)
        raw = np.frombuffer(f.read(out_dim * in_dim * itemsize), dtype=np_dt)
    w = bf16_to_f32(raw.reshape(out_dim, in_dim)) if itemsize == 2 \
        else raw.reshape(out_dim, in_dim).astype(np.float32)
    ch = _JOB["im"].get(name)
    if name.endswith(("feed_forward.shared_up_proj", "feed_forward.shared_down_proj")):
        # The source stores these [in, out] (the reference's _RAW_TRANSPOSED), but
        # the pack's quantized path reads weights as [out, in_packed] (qmatmul with
        # transpose_w). They are square here, so a missed transpose is silent: the
        # shared expert then computes x@W instead of x@W.T in every MoE layer.
        # The imatrix is per input channel of the ORIGINAL orientation, which is
        # not this weight's input dim any more: quantize uncalibrated.
        w = np.ascontiguousarray(w.T)
        ch = None
    if ch is None or bits not in (2, 3, 4, 8):
        # `pack_bits` implements 2/3/4/8; anything else goes through mx.quantize
        # UNCALIBRATED and says so. bf16 first: mx.quantize's s/b dtype follows the
        # input dtype, and f32 side tensors are 2x the bytes for no benefit.
        triples = mlx_affine_quant(w, bits, group_size=gs)
        return name, bits, gs, False, triples
    assert ch.shape == (in_dim,), f"{name}: imatrix {ch.shape} != ({in_dim},)"
    return name, bits, gs, True, weighted_affine_quant(w, bits, gs, ch.astype(np.float32))


def _quant_bank_expert(task):
    """One expert slab of a routed MXFP4 bank -> (expert_idx, bits, gs, triples)."""
    name, e0, n_e = task
    stage = _JOB.get("gptq_stage")
    if stage:
        # tests/gptq_ergo_stage.py precomputed this bank: forward its raw triples.
        # Slice only this task's experts out of the stage file, uncached: caching
        # whole 7 GB layer files per worker OOM-killed the pool (each worker
        # touched every layer over the run and never evicted).
        from safetensors import safe_open
        li = int(name.split(".")[1])
        p = Path(stage) / f"layers.{li}.safetensors"
        if p.exists():
            bits = _JOB["alloc"][name]["bits"]
            gs = _JOB["alloc"][name]["group_size"]
            with safe_open(str(p), framework="numpy") as f:
                if name + ".weight" in f.keys():
                    w = f.get_slice(name + ".weight")[e0:e0 + n_e]
                    s = f.get_slice(name + ".scales")[e0:e0 + n_e]
                    b = f.get_slice(name + ".biases")[e0:e0 + n_e]
                    # staged scales/biases are raw bf16 bits in U16 tensors; the pack
                    # stores them as BF16, which is what the plugin reads
                    return [(e0 + i, bits, gs, True,
                             (("U32", w[i].shape, w[i].tobytes()),
                              ("BF16", s[i].shape, s[i].tobytes()),
                              ("BF16", b[i].shape, b[i].tobytes())))
                            for i in range(n_e)]
    path, dtype, shape, off, _ = _JOB["headers"][name]
    s_path, _, s_shape, s_off, _ = _JOB["headers"][name + "_scale"]
    E, out_dim, cols = shape
    in_dim = cols * 2
    bits, gs = _JOB["alloc"][name]["bits"], _JOB["alloc"][name]["group_size"]
    assert dtype == "U8" and in_dim % gs == 0, f"{name}: {dtype} {shape} gs {gs}"

    sc_per = in_dim // 32
    expert_bytes = out_dim * cols
    scale_expert_bytes = out_dim * sc_per
    blk = np.frombuffer(_read(path, off + e0 * expert_bytes, n_e * expert_bytes),
                        dtype=np.uint8).reshape(n_e, out_dim, cols)
    sc = np.frombuffer(_read(s_path, s_off + e0 * scale_expert_bytes,
                             n_e * scale_expert_bytes), dtype=np.uint8
                       ).reshape(n_e, out_dim, sc_per)

    ch_all = _JOB["im"].get(name)
    outs = []
    for i in range(n_e):
        w = dequant_mxfp4_np(blk[i][None], sc[i][None])[0]      # (out_dim, in_dim) f32
        if ch_all is None:
            outs.append((e0 + i, bits, gs, False, mlx_affine_quant(w, bits, group_size=gs)))
        else:
            assert ch_all.shape == (E * in_dim,), f"{name}: imatrix {ch_all.shape}"
            ch = ch_all.reshape(E, in_dim)[e0 + i].astype(np.float32)
            outs.append((e0 + i, bits, gs, True,
                         weighted_affine_quant(w, bits, gs, ch)))
        del w
    return outs


def _read(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(n)
    assert len(raw) == n, f"{path}: short read at {off}"
    return raw


# ============================================================
# geometry verify — the engine's own solver, verbatim
# ============================================================

def solve_geometry(w_cols, s_cols, in_dim):
    """`affineParamsFromGeometry` (src/sdk/quant/params.zig): bits and group_size
    come from the PACKED shape, the only thing mlx-serve reads for an affine weight."""
    if w_cols == 0 or s_cols == 0 or in_dim == 0:
        return None
    if (w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0:
        return None
    bits = (w_cols * 32) // in_dim
    gs = in_dim // s_cols
    if bits not in (2, 3, 4, 5, 6, 8) or gs not in (32, 64, 128):
        return None
    return bits, gs


# ============================================================
# main
# ============================================================

def dominant_width(alloc):
    widths = {}
    for spec in alloc.values():
        k = (spec["bits"], spec["group_size"])
        widths[k] = widths.get(k, 0) + 1
    return max(widths, key=widths.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--alloc", required=True)
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    ap.add_argument("--gptq-stage", type=Path, default=None,
                    help="dir of per-layer GPTQ bank triples (tests/gptq_ergo_stage.py)")
    ap.add_argument("--layers", type=int, nargs="+",
                    help="smoke: convert only these layer numbers (0 = the dense layer)")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--repo-name", default=None)
    a = ap.parse_args()

    src, dst = Path(os.path.expanduser(a.src)), Path(os.path.expanduser(a.dst))
    dst.mkdir(parents=True, exist_ok=True)
    alloc = json.loads(Path(os.path.expanduser(a.alloc)).read_text())["allocation"]

    headers = read_headers(src)
    idx = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = idx["weight_map"]

    # order the work: source shard order, tensor order within a shard
    shards = sorted(set(weight_map.values()))
    by_shard = {}
    for n, s in weight_map.items():
        by_shard.setdefault(s, []).append(n)
    for s in by_shard:
        by_shard[s].sort()

    # Resume. The convert stage reads 626 GB and writes ~400 GB over USB; a crash
    # two hours in should not restart from zero. The manifest records the source
    # shards already done, the output shard count to continue numbering from, the
    # bytes written, and the partial index so the rebuilt one stays complete.
    state_path = dst / ".convert_state.json"
    st = json.loads(state_path.read_text()) if state_path.exists() else {}
    done = set(st.get("done", []))
    out_map = dict(st.get("out_map", {})) if done else {}
    total = int(st.get("total", 0)) if done else 0
    part = int(st.get("shards", 0)) if done else 0
    if done:
        print(f"resuming: {len(done)} source shards done, {part} output shards, "
              f"{total/1e9:.1f} GB already written", flush=True)

    buf, buf_bytes = {}, 0
    # The provenance counters live in the manifest, not only in this process. A
    # resumed run otherwise rewrites ergo-quant.json from zero and claims nothing
    # was calibrated — the misleading record the house refuses to allow, and the
    # one thing that would hide a build that silently lost its imatrix.
    n_cal = int(st.get("calibrated", 0))
    n_uncal = int(st.get("uncalibrated", 0))
    n_skip = int(st.get("consumed_scales", 0))
    verify_fail = []
    t0 = time.time()

    def persist():
        state_path.write_text(json.dumps({"done": sorted(done), "shards": part,
                                          "total": total, "out_map": out_map,
                                          "calibrated": n_cal, "uncalibrated": n_uncal,
                                          "consumed_scales": n_skip}, indent=1))

    def flush():
        nonlocal part, buf, buf_bytes
        if not buf:
            return
        part += 1
        name = f"model-{part:05d}.safetensors"
        write_safetensors_raw(str(dst / name), buf)
        for k in buf:
            out_map[k] = name
        buf, buf_bytes = {}, 0
        print(f"  shard {part}: {name} ({time.time()-t0:.0f}s)", flush=True)
        # after write_safetensors_raw's atomic replace, so the manifest never names a
        # partial shard and never undercounts `part` — recording it before the final
        # flush made a resumed run re-emit over an existing shard number
        persist()

    def emit(out_name, dtype, shape, raw):
        nonlocal total, buf_bytes, buf
        buf[out_name] = (dtype, shape, raw)
        buf_bytes += len(raw)
        total += len(raw)
        if buf_bytes >= SHARD_BYTES:
            flush()

    ctx = mp.get_context("fork")
    pool = ctx.Pool(a.jobs, initializer=_init_worker,
                    initargs=(headers, alloc, a.imatrix, a.jobs, a.gptq_stage))

    try:
        for shard in shards:
            if shard in done:
                continue
            names = by_shard[shard]
            if a.layers is not None:
                keep = []
                for n in names:
                    m = ROUTED.match(n)
                    ln = int(m.group(1)) if m else (int(n.split(".")[1])
                                                     if n.startswith("layers.") else -1)
                    if ln in a.layers or not n.startswith("layers."):
                        keep.append(n)
                names = keep
            for name in names:
                cls, quantizable, _ = classify(name)
                if cls == "mxfp4_scale":
                    n_skip += 1
                    continue                      # consumed by the dequant
                if not quantizable:
                    path, dtype, shape, off, nbytes = headers[name]
                    raw = _read(path, off, nbytes)
                    emit(name, dtype, shape, raw)
                    continue
                if name not in alloc:
                    continue
                bits, gs = alloc[name]["bits"], alloc[name]["group_size"]
                path, dtype, shape, off, _ = headers[name]

                if cls == "routed_expert":
                    E, out_dim, cols = shape
                    in_dim = cols * 2
                    w_cols = in_dim * bits // 32
                    s_cols = in_dim // gs
                    pw = np.empty((E, out_dim, w_cols), dtype=np.uint32)
                    ps = np.empty((E, out_dim, s_cols), dtype=np.uint16)
                    pb = np.empty((E, out_dim, s_cols), dtype=np.uint16)
                    tasks = [(name, e0, min(EXPERT_CHUNK, E - e0))
                             for e0 in range(0, E, EXPERT_CHUNK)]
                    for outs in pool.imap(_quant_bank_expert, tasks):
                        for e, b, g, cal, (tw, ts, tb) in outs:
                            assert (b, g) == (bits, gs)
                            pw[e] = np.frombuffer(tw[2], dtype=np.uint32).reshape(out_dim, w_cols)
                            ps[e] = np.frombuffer(ts[2], dtype=np.uint16).reshape(out_dim, s_cols)
                            pb[e] = np.frombuffer(tb[2], dtype=np.uint16).reshape(out_dim, s_cols)
                            n_cal += cal
                            n_uncal += (not cal)
                    base = name
                    emit(base + ".weight", "U32", pw.shape, pw.tobytes())
                    emit(base + ".scales", "BF16", ps.shape, ps.tobytes())
                    emit(base + ".biases", "BF16", pb.shape, pb.tobytes())
                    if a.verify:
                        got = solve_geometry(w_cols, s_cols, in_dim)
                        if got != (bits, gs):
                            verify_fail.append((base, got, (bits, gs)))
                    del pw, ps, pb
                else:
                    _, b2, g2, cal, (tw, ts, tb) = pool.apply(_quant_2d, (name,))
                    n_cal += cal
                    n_uncal += (not cal)
                    base = name[:-len(".weight")] if name.endswith(".weight") else name
                    emit(base + ".weight", tw[0], tw[1], tw[2])
                    emit(base + ".scales", ts[0], ts[1], ts[2])
                    emit(base + ".biases", tb[0], tb[1], tb[2])
                    if a.verify:
                        in_dim = shape[1]
                        got = solve_geometry(tw[1][-1], ts[1][-1], in_dim)
                        if got != (b2, g2):
                            verify_fail.append((base, got, (b2, g2)))
            # Durably write this shard's tensors BEFORE marking it done. The buffer
            # only flushes when full (or after the loop), so a crash between here and
            # that flush used to lose the shard's tail: the resume skips done shards,
            # so the lost tensors never came back. This is exactly how layer 33's
            # seven tensors went missing on the first restart. Flushing first turns a
            # crash in this window into a re-emit (duplicate), never a loss.
            flush()
            done.add(shard)
            persist()
            # Consumed GPTQ stage files are large (7 GB per layer): drop a layer's
            # file as soon as both its banks are out, or stage + pack cannot share
            # the disk.
            if a.gptq_stage:
                for lf in sorted(a.gptq_stage.glob("layers.*.safetensors")):
                    li = lf.name.split(".")[1]
                    keys = [f"layers.{li}.feed_forward.up_proj.weight",
                            f"layers.{li}.feed_forward.down_proj.weight"]
                    if all(k in out_map or k in buf for k in keys):
                        lf.unlink()
            print(f"{shard}: {time.time()-t0:.0f}s elapsed, {part} shards, "
                  f"{total/1e9:.1f} GB out", flush=True)
    finally:
        pool.close()
        pool.join()
    flush()

    if verify_fail:
        for nk, solved, want in verify_fail[:10]:
            print(f"  VERIFY FAIL {nk}: geometry solves to {solved}, allocated {want}")
        raise SystemExit(f"{len(verify_fail)} weights would not resolve to their allocated width")

    # Every source tensor must be accounted for. A quantizable weight absent from the
    # allocation is SKIPPED silently above (`if name not in alloc: continue`), which
    # yields a pack that loads and is missing weights — and measure/allocate/convert
    # are three separate invocations, so nothing structurally guarantees they saw the
    # same source. Assert the accounting instead of trusting it.
    expected = set()
    for name in weight_map:
        if a.layers is not None and name.startswith("layers."):
            # --layers keeps only these layers (plus non-layer tensors); the
            # accounting must not expect the rest of the source.
            if int(name.split(".")[1]) not in a.layers:
                continue
        cls, quantizable, _ = classify(name)
        if cls == "mxfp4_scale":
            continue                              # consumed by the dequant
        if quantizable and name in alloc:
            base = name[:-len(".weight")] if name.endswith(".weight") else name
            expected |= {base + ".weight", base + ".scales", base + ".biases"}
        else:
            expected.add(name)
    unaccounted = expected - set(out_map)
    if unaccounted:
        raise SystemExit(f"{len(unaccounted)} tensors never reached the pack, e.g. "
                         f"{sorted(unaccounted)[:5]} — the allocation and the source "
                         f"disagree; refusing to write an incomplete index")

    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": out_map}, indent=1))

    for f in src.iterdir():
        if (f.name.endswith(".safetensors") or f.name.startswith(".")
                or f.name in ("model.safetensors.index.json", "README.md")):
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    cfg = json.loads((dst / "config.json").read_text())
    # Ergo's source config carries {"quant_method": "mxfp4"}; `quantization_config`
    # naming a quant_method is a foreign checkpoint layout every plugin refuses.
    cfg.pop("quantization_config", None)
    dom_bits, dom_gs = dominant_width(alloc)
    qb = {"group_size": dom_gs, "bits": dom_bits, "mode": "affine"}
    for name, spec in sorted(alloc.items()):
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        qb[base] = {"group_size": spec["group_size"], "bits": spec["bits"], "mode": "affine"}
    cfg["quantization"] = qb
    cfg["quantization_config"] = qb
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    (dst / "ergo-quant.json").write_text(json.dumps({
        "source": "Amazon-FMR/Ergo (MXFP4)",
        "alloc": a.alloc,
        "imatrix": a.imatrix,
        "dominant": {"bits": dom_bits, "group_size": dom_gs},
        "calibrated": n_cal, "uncalibrated": n_uncal, "consumed_scales": n_skip,
        "predicted_bytes": total,
        "note": ("routed experts dequantized from packed FP4+e8m0 and re-quantized "
                 "under the allocation budget; bf16 scales/biases; (s,b) rounded to "
                 "the stored dtype before the final q"),
    }, indent=2))
    (dst / "README.md").write_text(README)

    print(f"\nDONE {part} shards, {total/1e9:.1f} GB in {dst} ({time.time()-t0:.0f}s)")
    print(f"  {n_cal} tensors calibrated, {n_uncal} uncalibrated, "
          f"{n_skip} e8m0 scale tensors consumed")
    print(f"  dominant width {dom_bits}-bit/g{dom_gs}")


if __name__ == "__main__":
    sys.exit(main())
