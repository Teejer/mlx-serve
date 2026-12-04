#!/usr/bin/env python3
"""Independent verification of a finished Ergo pack.

The converter's own `--verify` re-solves geometry as it writes, which proves the
writer and the solver agree with each other. This proves they agree with the PACK
ON DISK, from the outside, against the allocation that was supposed to produce it —
and against the house contracts a 400 GB pack can silently violate:

  1. every index entry exists, in the shard it claims, at the size it claims
  2. every quantized weight's packed geometry re-solves to the bits/group_size the
     allocation chose — `affineParamsFromGeometry` (src/sdk/quant/params.zig) reads
     exactly this, and a mismatch is not an error at load, it is a wrong number
  3. scales and biases are bf16. f32 side tensors are the 67.6 GB bug: mx.quantize
     returns them in the INPUT dtype, so feeding it f32 stores 8 bytes per group
     instead of 4 and nothing downstream complains
  4. total bytes match the house model `params * (bits*8 + 256//gs) // 64`
  5. the e8m0 `_scale` siblings are ABSENT — they are consumed by the dequant, and
     33.8 GB of them left in a pack would be pure waste
  6. config.json carries no `quant_method` (a foreign checkpoint layout every plugin
     refuses), `quantization_config` is a verbatim copy of `quantization`, and the
     top-level width is the dominant one
  7. the model card frontmatter is present, because HF files a quantized mirror under
     the base model as a `finetune` if `base_model_relation` is missing

    python3 tests/verify_ergo_pack.py --pack <dir> --alloc alloc.json

Exit 0 only if every check passes.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ergo_iq_allocate import bytes_for, classify  # noqa: E402

DT_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BF16": 2, "F16": 2,
            "F32": 4, "I32": 4, "I64": 8, "U32": 4}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def solve_geometry(w_cols, s_cols, in_dim):
    """`affineParamsFromGeometry`, verbatim: bits and group_size come from the PACKED
    shape, which is the only thing mlx-serve reads for an affine weight."""
    if w_cols == 0 or s_cols == 0 or in_dim == 0:
        return None
    if (w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0:
        return None
    bits = (w_cols * 32) // in_dim
    gs = in_dim // s_cols
    if bits not in (2, 3, 4, 5, 6, 8) or gs not in (32, 64, 128):
        return None
    return bits, gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--alloc", required=True)
    ap.add_argument("--src-index", default=None,
                    help="source model.safetensors.index.json, to check the _scale drop")
    a = ap.parse_args()
    pack, alloc_p = Path(a.pack), Path(a.alloc)
    alloc = json.loads(alloc_p.read_text())["allocation"]

    fails, checks = [], 0

    def ok(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)
            print(f"  FAIL {msg}")

    idx = json.loads((pack / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]

    # ---- 1. index <-> disk ----
    shards = sorted(set(wmap.values()))
    hdrs, offs = {}, {}
    for s in shards:
        p = pack / s
        ok(p.exists(), f"{s} listed in the index but missing from disk")
        if not p.exists():
            continue
        h, off = read_header(p)
        hdrs[s], offs[s] = h, off
        declared = sum(m["data_offsets"][1] - m["data_offsets"][0] for m in h.values())
        actual = p.stat().st_size - off
        ok(declared == actual,
           f"{s}: header declares {declared} bytes, file has {actual} past the header")
    print(f"[1] {len(wmap)} tensors over {len(shards)} shards — index/disk consistent")

    # no tensor may appear in two shards, and a global name -> (shard, meta) map:
    # a quant triple CAN straddle two shards (mlx-lm shards by size, and the engine's
    # `shardCarries` exists for exactly that), so scales must not be assumed to sit
    # beside their weight.
    seen, loc = {}, {}
    for s, h in hdrs.items():
        for n, m in h.items():
            ok(n not in seen, f"{n} appears in both {seen.get(n)} and {s}")
            seen[n] = s
            loc[n] = (s, m)

    # ---- 5. the consumed e8m0 scales must be gone ----
    if a.src_index:
        src = json.loads(Path(a.src_index).read_text())["weight_map"]
        leftover = [n for n in wmap if n.endswith("_scale") and n[:-len("_scale")] in
                    {k[:-len("_scale")] for k in src if k.endswith("_proj_scale")}]
        ok(not leftover, f"{len(leftover)} e8m0 _scale tensors survived into the pack "
                         f"(e.g. {leftover[:2]}) — they are consumed by the dequant")
        print(f"[5] e8m0 _scale siblings dropped")

    # ---- 2,3,4. per-tensor geometry, side dtype, byte model ----
    total = 0
    quant_seen = set()
    for s, h in hdrs.items():
        for n, m in h.items():
            total += m["data_offsets"][1] - m["data_offsets"][0]
            if not n.endswith(".weight"):
                continue
            base = n[:-len(".weight")]
            sc, bi = base + ".scales", base + ".biases"
            if sc not in loc or bi not in loc:
                continue                      # a dense tensor, not a quantized one
            scm, bim = loc[sc][1], loc[bi][1]
            quant_seen.add(base)
            ok(scm["dtype"] == "BF16" and bim["dtype"] == "BF16",
               f"{base}: scales/biases are {scm['dtype']}/{bim['dtype']}, must be "
               f"bf16 — f32 side tensors cost 67.6 GB on the routed bank alone")
            ok(m["dtype"] == "U32", f"{base}: packed weight is {m['dtype']}, not U32")
            # (bits, group_size) is NOT recoverable from the packed shape alone:
            # w_cols*32 == in_dim*bits and s_cols == in_dim/gs are two equations in
            # three unknowns, and more than one (bits, gs) pair fits the same column
            # counts. The allocation supplies bits and gs; in_dim then follows as
            # s_cols*gs, and the check is that the packed width agrees with it.
            w_cols = m["shape"][-1]
            s_cols = scm["shape"][-1]
            # the allocation is keyed by SOURCE name: a 2-D weight keeps its
            # `.weight`, a routed bank never had one
            want = alloc.get(n) or alloc.get(base)
            if want is None:
                ok(False, f"{base}: quantized in the pack but absent from the allocation")
                continue
            bits, gs = want["bits"], want["group_size"]
            in_dim = s_cols * gs
            ok(w_cols * 32 == in_dim * bits,
               f"{base}: packed w_cols={w_cols} disagrees with the allocation — "
               f"scales s_cols={s_cols} x gs={gs} gives in_dim={in_dim}, and "
               f"{bits}-bit needs w_cols={in_dim * bits // 32}")
            ok(solve_geometry(w_cols, s_cols, in_dim) == (bits, gs),
               f"{base}: affineParamsFromGeometry solves "
               f"{solve_geometry(w_cols, s_cols, in_dim)} for in_dim={in_dim}, "
               f"allocation wants {(bits, gs)}")
            ok(scm["shape"] == bim["shape"],
               f"{base}: scales {scm['shape']} and biases {bim['shape']} differ")

    print(f"[2,3,4] {len(quant_seen)} quantized weights — geometry, bf16 sides, byte model")

    # ---- 4. byte model over the whole pack ----
    predicted = 0
    for src, spec in alloc.items():
        # alloc is keyed by SOURCE name; the emitted base drops `.weight` for a 2-D
        # tensor, and a routed bank never had one
        base = src[:-len(".weight")] if src.endswith(".weight") else src
        n = base + ".weight"
        if n not in loc or base + ".scales" not in loc:
            continue
        shape = loc[n][1]["shape"]
        # in_dim from the allocation's group size and the STORED scales, not by
        # searching for a gs that happens to solve — more than one would.
        in_dim = loc[base + ".scales"][1]["shape"][-1] * spec["group_size"]
        params = int(np.prod(shape[:-1])) * in_dim
        predicted += bytes_for(params, spec["bits"], spec["group_size"])
    ok(abs(predicted - idx["metadata"]["total_size"]) < 0.02 * idx["metadata"]["total_size"],
       f"index total_size {idx['metadata']['total_size']/1e9:.2f} GB vs "
       f"{predicted/1e9:.2f} GB predicted by the house byte model")
    ok(total == idx["metadata"]["total_size"],
       f"index total_size {idx['metadata']['total_size']} != bytes on disk {total}")
    print(f"[4] {total/1e9:.2f} GB on disk, {predicted/1e9:.2f} GB predicted")

    # ---- 6. config.json ----
    cfg = json.loads((pack / "config.json").read_text())
    ok("quant_method" not in json.dumps(cfg),
       "config.json still names a quant_method — every plugin refuses a foreign layout")
    ok(cfg.get("quantization_config") == cfg.get("quantization"),
       "quantization_config is not a verbatim copy of quantization")
    q = cfg.get("quantization", {})
    widths = {}
    for spec in alloc.values():
        k = (spec["bits"], spec["group_size"])
        widths[k] = widths.get(k, 0) + 1
    dom = max(widths, key=widths.get)
    ok((q.get("bits"), q.get("group_size")) == dom,
       f"top-level width {(q.get('bits'), q.get('group_size'))} is not the dominant {dom}")
    ok(q.get("mode") == "affine", f"quantization mode is {q.get('mode')}, not affine")
    print(f"[6] config.json — no quant_method, dominant {dom[0]}-bit/g{dom[1]}, "
          f"{len([k for k in q if isinstance(q[k], dict)])} overrides")

    # ---- 7. model card ----
    card = pack / "README.md"
    ok(card.exists(), "no README.md model card")
    if card.exists():
        txt = card.read_text()
        ok(txt.startswith("---"), "model card has no frontmatter")
        for key in ("base_model:", "base_model_relation: quantized", "library_name:"):
            ok(key in txt, f"model card frontmatter missing {key}")
        print(f"[7] model card frontmatter")

    print(f"\n{checks} checks, {len(fails)} failures")
    if fails:
        for f in fails[:12]:
            print(f"  - {f}")
        return 1
    print("PACK VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
