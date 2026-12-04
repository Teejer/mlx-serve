#!/usr/bin/env python3
"""Check an Ergo imatrix against the checkpoint it was collected on.

The house collectors assert coverage in-process (`want - set(COLLECTOR.acc)` must be
empty), and the reason is a rule worth taking seriously: an imatrix entry that is
MERELY MISSING degrades silently. `ergo_iq_allocate.py measure` falls back to uniform
channel weights when a name is absent, `convert_ergo_weights.py` falls back to
`mlx_affine_quant`, and neither says so loudly — the build completes, the pack is
valid, and the weights that mattered most were quantized blind.

So this is the outside check: every quantizable weight in the source must have an
entry, at the shape the allocator will assert.

    python3 tests/check_imatrix_coverage.py \
        --src /Volumes/wdexternal/Ergo-mxfp4 --imatrix imatrix.safetensors

Exit 1 on any missing or misshapen entry.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ergo_iq_allocate import ROUTED, classify, read_headers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--allow-uncalibratable", action="store_true", default=True,
                    help="tok_embeddings is gather-read: no activation flows through it "
                         "as a matmul input, so the collector never sees it (default)")
    a = ap.parse_args()

    from convert_dsv4_weights import ShardReader
    r = ShardReader(a.imatrix)
    im = {n: r.read(n)[0] for n in r.names()}
    meta = getattr(r, "header", {}).get("__metadata__", None)

    headers = read_headers(Path(a.src))
    print(f"source: {len(headers)} tensors | imatrix: {len(im)} entries "
          f"({len([k for k in im if k.endswith('.rows')])} are .rows sidecars)")

    want, missing, bad = [], [], []
    for name, (_, dtype, shape, _, _) in sorted(headers.items()):
        cls, quantizable, _ = classify(name)
        if not quantizable or cls == "mxfp4_scale":
            continue
        # gather-read: no matmul input, so no activation to measure
        if cls == "embed":
            continue
        if cls == "router":
            # gate_kernel ships transposed, so its contraction axis is not the
            # checkpoint's last dim; it converts uncalibrated by design
            continue
        want.append((name, cls, shape))

    for name, cls, shape in want:
        if name not in im:
            missing.append((name, cls))
            continue
        v = im[name]
        if cls == "routed_expert":
            E, out_d, cols = shape
            in_dim = cols * 2
            if v.shape != (E * in_dim,):
                bad.append((name, cls, v.shape, (E * in_dim,)))
        else:
            in_dim = shape[-1]
            if v.ndim != 1 or v.shape[0] != in_dim:
                bad.append((name, cls, v.shape, (in_dim,)))
            elif not np.isfinite(v).all():
                bad.append((name, cls, "non-finite", "finite"))
            elif float(np.abs(v).sum()) == 0.0:
                bad.append((name, cls, "all-zero", "nonzero"))

    # every bank that has an entry must also have its .rows sidecar
    no_rows = [n for n, cls, _ in want if cls == "routed_expert" and n in im
               and n + ".rows" not in im]
    # and no entry may be present for something the checkpoint does not quantize
    stray = [k for k in im if not k.endswith(".rows") and k not in {n for n, _, _ in want}]

    print(f"\nquantizable and calibratable: {len(want)}")
    print(f"  missing from the imatrix : {len(missing)}")
    print(f"  wrong shape / degenerate : {len(bad)}")
    print(f"  banks missing .rows      : {len(no_rows)}")
    print(f"  entries with no source   : {len(stray)}")

    for n, c in missing[:12]:
        print(f"    MISSING  {n}  ({c})")
    for n, c, got, exp in bad[:12]:
        print(f"    BADSHAPE {n}  ({c}) got {got} want {exp}")
    for n in no_rows[:6]:
        print(f"    NO-ROWS  {n}")
    for k in stray[:6]:
        print(f"    STRAY    {k}")

    # provenance, if the collector wrote it
    if meta:
        for k in ("source", "total_tokens", "seq_len", "values", "holdout", "layers"):
            if k in meta:
                print(f"  meta.{k}: {str(meta[k])[:96]}")

    n_fail = len(missing) + len(bad) + len(no_rows) + len(stray)
    print(f"\n{'IMATRIX COVERAGE OK' if not n_fail else f'{n_fail} PROBLEMS'}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
