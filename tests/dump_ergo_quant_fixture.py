#!/usr/bin/env python3
"""Quantized conformance fixture for the Ergo plugin's quantized load path.

Takes the dense oracle reference (tests/dump_ergo_fixtures.py output) and rewrites
every quantizable tensor into the real pack's affine format, at the real pack's
orientations and bit-class spread (scaled to the tiny model's group size):

  Linear  wqkv, wo                     [in,out] -> T -> [out,in]      4-bit/g32
  Linear  shared_up, shared_down       [in,out] -> T -> [out,in]      2-bit/g32
  Linear  output (lm_head)             [in,out] -> T -> [out,in]      2-bit/g32
  bank    up_proj   [E,in,out] -> transpose -> [E,out,in]             2-bit/g32
  bank    down_proj [E,in,out] -> transpose -> [E,out,in]             2-bit/g32
  embed   tok_embeddings               [vocab,hidden] (no transpose)  3-bit/g32
  dense   gate_kernel, norms, gates, router_bias, layer-0 ffn         pass-through

The real pack uses g64/g128; the tiny model's dims (32/64) only divide by g32, so
this exercises the same format at the smallest legal group size — affineParamsFromGeometry
accepts gs 32/64/128, and bits 2/3/4 are the pack's actual classes.

Output: --out dir with model.safetensors (quantized) plus copies of config.json,
input_ids.txt and reference_logits.f32 from the source, so a Zig test can load the
quantized fixture and compare against the dense reference's logits.
"""
import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dsv4_weights import mlx_affine_quant, write_safetensors_raw  # noqa: E402


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, m in header.items():
        if k == "__metadata__":
            continue
        s, e = m["data_offsets"]
        dt = {"F32": np.float32, "BF16": None, "U32": np.uint32}[m["dtype"]]
        arr = np.frombuffer(data[s:e], dtype=np.uint32 if m["dtype"] == "U32" else np.float32)
        out[k] = arr.reshape(m["shape"]).copy()
    return out


def quant_triple(w, bits, gs):
    """f32 numpy -> (dtype_str, shape, raw) triples for weight/scales/biases."""
    return mlx_affine_quant(np.ascontiguousarray(w, dtype=np.float32), bits, gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dense oracle ref dir")
    ap.add_argument("--out", required=True, help="quantized fixture dir")
    args = ap.parse_args()

    tensors = read_safetensors(os.path.join(args.src, "model.safetensors"))
    out = {}  # name -> (dtype, shape, raw) via triples for quantized; raw passthrough otherwise

    def passthrough(k):
        a = tensors[k]
        out[k] = ("F32", a.shape, np.ascontiguousarray(a, dtype=np.float32).tobytes())

    def quantize(k, transpose, bits, gs):
        w = tensors[k]
        if transpose:
            # 2-D [in,out] -> [out,in]; 3-D bank [E,in,out] -> [E,out,in].
            w = w.T if w.ndim == 2 else np.transpose(w, (0, 2, 1))
        wq, sc, bi = quant_triple(w, bits, gs)
        base = k[:-len(".weight")]
        out[base + ".weight"] = wq
        out[base + ".scales"] = sc
        out[base + ".biases"] = bi

    for k in sorted(tensors):
        if k.endswith(".weight"):
            if k == "tok_embeddings.weight":
                quantize(k, transpose=False, bits=3, gs=32)
            elif k == "output.weight":
                quantize(k, transpose=True, bits=2, gs=32)
            elif ".attention.wqkv." in k or ".attention.wo." in k:
                quantize(k, transpose=True, bits=4, gs=32)
            elif ".feed_forward.up_proj." in k or ".feed_forward.down_proj." in k:
                quantize(k, transpose=True, bits=2, gs=32)
            elif ".shared_up_proj." in k or ".shared_down_proj." in k:
                quantize(k, transpose=True, bits=2, gs=32)
            else:
                passthrough(k)  # layer-0 dense ffn up/down, norms
        else:
            passthrough(k)  # gate_kernel, norms, scales, router_bias

    os.makedirs(args.out, exist_ok=True)
    write_safetensors_raw(os.path.join(args.out, "model.safetensors"), out,
                          metadata={"format": "mlx"})
    for f in ("config.json", "input_ids.txt", "reference_logits.f32", "reference_meta.json"):
        s = os.path.join(args.src, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(args.out, f))

    # Report what changed.
    nq = sum(1 for k in out if k.endswith(".scales"))
    print(f"wrote {args.out}")
    print(f"  tensors: {len(out)} ({nq} quantized bases)")
    for k in ("layers.1.attention.wqkv.weight", "layers.1.feed_forward.up_proj.weight",
              "tok_embeddings.weight", "output.weight"):
        if k in out:
            print(f"  {k}: {out[k][0]} {out[k][1]}")


if __name__ == "__main__":
    main()