#!/usr/bin/env python3
"""Dequantize a quantized Ergo fixture back to the dense orientation.

Inverts tests/dump_ergo_quant_fixture.py: every affine triple is dequantized with
mx.dequantize (the SAME op readEmbedDense calls) and re-oriented back to the dense
readPack layout ([in,out] Linears, [E,in,out] banks, [V,H] embed). Output is a
dense fixture directory whose model.safetensors holds the quantized model's exact
reconstructed weights — running the DENSE zig forward on it and comparing to the
original reference isolates quantization noise from wiring error.
"""
import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dsv4_weights import mlx_affine_dequant_f32  # noqa: E402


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
        dt = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32}[m["dtype"]]
        out[k] = np.frombuffer(data[s:e], dtype=dt).reshape(m["shape"]).copy()
    return out


def read_u16_bf16(path):
    """scales/biases are BF16; mlx_affine_dequant_f32 wants uint16 bit patterns."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, m in header.items():
        if k == "__metadata__" or m["dtype"] != "BF16":
            continue
        s, e = m["data_offsets"]
        out[k] = np.frombuffer(data[s:e], dtype=np.uint16).reshape(m["shape"]).copy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="quantized fixture dir")
    ap.add_argument("--out", required=True, help="dequantized dense fixture dir")
    args = ap.parse_args()

    tensors = read_safetensors(os.path.join(args.src, "model.safetensors"))
    bf16 = read_u16_bf16(os.path.join(args.src, "model.safetensors"))

    # Solve bits/gs per base from geometry: in_dim comes from the dense fixture's
    # known dims — but simpler: bits = w_cols*32/in_dim needs in_dim. Instead read
    # the scales' last dim: gs = in_dim/s_cols. We know in_dim per tensor class from
    # the config; but the dequant only needs (bits, gs), and both are recoverable:
    # for a [.., out, in_packed] weight with [.., in/gs] scales, in_dim is unknown
    # here — so solve against the config like the loader does.
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    H, MI, SI = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["shared_intermediate_size"]

    def in_dim_for(base):
        if ".attention." in base or ".shared_up_proj" in base or base in ("output", "tok_embeddings"):
            return H
        if ".feed_forward.up_proj" in base:
            return H
        if ".feed_forward.down_proj" in base or ".shared_down_proj" in base:
            return MI if ".feed_forward." in base and "shared" not in base else SI
        raise KeyError(base)

    out = {}
    quant_bases = sorted({k[: -len(".scales")] for k in tensors if k.endswith(".scales")})
    for base in quant_bases:
        w = tensors[base + ".weight"]
        sc = bf16[base + ".scales"]
        bi = bf16[base + ".biases"]
        indim = in_dim_for(base)
        s_cols = sc.shape[-1]
        gs = indim // s_cols
        bits = (w.shape[-1] * 32) // indim
        assert bits in (2, 3, 4, 5, 6, 8) and gs in (32, 64, 128), (base, bits, gs)
        deq = mlx_affine_dequant_f32(w, sc, bi, bits, gs).astype(np.float32)
        # Re-orient to the dense layout the dense readPack expects.
        if base == "tok_embeddings":
            pass                                   # [V,H] both ways
        elif w.ndim == 3:
            deq = np.transpose(deq, (0, 2, 1))     # [E,out,in] -> [E,in,out]
        else:
            deq = deq.T                            # [out,in] -> [in,out]
        out[base + ".weight"] = ("F32", deq.shape, np.ascontiguousarray(deq).tobytes())

    # Pass everything else through.
    for k, a in tensors.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        if base in quant_bases:
            continue
        out[k] = ("F32", a.shape, np.ascontiguousarray(a, dtype=np.float32).tobytes())

    from convert_dsv4_weights import write_safetensors_raw
    os.makedirs(args.out, exist_ok=True)
    write_safetensors_raw(os.path.join(args.out, "model.safetensors"), out,
                          metadata={"format": "mlx"})
    for f in ("config.json", "input_ids.txt", "reference_logits.f32", "reference_meta.json"):
        s = os.path.join(args.src, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(args.out, f))
    print(f"wrote {args.out}: {len(out)} tensors, {len(quant_bases)} dequantized")


if __name__ == "__main__":
    main()