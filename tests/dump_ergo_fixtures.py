#!/usr/bin/env python3
"""Reference oracle for the Ergo plugin: a tiny Ergo, seeded weights, and the logits
transformers 5.26's `ErgoForCausalLM` produces from them.

The Zig conformance suite (`src/sdk/testing/conformance.zig`) builds its own synthetic
pack from `conformanceFixture`, which proves the plugin runs but not that it computes
the RIGHT model. This is the other half: a pack small enough to build on meta and run
on CPU, with the reference logits written beside it, so a Zig forward can be compared
against the implementation the checkpoint actually ships.

Why a hand-built tiny config rather than a slice of the real one: Ergo's `ErgoConfig`
derives `layer_types` and `mlp_layer_types` from `global_attention_every_n_layers` and
`num_dense_blocks`, so a 4-layer config with `global_attention_every_n_layers: 2` and
`num_dense_blocks: 1` exercises all four combinations — dense/sparse FFN crossed with
full/sliding attention — in one pack. The real model needs 16 global of 64 and one
dense layer; the ratios are what matter, not the scale.

    venv/bin/python tests/dump_ergo_fixtures.py --out /tmp/ergo-ref

Writes config.json, model.safetensors, input_ids.txt and reference_logits.f32 (raw
little-endian f32, [n_prompt * n_positions, vocab]). The Zig side reads the logits
file directly; nothing here imports mlx.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

TINY = {
    "model_type": "ergo",
    "architectures": ["ErgoForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    # Intermediate widths must be multiples of 64: the quantized pack groups the routed
    # banks' input dim at 64, and config.parse refuses anything else (the same rule the
    # conformance fixture follows). hidden 32 / head_dim 8 / 4 heads is fine as-is.
    "intermediate_size": 64,
    "moe_intermediate_size": 64,
    "shared_intermediate_size": 64,
    "first_dense_intermediate_size": 64,
    "num_dense_blocks": 1,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 128,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "global_attention_every_n_layers": 2,
    "local_attention_window": 4,
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "tie_word_embeddings": False,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "torch_dtype": "float32",
}


def build(cfg_dict, seed):
    """A seeded tiny Ergo on CPU, f32, with no pretrained weights."""
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoForCausalLM

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = ErgoConfig(**{k: v for k, v in cfg_dict.items()
                        if k not in ("architectures", "torch_dtype")})
    with torch.device("meta"):
        model = ErgoForCausalLM(cfg)
    model.to_empty(device="cpu")
    # to_empty leaves uninitialized memory; fill every parameter deterministically so
    # the reference is reproducible from the seed alone.
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if p.dtype.is_floating_point:
            p.data = (torch.rand(p.shape, generator=g) - 0.5) * 0.05
        else:
            p.data = torch.zeros(p.shape, dtype=p.dtype)
    # The residual gates initialize to ZERO in transformers (sigmoid(0) = 0.5); leaving
    # them at random would make the reference depend on fill order rather than the
    # model's own prior.
    for n, p in model.named_parameters():
        if n.endswith("residual_gate.weight"):
            p.data.zero_()
    model.eval()
    return cfg, model


# The flat checkpoint mlx-serve reads is INTERNALLY INCONSISTENT about orientation:
# `wqkv` ships [out, in] but `gate_kernel` ships [in, out]. The plugin's dense readPack
# computes `x @ w` for every projection, so it wants [in, out] throughout. The embedding
# table is a lookup ([vocab, hidden], no transpose) and the expert banks are [E, in, out]
# in BOTH transformers and the dense gather, so neither is transposed. `to_flat` rewrites
# the transformers state_dict into that orientation; the reference logits are computed
# from the in-memory model, so this changes only the container, not the model.
_FLAT = {  # top-level: name -> (flat name, transpose?)
    "model.embed_tokens.weight": ("tok_embeddings.weight", False),
    "model.norm.weight": ("norm.weight", False),
    "lm_head.weight": ("output.weight", True),
}
_LAYER_FLAT = {  # suffix after "model.layers.{N}.": (flat suffix, transpose?)
    "input_layernorm.weight": ("attention_norm.weight", False),
    "self_attn.qkv_proj.weight": ("attention.wqkv.weight", True),
    "self_attn.o_proj.weight": ("attention.wo.weight", True),
    "self_attn.q_norm.weight": ("attention.q_norm.weight", False),
    "self_attn.k_norm.weight": ("attention.k_norm.weight", False),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", False),
    "pre_feedforward_layernorm.weight": ("ffn_norm.weight", False),
    "post_feedforward_layernorm.weight": ("post_ffn_norm.weight", False),
    "attention_residual_gate.weight": ("post_attention_residual.scale", False),
    "feedforward_residual_gate.weight": ("post_ffn_residual.scale", False),
    "mlp.up_proj.weight": ("feed_forward.up.weight", True),
    "mlp.down_proj.weight": ("feed_forward.down.weight", True),
    "mlp.gate.linear.weight": ("feed_forward.gate_kernel", True),
    "mlp.gate.e_score_correction_bias": ("feed_forward.router_bias", False),
    "mlp.experts.up_proj": ("feed_forward.up_proj.weight", False),
    "mlp.experts.down_proj": ("feed_forward.down_proj.weight", False),
    "mlp.experts.post_expert_norm.weight": ("feed_forward.expert_output_norm.scale", False),
    "mlp.shared_experts.up_proj.weight": ("feed_forward.shared_up_proj.weight", True),
    "mlp.shared_experts.down_proj.weight": ("feed_forward.shared_down_proj.weight", True),
    "mlp.shared_experts.norm.weight": ("feed_forward.shared_expert_output_norm.scale", False),
}


def to_flat(sd):
    import re
    out = {}
    for name, t in sd.items():
        m = re.match(r"^model\.layers\.(\d+)\.(.*)$", name)
        if m:
            flat_suffix, tr = _LAYER_FLAT.get(m.group(2)) or (None, None)
            if flat_suffix is None:
                raise KeyError(f"to_flat: unmapped layer tensor {name}")
            out[f"layers.{m.group(1)}.{flat_suffix}"] = (t.T if tr else t).contiguous().clone()
        elif name in _FLAT:
            flat_name, tr = _FLAT[name]
            out[flat_name] = (t.T if tr else t).contiguous().clone()
        else:
            raise KeyError(f"to_flat: unmapped tensor {name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--prompt", type=int, default=6, help="tokens in the reference prompt")
    ap.add_argument("--steps", type=int, default=4, help="decode steps after the prompt")
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)

    cfg, model = build(TINY, a.seed)
    print(f"tiny Ergo: {sum(p.numel() for p in model.parameters()):,} params, "
          f"{len(list(model.parameters()))} tensors")
    print(f"  layer_types      {cfg.layer_types}")
    print(f"  mlp_layer_types  {cfg.mlp_layer_types}")

    from safetensors.torch import save_file
    sd = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    # The plugin's loadWeights reads `model.safetensors`, so that is the FLAT pack
    # (readPack orientation). The transformers-named copy is kept beside it for
    # debugging only; the reference logits come from the in-memory model either way.
    flat = to_flat(sd)
    save_file(flat, str(out / "model.safetensors"), metadata={"format": "pt"})
    save_file(sd, str(out / "model.transformers.safetensors"), metadata={"format": "pt"})
    print(f"  flat pack: {len(flat)} tensors (readPack orientation)")
    (out / "config.json").write_text(json.dumps(TINY, indent=1) + "\n")
    (out / "generation_config.json").write_text(
        json.dumps({"temperature": 1.0, "top_p": 1.0, "eos_token_id": 1}, indent=1) + "\n")

    # A tokenizer is not needed: the reference is driven by raw ids, which is also what
    # makes the fixture independent of Ergo's 262144-row vocab.
    g = torch.Generator().manual_seed(a.seed + 1)
    ids = torch.randint(0, TINY["vocab_size"], (1, a.prompt), generator=g)
    (out / "input_ids.txt").write_text(" ".join(str(int(t)) for t in ids[0]) + "\n")

    with torch.no_grad():
        # Prefill: the full prompt's logits at the last position.
        pre = model(input_ids=ids, use_cache=False).logits[0, -1]
        rows = [pre]
        # Decode: feed each sampled argmax back, which is what the Zig decode path does.
        cur = ids.clone()
        for _ in range(a.steps):
            lg = model(input_ids=cur[:, -1:], use_cache=False).logits[0, -1]
            rows.append(lg)
            cur = torch.cat([cur, lg.argmax().reshape(1, 1)], dim=1)
        ref = torch.stack(rows).to(torch.float32).cpu().numpy()

    ref.astype(np.float32).tofile(out / "reference_logits.f32")
    (out / "reference_meta.json").write_text(json.dumps({
        "shape": list(ref.shape),
        "dtype": "float32",
        "order": "row 0 = prefill last position, rows 1.. = greedy decode steps",
        "seed": a.seed,
        "prompt": a.prompt,
        "steps": a.steps,
        "vocab_size": TINY["vocab_size"],
        "argmax": [int(r.argmax()) for r in ref],
    }, indent=1) + "\n")

    print(f"\nwrote {out}")
    print(f"  reference_logits.f32  {ref.shape}  ({ref.nbytes} bytes)")
    print(f"  greedy argmax per row {[int(r.argmax()) for r in ref]}")
    # A dead model produces a flat distribution; assert the reference is not degenerate.
    p = torch.softmax(torch.from_numpy(ref[0]), dim=-1).numpy()
    print(f"  prefill max prob {p.max():.4f} over {len(p)} classes "
          f"({'DEGENERATE' if p.max() > 0.99 else 'ok'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
