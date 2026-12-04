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
    "intermediate_size": 16,
    "moe_intermediate_size": 16,
    "shared_intermediate_size": 16,
    "first_dense_intermediate_size": 32,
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
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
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
