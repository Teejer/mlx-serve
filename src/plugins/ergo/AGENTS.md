# ergo — Amazon Ergo 1.1T MoE

Shared rules live in `src/plugins/AGENTS.md`. This folder's own rules, and everything
about Ergo that was established from the checkpoint rather than assumed.

## Status

| piece | state |
|---|---|
| `config.zig` — claim + parse + derived layout | written, compiled, conformance green |
| `plugin.zig` — table, bill, load, forward | written; conformance green (prefill/decode/verify finite `[rows,vocab]`), **parity-verified** against the transformers 5.26 reference (`parity_test.zig`: argmax match, max&#124;diff&#124; ~0) |
| pack converter / allocator / imatrix collector | written and validated; packs are **PACK VERIFIED** by `tests/verify_ergo_pack.py` (geometry re-solved per tensor) |
| quantized load path (the real pack) | written and **verified end-to-end** on a quantized fixture and on the real packs: `Ergo-1.1T-MLX-iQ458` (461 GB, uniform 3-bit routed experts + 8-bit head/embed) serves coherent text through this plugin |
| MoE gather arms | decode/verify: fused `gatherQmvAct` at 2–8 rows, stock unsorted `gather_qmm` at 1 row (measured faster there); prefill: sorted gather (argsort → `sorted_indices` → unsort). A/B on iQ458: prefill 58.6 → 192.8 tok/s, decode 17.9 → 18.3 tok/s |
| batched decode tick | not written; `batches_decode` undeclared (caps and the base agree) — the largest remaining throughput lever |

The converter is crash-safe as of `93885589` (a shard's tensors flush before the resume
state claims them).

## Geometry, from the real safetensors headers

Not from the config JSON, which disagrees with the checkpoint in places.

| | |
|---|---|
| total / active | 1.1056 T / 54.76 B per token |
| layers | 64; layer 0 dense (`first_dense_intermediate_size` 32768), 63 MoE |
| routed experts | 256 per MoE layer, top-8, `moe_intermediate_size` 4096 |
| shared expert | `shared_intermediate_size` 8192, always on |
| attention | `wqkv` fused `[10240, 8192]` = 64 q heads + 8 kv heads at `head_dim` 128; `wo` `[8192, 8192]` |
| hybrid attention | global every 4th layer → 16 full, 48 sliding at window 512 |
| rope | **sliding layers only, interleaved pairs.** The 16 full layers are NoPE |
| vocab | 262144, `tie_word_embeddings: false` — `tok_embeddings.weight` F32 **and** `output.weight` BF16, both 2.147 B |
| context | 1048576, `rope_theta` 1e6 |

Routed bank sizes: `up_proj` packs `[256, 4096, 4096]` u8 → logical `[256, 4096, 8192]`;
`down_proj` packs `[256, 8192, 2048]` u8 → logical `[256, 8192, 4096]`. Each is
8.59 B parameters, 17.18 B per layer, 1.0823 T over 63 layers — 98% of the model.

## Weight names: the checkpoint is NOT transformers'

Of 1275 keys, exactly **one** overlaps. `tests/ergo_imatrix_collect.py:NAME_MAP` is the
whole translation; the parts that bite:

- `gate_kernel` ships `[hidden, experts]` = `[8192, 256]` against the module's
  `[experts, hidden]` — **transposed**.
- Both routed banks ship transposed (`is_transposed=True` on `ErgoExperts`):
  checkpoint `[E, moe_inter, hidden]` → module `[E, hidden, moe_inter]`.
- `attention_norm`/`ffn_norm`/`post_attention_norm`/`post_ffn_norm` map to
  `input_layernorm`/`pre_feedforward_layernorm`/`post_attention_layernorm`/
  `post_feedforward_layernorm` — the names do not line up positionally.
- `post_attention_residual.scale` / `post_ffn_residual.scale` → the two
  `ErgoResidualGate.weight`.
- `router_bias` → `mlp.gate.e_score_correction_bias`, a **buffer**, not a parameter.
- Bare names throughout: `tok_embeddings.weight`, `output.weight`, `norm.weight`,
  `layers.N.*`. Needs `weight_prefix = ""` — the DeepSeek V4/V4.1 precedent at
  `src/sdk/config/model.zig:4015`.

## Traps already hit, all silent

1. **The sliding window is not enforced by the mask.** transformers'
   `create_sliding_window_causal_mask` and `create_causal_mask` both return `None`
   here (no padding, no cache), and `sdpa_attention_forward` — the implementation that
   resolves once the model is built — never reads `sliding_window`; `ErgoAttention`
   passes it down and sdpa swallows it into `**kwargs`. Ergo's own
   `eager_attention_forward` does the same. Left alone, 60 of 64 layers attend over the
   whole sequence and nothing errors. The banded mask has to be built explicitly
   (`tests/ergo_imatrix_collect.py:sliding_causal_mask`).

2. **No norm is delta-encoded.** `ErgoRMSNorm` is `F.rms_norm(h, shape, weight, eps)` —
   a direct multiply — and `ErgoExpertNorm` is `normalized * weight[expert_ids]`. The
   `+1` folding the house applies to Qwen3.8/Qwen4Exp must NOT be applied here. Both
   declare their weight `float32` and apply it in f32 before rounding to the activation
   dtype; every norm in the checkpoint is F32 and the pack keeps it F32.

3. **The experts are `relu2`, not SwiGLU.** `ErgoExperts.act_fn = ACT2FN["relu2"]`, and
   there is no `gate_proj` — one `up_proj` then one `down_proj`. A plugin that reaches
   for a gated MLP by habit will read a tensor that does not exist.

4. **MPSGraph refuses `x @ bank[e]`** for most `e` on a bank whose storage exceeds
   INT_MAX elements. e=0 and e=255 work; e=1..128 all fail. Non-monotonic, so it is a
   view/offset bug in the graph compiler, not an overflow to reason around. Copying the
   slice into its own allocation compiles fine — that is what the collector's `slab`
   does, and the plugin's expert gather will need the same treatment.

5. **`mx.quantize` returns scales/biases in the INPUT dtype.** Feeding it f32 stores
   8 bytes per group instead of 4 and costs 67.6 GB on the routed bank alone. Cast to
   bf16 first, and round `(s,b)` to the stored dtype before the final q.

6. **`dequant_mxfp4` must collapse its broadcast.** `e.reshape(E,out,in/32,32) *
   exp2(exp)[...,None]` is 4-D; without the final `.reshape(*e.shape)` the caller hands
   `mx.quantize` a matrix whose last dim is 32 and dies on `group_size=64`. The bug was
   in the original `scripts/convert_ergo_weights.py`, which had never been run.

7. **The 16 full-attention layers are NoPE.** `ErgoConfig.convert_rope_params_to_dict`
   rewrites a flat checkpoint rope block into
   `{"sliding_attention": {...}, "full_attention": None}`, and its own comment says why:
   *"Flat checkpoint parameters describe sliding attention. Full attention uses no
   position embeddings."* `ErgoRotaryEmbedding.__init__` then `continue`s past the
   `None`, so `rope_type` holds only `sliding_attention`, and `ErgoModel.forward`'s
   `position_embeddings.get("full_attention")` is `None` — which
   `ErgoAttention.forward` guards with `if position_embeddings is not None`. Verified
   against transformers 5.26: `rope_type == {'sliding_attention': 'default'}`, and a
   `full_attention` lookup raises `KeyError`. The checkpoint stores no rope buffers at
   all (no `inv_freq`/`cos`/`sin` tensor among the 1275 keys), so this is the trained
   behaviour, not a default. A plugin that ropes every layer — which is what every
   other decoder plugin does, and what `DecoderAttention` does unconditionally — gives
   the 16 global layers a rotation the model never saw.

8. **The sliding layers' rope is INTERLEAVED, and the SDK's attention cannot say so.**
   Ergo's `rotate_half` is `x[..., ::2]` / `x[..., 1::2]` re-stacked — adjacent-pair
   rotation, GPT-J's convention, which is mlx's `traditional=true`. Its
   `repeat_interleave(freqs, 2)` builds the matching cos/sin. But
   `bases/blocks/decoder_attention.zig:355` hardcodes `traditional=false` (NeoX
   split-halves) in both `ropeAt` and `ropeDyn`, and `Geo` has no field to override
   it. `bailing_hybrid/mla.zig:101` shows the way out — it calls `mlx_fast_rope`
   directly with `cfg.rope_interleaved_pairs`. So Ergo's attention is a block of its
   own, not `DecoderAttention(.{})`: it needs `traditional=true` on the 48 sliding
   layers and no rope at all on the 16 full ones.

9. **`shared_up_proj`/`shared_down_proj` are stored [in, out] and must be
   transposed before quantizing.** They are the only quantized tensors the
   checkpoint stores transposed (`_RAW_TRANSPOSED` in the reference), and
   `shared_intermediate_size == hidden_size == 8192`, so the mistake is
   completely silent: the shapes and the geometry solve stay valid and the
   shared expert just computes `x@W` instead of `x@W.T` in every MoE layer. The
   quantized path reads `[out, in_packed]` (`qmatmul` with `transpose_w`), so
   the converter must transpose first. Symptom: the model loads and generates
   without error but collapses to one token (a run of `(`). The dense path is
   the opposite convention (`[in, out]`, plain matmul), which is why
   `gate_kernel` stays as stored. `tests/dump_ergo_quant_fixture.py` shows the
   expected orientation per tensor class.

## The pack contract

`tests/convert_ergo_weights.py --verify` re-solves every weight the way
`affineParamsFromGeometry` will and refuses the build on a mismatch. What it writes:

- routed banks stacked `[E, out, in*bits/32]` uint32 — the `gather_qmm` layout DSV4
  uses — with bf16 `scales`/`biases` at `[E, out, in/gs]`.
- The e8m0 `_scale` siblings (33.8 GB) are **consumed** by the dequant and never
  written. They must not be counted in the dense residue.
- `config.json`: `quantization_config` is **popped** — Ergo's source carries
  `{"quant_method": "mxfp4"}`, and a `quantization_config` naming a `quant_method` is a
  foreign checkpoint layout every plugin refuses. Top-level `quantization` carries the
  dominant width plus per-tensor overrides.
- Per-tensor bits are solved from packed geometry at load; the override map is
  decorative for mlx-serve and load-bearing for mlx-lm.

Budget that produced the current pack: 400 GB, floor 2-bit/g64, last 2 layers pinned
4-bit/g64 (the agent-loop guard), objective `rel`. 2-bit is forced — 3-bit experts alone
are 473 GB, leaving 14 GB of headroom on a 512 GB Ultra.

## The quantized load path (the next step)

The forward already runs quantized weights — `Linear.matmul` (`qmatmulBits`) runs an
affine pack once `s`/`b`/`bits`/`group_size` are set, and `gatherExpertMm` runs a
quantized bank once `bank.s.ctx != null`. So this is a `readPack` change, not new
forward code. Three tensor classes:

1. **Linear weights** (`wqkv`, `wo`, `shared_up_proj`, `shared_down_proj`): `weight`
   U32 `[out, in*bits/32]` + `scales`/`biases` BF16 `[out, in/gs]`, quantized along
   `in`. Read all three, resolve `bits`/`group_size` from the packed geometry
   (`affineParamsFromGeometry`, `src/sdk/quant/params.zig` — the converter's
   `solve_geometry` is its mirror), set `Linear.{w,s,b,bits,group_size,mode=.affine}`.
2. **Routed banks** (`up_proj`, `down_proj`): `[E, out, in*bits/32]` U32 +
   scales/biases `[E, out, in/gs]`, the `gather_qmm` layout. Same treatment; the Bank
   carries `qp`. The forward's `expertMmLocal` already reads them.
3. **`gate_kernel`** — now **dense in the pack**. It shipped 4-bit quantized along
   the EXPERTS axis while the router contracts over hidden (8192) and `qmm` wants
   `[out, in]` along `in`, and it was uncalibrated (absent from the imatrix) — a
   routing-quality risk. Re-converted dense: `classify` returns it non-quantizable, so
   the converter passes it through at source BF16 `[8192, 256]` (~1 MB/layer, ~268 MB
   total). The load path reads it as a dense Linear exactly like the norms/gates — no
   dequant, no axis fix. (`alloc-dense-router.json` is the allocation with the 63
   gate_kernel entries stripped, so `config.json`'s quantization section stays honest.)

Norms / gates / `router_bias` are pass-through dense, as today. Bits/group_size come
from packed geometry, not `config.json`'s `quantization` overrides (decorative for
mlx-serve, load-bearing for mlx-lm).

**Streaming**: 400 GB fits under the 488 GB wire limit with ~88 GB spare, so a resident
load is viable; leave `experts_stream` undeclared until a pack that does not fit (or a
tighter memory target) needs it — `expectStreamedExperts` gates that path once declared.

**Testing**: the dense fixture stays for conformance/parity. The quantized path needs a
quantized pack to load — the real 400 GB (slow) or a small quantized fixture (the
conformance suite's `quantizeExperts` shows the machinery). The tightest loop is a
quantized fixture whose logits are checked against the dense fixture's.

## Serving envelope

54.76 B active per token against 819 GB/s:

| recipe | pack | GB/token | ceiling | realistic |
|---|---|---|---|---|
| 2-bit experts, 4-bit tail, 8-bit lm_head | 356 GB | 23.4 | 35 tok/s | 14–24 |
| + 16 layers at 3-bit | 400 GB | 24.5 | 33 tok/s | 13–23 |
| bf16 tail | 385 GB | 53.8 | 15 tok/s | 6–11 |

KV is cheap because of the hybrid attention: 16 global layers at 64 KB/token, plus a
512-row local ring. 8.6 GB at 128K, 68.7 GB at the full 1M.

`Amazon-FMR/Ergo-dspark` (6.5 GB, `DSparkDraftModel`, 5 layers, taps target layers
1/16/31/46/61) is the speculative-decoding draft. With 55 B active it is the obvious
throughput lever; `Caps.exact_drafted` and the MTP/verify lanes are what it would need.

## Forward: the SDK surface it should be built from

Written, and green: conformance (prefill/decode/verify finite `[rows,vocab]`) and
parity against the transformers 5.26 reference. It is a **custom forward over
`run_mod.tableForward`**, not a hybrid-based one — see "Why no base carries Ergo"
below for why neither `Decoder` nor `Hybrid` fits (stateless seam; hardcoded SwiGLU).
The compile-safety rule still governed the build: `build/plugins.zig:34` registers any
folder that has a `plugin.zig`, and one that does not compile fails configure for EVERY
plugin in the tree, not just ergo — so the forward stayed out of the tree until it
compiled. The survey below is the SDK surface it draws on.

The foundation is `src/sdk/bases/hybrid.zig`: `Hybrid(comptime spec)` yields a
`Layer`, a `Weights`, `forward(w, shared, g, ids, run)` and a `tableForward` already
wired to the ABI. Ergo is a hybrid model in the sense that base exists for — per-layer
variation in attention type AND in FFN type — so the spec should carry both axes
rather than the forward branching on layer index by hand.

| Ergo component | SDK surface | note |
|---|---|---|
| hybrid attention, 16 global / 48 sliding @512 | `bases/hybrid.zig`, `blocks/attention/{contract,dec_attn,batched,gates}.zig` | `LayerCache.kind` already has `.sliding` and a `window` field; `config.zig` derives `layer_is_global` |
| fused `wqkv` `[10240, 8192]` | `blocks/linear`, `Scope.project` | split 64 q heads / 8 kv heads at `head_dim` 128 AFTER the projection, as `ErgoAttention.forward` does |
| `q_norm` / `k_norm` on head_dim 128 | `blocks/norms` | per-head, not per-hidden — they are `[128]`, applied before rope |
| two learned residual blends | `blocks/hc/` (`hc_decode2`, `hc_prefill`) | `sigmoid(w)*branch + sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))*residual`. Nearest existing machinery is `qwen4_exp`'s hcRead/hcWrite |
| 256-expert top-8 gather, `relu2` | `blocks/moe/{contract,experts,routing,gather_qmv,decode}.zig` | `contract.Gather` is the gather_qmm contract: `geometry`/`prepare`/`run`/`reference`/`simulate`/`check`. **`relu2`, not SwiGLU** — there is no gate_proj |
| router `gate_kernel` + `router_bias` | `blocks/moe/{router_kernel,routing}.zig` | sigmoid top-k, `routed_scaling_factor` 2.828…, bias added to scores BEFORE topk |
| per-expert output RMS norm `[256, 8192]` | `blocks/moe/experts.zig`, `ErgoExpertNorm` | `normalized * weight[expert_ids]`, f32 weight |
| shared expert (always on) | `blocks/moe/experts.zig` | `shared_up/down_proj` + `shared_expert_output_norm` |
| dense layer 0, intermediate 32768 | `blocks/mlp` | `mlp_layer_types[0] == "dense"` |
| 262144-wide head, untied | `blocks/embedding.zig` | `output.weight` is BF16 and separate from `tok_embeddings.weight` (F32) |
| experts streamed, not resident | `Streamed.forLoad`, `moe.bindStreamed`, `Caps.experts_stream` | 338 GB of experts cannot be resident; the house rule is two SDK calls and one cap |

`Caps` to set: `batches_decode`, `moe`, `long_ctx` (1M positions), and
`experts_stream`. Leave `batch_pads_kv` at its default unless the batched tick is
written to read each slot's own cache — the house rule is that declaring it false
wrongly costs ~40% of batched throughput (Inkling 2: 386 vs 636 tok/s at 32 users).

### Why no base carries Ergo, and what a custom forward composes from

Checked, not assumed. Neither shipped base fits, and the reasons are structural:

- **`bases.Decoder` / `bases.Hybrid`**: their seam is the residual add, and
  `Seam.Weights = void` (`bases/blocks/seam.zig:40,71`) — the seam is stateless.
  Ergo's `ErgoResidualGate` needs a per-layer `[hidden]` weight *and* the residual
  it blends with. `Seam.mid` does receive `h` (the residual) and `delta` (the
  branch), so the blend is computable there, but there is no slot to carry the gate
  weight into it. The base's `Layer` is `{input_norm, mixer, post_norm, mlp}` — four
  fields, no gate.
- **`blocks.moe.Moe`**: its expert activation is hardcoded SwiGLU (`swigluAct`,
  `moe.zig:270`); `HiddenAct.relu_sq` exists in `blocks/mlp/activations.zig` but is
  not wired into the block's routed path. It has no post-expert-norm slot, and its
  shared expert is *gated or always-added* — Ergo needs always-added **plus** a
  per-expert RMS norm (`ErgoExpertNorm`, `[256, 8192]` f32) applied per routed
  expert before the top-k weighting.

So the forward is its own, over `run_mod.tableForward`, which is generic over any
`Base` with a `forward(w, shared, g, ids, run) !Out` and a `batches_decode` decl —
`run.zig:run()` calls `Base.forward` and nothing else. The pieces it composes from
all exist and are tested:

| Ergo needs | primitive | note |
|---|---|---|
| fused `wqkv` | `blocks/linear.Linear` | one projection, split after |
| per-head q/k norm | `Graph.rmsNorm` on `[1,S,h,hd]` | before rope, f32 weight |
| interleaved rope | `mlx.mlx_fast_rope(..., traditional=true, ...)` | `bailing_hybrid/mla.zig:101` is the precedent; `DecoderAttention` cannot do it |
| NoPE on the 16 full layers | skip the rope call | `Geo.nope` exists but the block applies rope unconditionally otherwise |
| sliding band | `blocks/sliding.bandMask` / `bandOnce` | the window the mask helpers return `None` for |
| router | `routing.hy3RoutingChain(logits, bias, k, .norm=true, .scale=routed_scaling_factor)` | **exact match, verified against `modeling_ergo.py:377-392`**: sigmoid → +bias → topk → gather unbiased → renorm `/(sum+1e-20)` → ×scale → bf16 round-trip. The chain's final bf16 cast (`routing.zig:361`) is NOT a deviation — Ergo ends with `.to(hidden_states.dtype).float()`, the same rounding (an earlier note here claimed Ergo keeps f32; it does not) |
| expert gather | `moe/experts.gatherExpertMm` | pure matmul, **no activation** — the caller applies relu2 between up and down |
| relu2 | `blocks/mlp/activations.reluSquaredOp` | `max(x,0)^2`, preserves input dtype |
| decode gather with relu2 fused | `moe/gather_qmv.gatherQmvAct(..., act_relu2=true)` | the decode-step arm; prefill uses `sortedGather` + a separate `reluSquaredOp` |
| shared expert | `blocks/linear.Linear` ×2 + `Graph.rmsNorm` | always added, then normed |
| residual gate | `Graph.sigmoid` / `sqrt` / the softplus form | `sigmoid(w)*branch + sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))*residual` |

The conformance suite is the gate, and it is not satisfiable by a table:
`expectForward` runs **prefill, decode, verify and batched_rows**, and
`abi.declaresMode` returns true for the first three unconditionally, so a plugin
that declares only `batches_decode` still has to serve prefill, decode and verify
with finite `[rows, vocab]` logits. `conformanceFixture` must therefore be a real
tiny pack — `tests/dump_ergo_fixtures.py`'s 4-layer Ergo is the shape, and
`fixture.safetensors` writes F32, which is what the dense fixture path reads.

### Graph ownership: the four verbs, and the two ways to get them wrong

`Graph` is a refcounted ownership list, not an evaluator — `call`/`adopt`/`keep`/
`drop` decide who frees what, and `deinit` frees every entry exactly once. The
first conformance run died on two of the four wrong combinations:

- **`call(f, args)` already adopts** its output into the graph. Wrapping it in
  `adopt` again puts the *same handle* in the list twice; `deinit` then calls
  `mlx_array_free` twice on a refcount-1 handle — a double-free that leaves any
  `keep`ed handle dangling. (`counted()` is a no-op outside test builds, so it
  does not save you.) A raw FFI output is the opposite: nobody owns it, so it
  needs `adopt`, never a bare use.
- **`keep(x)` moves a graph-owned array up**: it makes a *second* handle and
  adds it to this graph; the original stays owned by its own graph and is freed
  at that graph's `deinit`. That is the decoder's scope-exit pattern
  (`decoder.zig:95`: `h = try g.keep(end.h)`). Applying `keep` to a raw FFI
  handle instead orphans the original's reference — a leak per call, silent.
- **`drop(x)` asserts `x` is THIS graph's** (`g.owned.remove(x)` must find it).
  Dropping a scope-owned array through the parent trips `std.debug.assert` in
  test builds and is a silent no-op in release — the scope's `deinit` is what
  frees it, so the drop is never needed at a scope exit.

The rule of thumb: raw FFI → `adopt`; scope → parent → `keep`; never `adopt` a
`call` result, never `keep` a raw handle, never `drop` across graphs.

## Verification available before the pack exists

`tests/dump_ergo_fixtures.py` builds a 4-layer Ergo exercising all four
dense/sparse × full/sliding combinations from a seed, and writes the logits
transformers produces. That is the oracle a Zig forward is compared against, and it
needs no Ergo weights — so the forward can be developed and checked against it
before the 400 GB pack is finished.

`tests/verify_ergo_pack.py` (140 checks) and `tests/check_imatrix_coverage.py` are
numpy-only and import mlx lazily, so both run on Linux: verify from archpro while
macinf keeps its whole memory budget for the pack.

## Serving envelope on 512 GB

`iogpu.wired_limit_mb` is set to 499712 (488 GB). A 400 GB pack leaves 88 GB under the
wire — 79 GB at 128K context, 71 GB at 256K, 19 GB at the full 1M. That is what makes
400 GB the right budget here, and it is also why 3-bit experts are not an option:
473 GB + 8.6 GB of KV leaves 6 GB of slack.

Measured, not estimated: a 464.9 GB pack (434 GiB resident) loads its 128 shards, then
the process is SIGKILLed at the wired limit before it serves (twice, with the machine
otherwise idle). 403 GB serves fine. The practical ceiling is ~440 GB of pack: the
runtime adds ~15 GB (8 GB MLX buffer pool, KV slots, the dense embedding) on top of the
weights, so budget pack_size + 15 GB <= 480 GB. (The user's root cron now raises
`iogpu.wired_limit_mb` to 503808 at boot — 492 GB — which is what lets the 461 GB
iQ458 pack serve: 461 + ~15 GB runtime < 484 GB ceiling.)

The served iQ458 pack's config sets `num_experts_per_tok: 6` (the checkpoint's 8
renormalized down): identical 4-layer probe agreement (21/24 first-token top-8),
equal-or-better full-depth completions, +19% prefill / +9% decode. Measured and
rejected for this pack: 4-bit lm_head (17/24 probe), row-exact lane projections at
decode (17.9 vs 18.3 tok/s stock), FP16 prefill lever (183.8 vs 191.7 tok/s),
8-bit KV at 32k context (15.6 vs 18.3 tok/s; still useful as a memory measure past
~256k), DQ-GEMM expert arm (164 ms vs 65 ms sorted gather at S=2048, microbench).
