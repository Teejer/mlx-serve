# Revisit notes: upstream PR #1810 (DeepSeek-V4.1 Engram LRU + GPU-resident arm)

Date: 2026-12-16 · Upstream: ddalcu/mlx-serve#1810 (closed) · Branch: `feat/dsv41-engram-gpu`

## Why it was closed

- The auto-sized LRU is throughput **parity** on a 512 GB machine; its remaining value is the resident-budget plumbing, not speed.
- The GPU-resident Engram arm is **no faster and hits a Metal OOM** under sustained load.

## Setup

- Pack: `/Volumes/NVME/DeepSeek-V4.1-Flash-1214-EXL3-r6`, served by the in-tree `deepseek_v41` plugin.
- M3 Ultra, 512 GB RAM, Metal working set 480 GB, macOS 27.x, Zig 0.17.1.
- `zig build -Doptimize=ReleaseFast`; one server at a time on port 11234, verified alone.
- Fresh boot, cache-busted prompt (per-request nonce, `cached_tokens=0` verified), medians over 3+ reps.

## Builds

- **head**: `5e5cbc64` + `2d6e2759` (mechanical `resident_bytes` fix: bailing_hybrid, glm5_next, qwen4_exp still exported the 5-arg hook, so the head commit does not compile in a clean checkout).
- **GPU arm**: local branch `gpuarm-rebased` = `86097090` (GPU-resident tables + auto LRU) + `3cd2a958` (review fixes) + `89b72ba0` (same compile fix), rebased onto `5e5cbc64`. **Not pushed anywhere.**

## Results

### LRU A/B (fresh server per rep, 3 reps each, EXL3-r6)

| Arm | LRU size | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|---|
| auto | 164,068 MiB | 1,523 / 1,293 / 1,506 (median 1,506) | 64.4 / 66.7 / 73.1 (median 66.7) |
| 256 MiB | 256 MiB | 1,519 / 1,493 / 1,497 (median 1,497) | 72.6 / 74.7 / 73.2 (median 73.2) |

Prefill parity (+0.6%); decode swings 30–84 tok/s across all runs on this model, so its delta is not resolvable.

### GPU-resident arm vs head (13.8k-token prompt, n = requests that completed)

| Build | n | Prefill median | Decode median | 8-stream median | Stability |
|---|---|---|---|---|---|
| head | 13 | 1,509 tok/s | 71.5 tok/s | 66.4 tok/s | 13 requests + 4 sweeps, no failure |
| GPU arm | 10 | 1,524 tok/s | 78.3 tok/s | 64.8 tok/s | Metal OOM after 7 requests |

### The OOM

- `kIOGPUCommandBufferCallbackErrorOutOfMemory`, then `OutOfMemory` 503s, after ~7 full-prompt requests.
- Working set: 198.2 GB weights + 2 × 80.1 GB no-copy tables ≈ 358 GB of 480 GB, before KV cache or prefill transients (the arm log itself counts each table into the "weights" figure: 198.2 → 278.4 GB after one).
- `ps` RSS stays ~7 GiB; Metal allocations do not appear there.
- Reproduced twice: once before a reboot and once right after it, with a single server running.
- Intermittent, not fatal: the server kept serving later sweeps at reduced speed.

## Context worth remembering

- **Pack mix-up**: earlier numbers (including the PR description's "measured parity" claim for the Metal-buffer arm) were taken on an oQ4e quant by mistake. Every figure above is EXL3-r6.
- Page cache explains the LRU parity: on 512 GB the pack's pages are already cached, so holding rows in an LRU adds nothing. A smaller-memory target is where it could matter.
- Decode measurements need more samples or a fixed token count; the current spread is 3×.

## Revisit when

- There is a target with less RAM (the LRU's actual use case), or
- A GPU-arm design that bounds the working set exists (e.g. one table armed, a page-capped window, or an LRU over the no-copy mapping).
