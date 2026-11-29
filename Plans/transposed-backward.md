# Transposed (per-splat) raster backward (PERF-GS, BSD-3) - plan, 2026-11-29 (Bones)

## Why

`&gputimes=1` (Research/parity-matrix.md, gt 2026-10-10): raster_backward is ~60% of a training step's GPU time and 7x the forward
(Counter 14.15 ms of 23.4 ms timed; Train 7.22 of 12.2). The cost is structural: all 256 pixels of a tile walk the tile's keys back
to front in lockstep, and EVERY key ends in a 256-wide workgroup reduction (8 barriers). A barrier-free version with float atomics lost
(nb, 10-10): WebGPU has no float atomicAdd, and the compare-exchange loops contended more than the barriers cost.

PERF-GS (Electronic Arts, BSD-3-Clause, `shaders/rasterize/tile_binned/backward_persplat.slang`, read in `_scratch/perf-gs`) turns the
loop inside out: each 32-lane subgroup owns a BUCKET of 32 consecutive keys of the tile, each lane one key, and the subgroup walks the
tile's pixels; every lane sums its key's gradient over the pixels IN REGISTERS. Per pixel, the lanes rebuild their transmittance and the
colour in front of them with subgroup prefix scans, starting from a checkpoint the forward wrote at the bucket's start
((T, RGB) at that pixel after the keys before the bucket). No reduction across pixels, no barrier per key.

For us it needs NO atomics at all: one lane = one key = one slot of grad_a / grad_b / grad_c (the per-key layout the scatter pass
already folds), so the lane writes its sums directly. densify_abs keeps its per-key add (one CAS per key, as now).

## Design

1. **Forward checkpoints** (raster_forward): at every 32nd key of a tile's list, each pixel stores (T, R, G, B) before that key.
   fp16 pairs (2 x u32 a pixel a bucket) = 8 bytes x 256 px = 2 KB a bucket = 64 bytes a key. Counter late at ~4M keys = 256 MB:
   over the 128 MiB per-binding guarantee, so either (a) split across bindings like grad_a/b/c, (b) store only buckets some pixel of
   the tile reaches (PERF-GS live_buckets), or (c) f16 T + RGB in 6 bytes. Measure the real key counts first (Truck, Bicycle, Counter).
2. **Backward**: workgroup = tile, 256 threads = 8 subgroups of 32 (subgroup size 32 required: NVIDIA, and AMD/Intel when they report
   32; otherwise the current backward). Subgroup w takes buckets w, w+8, ... For each pixel p of the tile (pixel-major loop; the
   per-pixel constants dL/dC, T_final, C_total, end_idx staged in workgroup memory once):
   - lane i: alpha_i at p (0 past the pixel's end_idx or under MIN_ALPHA, as now); exclusive subgroup scans give
     T_i = T_ckpt x prod_{j<i}(1 - alpha_j) and C_front_i = C_ckpt + sum_{j<i} alpha_j T_j c_j.
   - colour behind i (what the current walk calls `rec`, times T): C_total - C_front_i - alpha_i T_i c_i, so
     dL/dalpha_i = T_i (c_i . dL) - (C_total - C_front_i - alpha_i T_i c_i) . dL / (1 - alpha_i), plus the background / sky terms
     (T_final / (1 - alpha_i) x their dot) exactly as now.
   - accumulate the 9 per-key gradients and |dCentre| in registers.
3. **Terms that ride on the backward**, each needs its transposed form before this can be the default:
   - DEPTH (inverse depth is a 4th colour channel): checkpoint it too (5th value) or recompute.
   - FREE (free space): needs per pixel T_f, the transmittance at the in-front boundary; the forward can write it (one float a pixel).
   - SKY, background: per-pixel constants, unchanged.
4. **Gate**: the new backward vs the current one on the TrainerGate scenes - per-key gradients equal to float rounding (both walk the
   same terms; the order of additions differs), plus the existing FD-verified CPU oracles; red check by mutation.
5. **A/B**: gputimes per pass on Counter and Train (the gt protocol) and 7K wall time + held-out scores on the parity scenes.

## Profile on today's defaults (2026-11-29, bones-tbwd-profile, &gputimes=1, late in a 7K parity run)

| Scene | GPU ms/step (timed) | raster_backward | raster_forward | backward / forward | peak keys a view |
|---|---|---|---|---|---|
| TruckFull | 16.68 | 8.54 (51%) | 1.09 | 7.8x | 1.09M (469K splats, mid densify) |
| Counter | 29.14 | 17.27 (59%) | 2.23 | 7.7x | 3.56M (550K splats) |

Still the largest cost by far. gsplat-class backwards run ~2-3x their forward; at 3x, Counter's step would drop from ~29 to ~18 GPU ms.

**Checkpoint size decided:** at 32 keys a bucket (64 B a key) Counter needs 228 MB - over the 128 MiB per-binding guarantee. Buckets of
64 keys, one subgroup walking them as two 32-lane halves (the first half's inclusive T and colour carried into the second by one
broadcast), halve it: 32 B a key, Counter 114 MB, split across two bindings (as grad_a/b/c) so a larger scene still fits.

## First step (was)

Measure today's per-pass profile (`&gputimes=1`, Counter + Truck, late in training) and the peak key count per view, to size the
checkpoint buffer and confirm the backward is still the largest cost on today's defaults. Then the forward checkpoints + a backward
without DEPTH/FREE (opt-in `&tbwd=1`, refusing to run with those on), gated, timed; the extra terms after it pays off.

## Results (2026-11-29)

v1 (a4e4da9) and v1.1 (footprint rectangle + no-hit skip): TrainerGate PASS on both (2D gradients vs the CPU oracle 0.15 ppm mean, max
5.9, = the old backward); mutation red check (behind-colour term zeroed) FAILS at 26,527 ppm as it must. Quality equal. But SLOWER,
7K parity protocol with free space off, one run at a time (base repeats within 1%):

| Scene | old backward | v1 | v1.1 |
|---|---|---|---|
| TruckFull | 127.5 / 128.7 s | 132.2 s (+3.7%) | 131.7 s (+2.3%) |
| Counter | 213.2 / 213.4 s | 232.0 s (+8.8%) | 234.3 s (+9.8%) |

The pixel rectangle did not help Counter, so per-pixel work is not the main cost. Suspect: LOAD BALANCE. A workgroup is one tile with
8 subgroups and a tile of N keys has ceil(N / 64) buckets: a tile under 64 keys idles 7 of 8 subgroups, 11 buckets over 8 subgroups
idle 5 in the second round. PERF-GS dispatches buckets across tiles (its flat backward). Next: measure raster_backward_t with
&gputimes=1 and the keys-per-tile spread before redesigning to a flat (tile, bucket) dispatch.

**Measured (&gputimes=1, Counter late, v1.1):** raster_backward_t **19.43 ms** vs the default raster_backward 17.27 (+12%); the forward
with checkpoint writes 2.36 vs 2.23 (+6%). The kernel itself is slower, not the plumbing. v2 needs both of PERF-GS's remaining pieces:
1. **Flat dispatch**: a global list of (tile, bucket) work items (prefix over tiles of ceil(keys / 64)) consumed by subgroups across
   the frame, so a short tile no longer idles 7 of 8 subgroups and a long one no longer tails. Per-pixel constants then come from
   global memory (or a per-subgroup stage) instead of the tile's workgroup memory.
2. **One fused scan**: PERF-GS composes (T, colour) as affine maps (a1, b1) o (a2, b2) = (a1 a2, b1 + a1 b2) in ONE Hillis-Steele
   pass of shuffles; v1.1 runs four separate subgroup scans (exclusive mul, exclusive add of a vec3, mul, add) per pixel-chunk.
Until both are in and the A/B shows a win, &tbwd stays opt-in and off.

## v2 tried, and the verdict (2026-11-29)

v2 = both pieces above: a flat dispatch (subgroups stride over every (tile, bucket) slot of the frame; a one-workgroup pass writes
bucket_base = the prefix of per-tile bucket counts, monotone and dense, and a slot finds its tile by binary search) and ONE fused
affine-map scan by subgroupShuffleUp instead of four subgroup scans. A first v2 searched floor(range.x / 64) + tile directly: empty
tiles keep ranges (0, 0), so that map is not monotone - TrainerGate FAIL at 37,465 ppm (the gate earned its keep). Fixed (v2b), PASS.
Timing, same protocol, one run at a time:

| Scene | default | v1 | v1.1 | v2b |
|---|---|---|---|---|
| TruckFull | 127.5-129.4 s | +3.7% | +2.3% | +7.7% |
| Counter | 213.0-213.4 s | +8.8% | +9.8% | +16.3% |

**Verdict: on WebGPU (Chrome / D3D12, RTX 4070, subgroup size 32) the transposed backward does not beat our subgroup backward.**
v2b is in history (86bb05f) and reverted; the code is v1.1, opt-in (&tbwd=1), off by default. Why it loses here, as far as measured:
the default backward already skips the subgroups a key does not touch (subgroupAny) and sums with hardware subgroupAdd - the barrier
per key is cheaper than PERF-GS's baseline (a per-pixel backward with atomics) was. The manual shuffle scan was slower than the four
built-in scans, and the flat dispatch's global reads + binary search cost more than the idle subgroups it saved. PERF-GS's speed comes
with native wave intrinsics and 64-bit atomics on Vulkan/D3D12 that WGSL does not expose. Not pursued further unless WebGPU gains
those, or a profile on another GPU (AMD, 64-lane) says otherwise.
