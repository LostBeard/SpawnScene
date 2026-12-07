# Solid surfaces: what was measured on 2026-12-07 (Bones)

TJ, live site, pine cone sample, all defaults: the cone looked semi-transparent and the room "a splatter painting with
floaties ALL OVER THE PLACE. Not even walls look like walls" - the third time (09-24, 10-13) that what he saw passed every
quality number we had.

## The measure (a16affe, c44f0cf)

`[Thickness]` lines: per pixel, the depth where the ray is 10% covered (d10) and 90% covered (d90), (d90 - d10) / d50 binned.
Solid = under 5%, thick = 10% or more or see-through. Logged for the training photos, the held-out photos, every Wander view,
and the totals `WANDER outside` (every view but close-N / pan-N, which sit INSIDE an orbited object) and `WANDER seat`
(turning around at photo 1's position - what a user does first). TrainerGate "surface thickness".

| Scene (Standard 7K) | solid / thick at the training photos | outside views |
|---|---|---|
| pine cone sample, default | 29% / 51% | 28% / 53% (seat 21% / 61%) |
| pine cone, free space off | 14% / 73% | 16% / 72% |
| Kitchen360, default | 58% / 20% | 50% / 31% |
| Bicycle360, default | 24% / 53% (foliage is legitimately thick) | 22% / 62% |
| Bathroom, default | 36% / 25% | 25% / 43% |

Repeatable to about one point between runs. **Blind spot:** it cannot tell a solid wall from a solid smear (below) - never report
it without the images.

## The solid-surface term and its variants (all opt-in, all gated)

`&solid=X` (8ef8cf6): T left after (1 + 0.15) x the photo's DAv3 depth is loss; the true gradient -lambda T_s / (1 - alpha) for
every splat nearer. Variants: `&solidend` decay (ba80bfa), `&soliddetail` photo-detail gate (db3bd64), `&solidedge` depth-edge
guard (334f7d0), `&solidagree` multi-view agreement maps (9dbb0f8) with `&solidagreetol` (2841d32, default 15%).

| weight 0.3 + | pine cone outside solid | Kitchen held out | Bicycle held out |
|---|---|---|---|
| (default, no term) | 28% | 31.54 | 24.74 |
| nothing | 46% | 29.71 | 23.85 |
| weight 0.1 instead | 42% | 31.08 | - |
| decay to 0.003 | 38% | 30.80 | 24.62 |
| detail gate 0.02-0.05 | 44% | 29.81 | 24.56 |
| depth-edge guard 3 px x1.3 | 45% | 29.82 | 23.94 |
| agreement 3% | 32% | 31.43 | 24.71 |
| agreement 15% | 38% | 30.82 | 24.59 |

Bathroom (TJ's own) at plain 0.3: held out 19.25 -> 19.62, visibly cleaner. Kitchen error maps (&dumpheld, the scorer's own
targets): the loss sits at a bright window behind a metal rack and between chair slats; the crops show the window/wall geometry
MOVED - single-view DAv3 maps disagree across views there, and the term CREATES opacity at each view's own depth. Free space never
had this problem: it only removes.

**By eye (_shots/bones1207/tj_solid_review.png):** plain 0.3 turns the out-of-focus chairs near the seat into opaque brown smears -
arguably worse than the default's faint fog, although thickness reads it as "more solid". Agreement 15% looks close to default.
No variant is a visible win. Defaults unchanged.

Also falsified offline: a focus gate (max |Laplacian| in 15x15) - the Kitchen window region is as out of focus as the pine cone's
room (70% vs 23-44% of the top third under 0.05).

## Next candidate (not started; waiting on TJ)

StableGS (arXiv 2503.18458, paper only, no official code): a second opacity per splat. Geometric opacity sigma (alpha x Gaussian)
carries the depth losses and renders an auxiliary image with its own L1; the viewer renders sigma' = alpha' x sigma. A wrong depth
prior can then only change the geometric path, never what is seen. Needs: a per-splat alpha' buffer + Adam state carried through
densify, a second forward/backward per step (the paper lists the extra raster as its cost), lambda_s / lambda_geo unpublished.
Here the depth term would be free space + solid surface on the geometric path. Open question to measure first: does the appearance
path keep the fog (alpha' falls where the photos want transparency)?

## Thumbnails disappearing during Generate (TJ 12-07)

Not reproduced: the harness run kept every thumbnail through all 31 joint depth passes (screenshots _shots/bones1207/gen-joint*.png).
"Box drawn, no picture" is what a tile with no TextureView draws (UIImage placeholder). Asked TJ for window size / scrolling.
