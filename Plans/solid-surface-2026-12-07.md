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

## 2026-12-08: scene captures, the "splinter" hair (hamamni-baths, Bones)

Judged at hamamni's seat views (turning around at photo 1's position), by eye first.

- `&splatstats=1` shape lines (f90fc40): hamamni 48-53% of visible splats are needles (largest / middle > 4), Kitchen360 32-36%.
- **Mip 3D filter** (`&mipfilter=0.2`, existing): seat views identical by eye, needles unchanged, Kitchen 31.61 (31.56). No help.
- **Needle regulariser** (`&anisoreg=W,R`, new, TrainerGate "needle regulariser": 15:1 -> 5.5 in 60 steps, off stays 15.0):
  needles 48% -> 0.1-0.5%; Kitchen held out 31.56 / 0.9275 at W=1 (default 31.56 / 0.9281), 31.40 at W=10. By eye the long
  crossing streaks go, **the hair texture at seat-1 / seat-2 stays** at both weights. Opt-in, not a default.
- **What paints the hair** (`&pick=` now logs each splat's screen aspect, 3D shape and the angles of its axes from the ray;
  5x5 grid at seat-1 and seat-2, default trainer): 34% of the blending weight is screen-thin (aspect > 4), and those are 3D
  needles (35% / 26%), not discs seen edge-on (0%). Every picked splat is in frame of only 1-5 of the 55 photos (median 3).
- **Photos per seat heading** ([Wander] pan lines): 0 deg 10, 45 deg **1**, 90 deg **2**, 135 deg **1**, 180 deg **0**, 225 deg **0**,
  270 deg 3, 315 deg 10. The hair is at the 1-2-photo headings, the black voids at the 0-1-photo ones; the 10-photo headings
  read as walls. **The hair is under-observed geometry, not a splat-shape defect**: with one or two views nothing fixes a
  splat's depth, and turning the needles round (the regulariser) leaves them at the wrong depths.

Next measured: a depth prior where the photos cannot fix depth - `&depthloss=1` (DAv3 depth, decays 100x by the end, parked
"neutral" in October on held-out photos that sit beside training photos) and constant (`&depthlossend=1`, new). Product side:
the per-heading photo count already exists - surfacing "nothing photographed this way" turns a void into capture guidance.

**Depth prior measured (12-08):** `&depthloss=1` (decay) and constant (`&depthlossend=1`) on hamamni: by eye the seat-1/2 hair
and the seat-3 void stay (constant: slightly fewer starburst streaks at seat-3); screen-thin weight 34/32% and 38/39% (default
40/28%). A monocular depth prior does not give 1-2-photo regions a surface either.

**Coverage, across scenes** (photos within 30 deg of each of 8 headings, turning around at the rig centre):

| scene | 0 | 45 | 90 | 135 | 180 | 225 | 270 | 315 | turning around, by eye |
|---|---|---|---|---|---|---|---|---|---|
| hamamni-baths (55) | 10 | 1 | 2 | 1 | 0 | 0 | 3 | 10 | walls at 0/315, hair at 45/90, black at 135-225 |
| Bathroom (33, TJ's) | 7 | 2 | 0 | 1 | 5 | 5 | 4 | 3 | voids / streaks where few look |
| Bigsur360Stills (87, 360) | 12 | 11 | 11 | 9 | 8 | 12 | 12 | 12 | coherent at every heading (soft, no hair, no voids) - **UNTRAINED (see correction)** |

(Kitchen360 is an inward orbit around a table, so its rig-centre headings are not comparable.)

**Conclusion:** at scene scale the defect TJ sees is set by how many photos look each way. Where 8+ photos look, the scene
reads; where 0-2 look, every trainer change tried (solid surface, two opacities, Mip filter, needle regulariser, depth prior
decaying or constant) leaves hair or voids. Scene-grade generation therefore needs all-round capture: a 360 capture gives it
in one sweep, a phone photo set only if the user turns around. Product: (1) the featured scene sample should be a 360 capture;
(2) after Generate, show the per-heading photo count ("nothing photographed this way") - it is already computed in Wander;
(3) trainer work belongs where coverage exists (Bigsur's softness), not in 1-photo headings.

**View support measured (12-08):** `&minviews=3` / `4` (existing; remove splats in frame of fewer than N photos) on hamamni: seat-2
and seat-3 turn mostly black (seat empty 17% -> 34% / 38%), seat-1's hair stays (its splats sit at the edge of 3+ frames), the
covered seat-7 is unchanged. Confirms the coverage reading; a black hole is not better than hair. Not a fix.

**CORRECTION (12-08, Bones):** the Bigsur360Stills images in the coverage table came from bones-up551p360, a project autotest with
`train=0`: the saved scene says "trained 0 iters" - the depth-fused START, never trained. So that row compares an untrained init with
trained hamamni and is not evidence for the coverage conclusion. It raises the opposite question too: if the untrained depth init is
coherent, training may be what breaks few-view regions (photometric fitting from 1-2 views pulls the init's geometry into splinters).
Measuring next: hamamni untrained (generate=0) at its seat views, and Bigsur360Stills trained 7K at its seat views.

**Measured after the correction (12-08):**
- hamamni at 1 iteration (the depth-fused start): seat-1/2/3 are mostly EMPTY (the init seeds only where two views' depths agree);
  seat-0/7 blurry walls. Training does not break a coherent start - it fills headings that had nothing with hair from 1-2 photos.
- **Bigsur360Stills trained 7K (default, all-round 360, 8-12 photos per heading), turning around at photo 1's seat: reads as a real
  place every way** - cliffs, cypress trees, surf, rocks, no hair (_shots/bones1207/bigsur_trained_seat_all.png). The coverage
  conclusion stands on a fair comparison. Its defect: black blotches along the far horizon over the sea (seat-3..6; seat empty 3.7%).
  Candidate: free space (default) carving past DAv3's finite depth for distant sea / sky. Next: `&freespace=0` A/B by eye.

**Bigsur360 horizon blotches (12-08):**
- `&freespace=0` (bF0): blotches GONE by eye (_shots/bones1207/bigsur_freespace_ab.png), seat empty 3.7% -> 0.0%, final loss/cycle
  0.043 -> 0.011 - with free space on the trainer cannot fit the horizon even in the TRAINING photos.
- Far cut `&freespacefar=K` (new, opt-in; TrainerGate "free space far cut": beyond every surface the gradient is unchanged, nearer
  than every surface it is 0): K=10 (cut at 9.15, rig radius 0.915) changed nothing (loss 0.048, seat empty 5.2%, blotches as
  default). **Hypothesis falsified**: the horizon's map depth is NOT beyond 10 x rig radius; the carve is not "far field past the
  cap". Not yet measured: the per-view DAv3 depth vs the rendered depth along the horizon (views may disagree there - free
  space keeps only what every view puts behind its own depth). Needs a depth-map dump at a training view facing seat-4.
- Product meaning now: "Floater cleanup" (free space) is a per-project setting; for this all-round outdoor capture Off is clearly
  better, for TJ's indoor scenes On was asked for (10-13). Measure on more 360 captures before changing any default.
- **Depth dump** (`&depthdump=12`, new; _shots/dataset/Bigsur360Stills__bones-bDD__depth-*.png): the horizon goes black in the
  TRAINING photos too (h180 35% / 16% of pixels, h090 7% / 4%). DAv3's scaled map is compressed: the sea horizon is the farthest band
  at ~3-5 units (rig radius 0.92), the overcast sky NEARER than the horizon. At 3-5 rig radii no placement of the horizon fits every
  360 view, free space forbids anything nearer, and the band empties. (Hence the far cut never triggered.)
- **`&freespaceagree=1`** (new; free space only where DepthFusionInit's agreement map corroborates the map, 15%; TrainerGate "free
  space agreement": all-ones map = uncut gradient, all-zeros = 0): Bigsur training holes 35 -> 14%, 16 -> 1.7%, h090 -> 0%; loss
  0.047 -> 0.023 (off 0.011); seat empty 3.7 -> 1.3%; by eye seat-6 clean, seat-3/4/5 blotches smaller but present (some wrong
  horizon depth is "corroborated" - neighbouring views compress it alike). hamamni: same as default by eye. Kitchen held out 31.68 /
  0.9282 (default 31.56 / 0.9281). Next: TJ's Bathroom (the floater case free space was made for) default vs agree; a tighter
  agreement tolerance on Bigsur.
