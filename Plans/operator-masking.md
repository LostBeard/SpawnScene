# Operator masking for 360 captures (Bones, 2026-12-01)

Goal: whatever rides with a 360 camera (the operator holding it, the stick or mount, a tripod) must not supervise the splats. Today it
trains into the scene as a ghost that follows the capture path (Moscow360Metro baseline: the operator's head smeared through the car in
Wander pan-6).

## What the footage shows (Moscow360Metro, CC0; one frame cut into Ring10 views)

- **Straight down is the camera's own mount**, not the operator: a dark stitched blob in the centre of the down view.
- **The operator sits BESIDE the nadir**: hat, shoulders and phone fill one side of the down view (toward headings 0-45 deg in that frame)
  and show at the bottom of h000 / h045. His head moves: in some frames it reaches ~8 deg below the horizon.
- So a single SAM point at the down view's centre would segment the mount, and a geometric cap large enough to remove his head would also
  remove most of the floor.

## Pieces

1. **Nadir cap, `&nadirmask=D` - DONE (25cef13).** Pixels within D deg of the panorama's straight-down direction get loss weight 0,
   computed in the masked unpack shader from each view's pano_from_pixel; it multiplies the alpha weight. ~25 deg covers the mount.
   NadirMaskTests + TrainerGate "nadir mask".
2. **SAM 2.1 hiera-tiny (SpawnDev.ILGPU.ML 5.8.54, Tuvok)** - `Sam2Segmenter.EncodeAsync(rgba, w, h)` once per view (~118 ms on the
   4070, WebGPU), `PredictAsync(embedding, points, probabilities, box, lowResLogits)` per prompt (32-80 ms). Exact parity with onnxruntime.
3. **Prompts: D-FINE person boxes -> SAM box prompts** ("Grounded SAM"). ML already has `DetrDetectionPipeline` (D-FINE / RT-DETR,
   Apache-2.0; Riker's AssistZ person detector since 2026-11-06). Checked offline on one Moscow frame cut into Ring10 views (D-FINE-S,
   `onnx-community/dfine_s_coco-ONNX`, upstream `ustc-community/dfine-small-coco` Apache-2.0; onnxruntime CPU, the pipeline's
   preprocessing): the DOWN view finds the operator seen from above at 0.80 with a tight box; h000 / h045 find his partial hat at
   0.36 / 0.33; no false boxes in the other 6 views (a passer-by on the platform through a window is not flagged - correct, he is scene).
   So: detect at bar 0.3 in the down view + the 8 ring views (never the up view), one SAM box prompt per box, and the mount is left to
   the nadir cap (its blob sits outside the person box). Passers-by inside the scene are masked the same way - also right for splats.
   - REJECTED: prompts from per-pixel temporal variance ("what stays fixed to the camera"). On Moscow the operator's body is low-variance,
     but so are the plain ceiling, walls and floor (the camera barely translates), and his knit hat is HIGH variance (24 frames,
     tools-free check 2026-12-01). The median frame keeps him perfectly, but it does not say where he is.
4. **Mask storage: SAM's own 256x256 low-res output, per view, as u8 probabilities on the GPU** (64 KB a view; 15.7 MB for 240 views).
   The masked unpack samples it bilinearly at each pixel and multiplies the weight by (1 - p). Works for resident AND streamed target
   stacks (the mask is not in the stack's alpha, which a streamed upload would overwrite) and needs no mask files (360 views are JPEGs,
   which have no alpha).

## Result 2026-12-01 (Moscow360Metro, 24 frames x Ring10 = 240 views, trained 3000; e97c621)

Supervised PSNR / SSIM is against the FULL photos (operator included), so a masked arm can only lose where it ignored pixels; the up
views are the control (nothing masked there). Judge the Wander views.

| arm | all | down | ring | up | Wander |
|---|---|---|---|---|---|
| no mask | 26.14 / 0.908 | 26.27 | 26.04 | 26.79 | the operator trains in as a dark smear (pan-6, pan-5) |
| `&nadirmask=60` | 21.05 / 0.840 | 12.48 | 21.41 | 26.78 | ghost gone; the floor under the rig is unsupervised and fills with purple/blue junk |
| `&personmask=1&nadirmask=25` | 25.16 / 0.900 | 18.23 | 25.82 | 26.85 | ghost gone AND the floor kept; a few small bluish bits low in pan-6 |

PersonMask cost: 27.6 s to load D-FINE-S + SAM 2.1 tiny, 25.0 s for 216 views (97 masked, 133 people; box IoU 0.83-0.99).

**Bigsur360Stills (no person anywhere), 2026-12-01:** 9 of 108 views masked, 15 boxes, ALL false - sea rocks / foam at
scores up to 0.72, boxes 0.07-1.5% of a view (masks 0.0-0.9%). The operator's boxes are 8-30%, so PersonBoxFilter (dde81ac) skips boxes
under 3% of a view (`&personminarea`). A distant passer-by is no longer masked; the operator, in every frame, is the target.

**Bigsur360Stills rerun WITH the filter (21:54, publish43):** 0 of 108 views masked; the 15 false boxes all skipped (5.9 s + 26.9 s
model load). Person masks: right on both captures so far (Moscow: operator removed; Bigsur: nothing touched).

**NEXT (2026-12-02):**
1. Bigsur360Stills trained (e.g. 3000) with vs without `&nadirmask=25` (+ `&personmask=1` in both): does the 25-deg cap cost real
   scenery (the ground under the camera)? Judge Wander + the ring / down views.
2. If the cap is neutral there: make `&personmask=1&nadirmask=25` the DEFAULT for 360 imports only (views with RigViewFromPano;
   ordinary photos untouched), `&personmask=0` / `&nadirmask=0` to opt out. Cost: ~200 MB of models once (OPFS cached), ~30 s load
   + ~0.1-0.25 s a view. Then an upgrade-check pass + deploy + live drive.

## Order

1. A/B with training (queued; the first two Moscow runs passed 0 iterations): no mask vs `&nadirmask=60`, Wander + supervised scores.
2. With 5.8.54: SAM on a few Moscow frames with hand-picked points, to check the masks themselves (view them).
3. D-FINE boxes + SAM + the low-res mask store in the unpack; TrainerGate case (mask sampled = host oracle; red check).
4. A/B: none / cap / cap + SAM; then on Bigsur360Stills (no operator: the mask must change nothing there).
