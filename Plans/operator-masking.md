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
3. **Prompts from "fixed to the camera"** (no guessing, no class labels): across a clip, the operator and the mount stay in the same
   PANORAMA pixels while the scene moves. A per-pixel temporal variance of the equirect frames (GPU, over the frames the import already
   decodes) is low there and high everywhere else (except featureless surfaces, which the lower hemisphere and the size of the region
   disambiguate). The low-variance region's points in the lower hemisphere, projected into each Ring10 view (down + the 8 ring views; never
   the up view), are SAM's include points; a few high-variance points are exclude points.
4. **Mask storage: SAM's own 256x256 low-res output, per view, as u8 probabilities on the GPU** (64 KB a view; 15.7 MB for 240 views).
   The masked unpack samples it bilinearly at each pixel and multiplies the weight by (1 - p). Works for resident AND streamed target
   stacks (the mask is not in the stack's alpha, which a streamed upload would overwrite) and needs no mask files (360 views are JPEGs,
   which have no alpha).

## Order

1. A/B with training (queued; the first two Moscow runs passed 0 iterations): no mask vs `&nadirmask=60`, Wander + supervised scores.
2. With 5.8.54: SAM on a few Moscow frames with hand-picked points, to check the masks themselves (view them).
3. The variance prompt + SAM + the low-res mask store in the unpack; TrainerGate case (mask sampled = host oracle; red check).
4. A/B: none / cap / cap + SAM; then on Bigsur360Stills (no operator: the mask must change nothing there).
