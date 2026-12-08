# Ground-truth benchmark (Hypersim) - 2026-12-08, Bones

TJ: "generating datasets using a graphics engine so that we can have full control ... know exactly what is really in the source
environment". Hypersim (Apple, CC BY-SA 3.0): 461 photoreal indoor scenes with exact cameras and per-pixel depth.

- tools/hypersim_to_dataset.py: exact poses (meters), one tone-map exposure per scene, planar true depth (float16), points from the
  true depth, NYU40 window / mirror pixels = no truth (the depth stops at the glass). Self-check: a neighbour frame's depth must
  reproject onto its own (0.05-0.06% median on all three scenes).
- Datasets: HypersimLivingKitchen (ai_050_005, 698 frames / 7 paths), HypersimLivingKitchen3 (every 3rd: 236), HypersimLibrary
  (ai_016_009, 598 / 6), HypersimLivingRoom (ai_029_005, 300 / 3). Data on F:/data/hypersim_ss[3] (see _CLEANUP-bones.md).
- Studio.GroundTruth: at every held-out view (&holdname=cam_03_ = a whole camera path away from the training photos) the render's
  depth and transmittance vs the truth: within 10%, in front (floaters), behind, holes, see-through. Our-SfM scenes are scaled to
  meters by the pose-vs-GT similarity (the dataset path runs our SfM by default).

**Found on the first run:** 698 views -> DXGI_ERROR_DEVICE_HUNG right after "[BA] relative poses: 12810 of 12941 verified pairs"
(chunked poses for all 698 views succeeded first). A dispatch past the Windows TDR at ~700-photo scale, before training - a user
importing that many photos would hit it. Not yet bisected (next BA stage after relative poses).

**First ground-truth numbers (hy3D: HypersimLivingKitchen3, default trainer, 7K, our SfM, held out = whole cam_03 path):**
- Held-out PSNR 23.47 / SSIM 0.811. Scene cameras vs poses.par: scale 6.0996 (= the BA-stage scale), 0.21% of spread, 0.06 deg.
- [GT] HELD OUT 31 views: depth within 10% **35.2%**, in front 0.4%, **behind 64.3%**, holes 0%, see-through 1.6%; rendered / true
  depth p10 1.009, **p50 1.201**, p90 2.332.
- [GT] SUPERVISED (every 10th, views the trainer fitted) 19 views: within 10% **26.2%**, behind **73.5%**; ratio p50 **1.352**, p90 2.625.
- Not a scorer bug (the scale is measured twice and agrees; the converter's far-pair test peaks at x1.00; p10 ~ 1.0 = the nearest
  pixels are ON the truth). The photos are matched but a long tail of each pixel's weight sits BEHIND the real surface, even on
  supervised views: walls are not solid surfaces - the measurable form of TJ's "not even walls look like walls". Likely asymmetric
  because free space (default) removes opacity only IN FRONT of 0.85 x the DAv3 depth; textureless walls leave depth free behind.
  hy3F0 (free space off) tests that. Readout note: (1 - T) / sum(T a / z) is the weight's harmonic mean - biased NEAR - so the
  real spread behind is at least this large.
