# Gaussian splat generation: what is new and what we can adopt (2026-11-28, Bones)

TJ asked for a fresh look: new repos with licence-friendly code, and the many recent posts about one photo becoming a full scene
in seconds. Licences below were read from each repo's LICENSE file and model card, not from blogs. Two blogs were wrong: one called
Lyra 2.0's weights Apache 2.0, but its model card says otherwise. Our rule: CODE we port must be MIT, Apache or BSD. A weights licence
does not bind the library, but it does bind what spawnscene.com can serve.

## One photo -> scene in seconds (the posts)

| Model | What it does | Code | Weights | Fit |
|---|---|---|---|---|
| Apple SHARP (ml-sharp) | One photo -> scene 3DGS in one forward pass, < 1 s on a GPU. Most of the "single photo in seconds" posts, and apps like SplatGen (on-device, 5-8 s on an M2 Pro), are this model | Apple's own permissive licence (use, modify, redistribute) | Apple ML Research Model Licence: "exclusively for Research Purposes", which "does not include any commercial exploitation, product development" | The closest match to the posts, but the weights cannot be served on spawnscene.com. TJ's call |
| TripoSplat (VAST, 2026) | One photo -> up to 262,144 Gaussians, exported as .ply / .splat. Object-centric (it removes the background with BiRefNet); its encoders are Flux2 VAE + DINOv3 ViT-H | MIT | MIT ("code and weight models are released under the MIT License") | Clean for OUR code and ITS weights; the DINOv3 and Flux2 VAE licences are not checked yet. Objects, not rooms |
| FlashWorld (2025-26) | One image -> 3DGS world, distilled from a video-diffusion prior. 4 s on an H100, 7 s on an A100 | Apache 2.0 | not stated | 51 GB VRAM by default (24 GB / 9 GB with offloading). Not a browser model today |
| Depth Anything 3 GS head | DA3 with an added head that predicts per-pixel Gaussians | Apache 2.0 | Only the GIANT and NESTED checkpoints have the head, and they are CC BY-NC 4.0. Base and Small (Apache) have none | Non-commercial weights |
| NVIDIA Lyra 2.0 | One image -> camera-controlled walkthrough video (Wan2.1-14B) -> 3DGS | Apache 2.0 | NVIDIA internal R&D: "You may not use the Model ... in a production environment" | No |
| Tencent HY-World 2.0 | Panorama -> trajectory -> stereo expansion -> WorldMirror 2.0 + 3DGS training | Tencent community licence | same; excludes the EU, UK and South Korea; separate licence over 1M monthly active users | No (territory) |
| InfiniSplat v1-v3 (ZJU) | v1: one image (+ optional LiDAR) -> 3DGS; v3 (SplatAnything): any views, multi-camera rigs, 360 panoramas | "Project Registration License" (free after registering) | same | Not MIT/Apache, so we can't port its code. v3's 360 support is worth watching |
| Niantic CompleteSplat | One image -> complete scene, including the hidden parts (latent diffusion) | no code linked | - | Paper only |

**Conclusion for one photo:** no license-clean model makes a full SCENE from one photo yet. The fast one (SHARP) is research-only.
What we ship (DAv3 depth -> splats, OcclusionFill, optional MI-GAN inpainting) stays the clean path. Two candidates:
TripoSplat for single OBJECTS (MIT weights, but its two encoders' licences need checking first), and SHARP if TJ decides the
research licence is acceptable for a demo (I would not serve it from spawnscene.com).

## Many photos -> splats in one pass (instead of SfM + training)

| Model | What | Code | Weights |
|---|---|---|---|
| AnySplat (SIGGRAPH Asia 2025) | Unposed images -> Gaussians + every camera's intrinsics and extrinsics, one forward pass; 1B parameters (VGGT-style transformer + Gaussian / depth / pose heads, voxelised) | MIT | MIT |

This is the only feed-forward multi-view model I found with MIT code and MIT weights. It could give a preview within seconds of picking
photos, before SfM and training finish, and the poses could seed SfM. It needs an ONNX export and ML support for its ops (an ML
task, like the other ports). Its input is 448x448, so it gives a preview, not the final scene.

**Not splats, but relevant (TJ's link, 2026-11-29): Test-time Baking (TTB, NVIDIA + NYCU, NeurIPS 2026 spotlight, arXiv 2611.17331,
github.com/NVlabs/DVSM).** 16-64 posed photos -> novel views rendered by a network, with no 3D model. A view-synthesis transformer
(DVSM) normally attends over every input photo's tokens for every frame; TTB fits a small per-layer MLP at test time (5-65 s) to reproduce
that cross-view attention, so rendering no longer depends on the photo count (23 fps at 960p on an A100). DL3DV 64 views: 31.3 dB vs 3DGS
26.4 (> 600 s). Code: "NVIDIA License", "only may be used ... non-commercially" ("research or evaluation purposes only"); weights'
licence not stated; needs gated DINOv3 + the Pi3 pose estimator. **Not adoptable** (licence), and not our product shape: every frame
comes from a large network, where splats render at 60+ fps in any WebGPU browser and VR and export to other tools. The takeaway is the
trend: feed-forward view synthesis now beats per-scene 3DGS at 64 views, which supports the AnySplat path (MIT, real splats) as a
seconds-fast start that our training then refines.

## Person masks (for the 360 operator and passers-by; 2026-11-29)

The trainer can ignore masked pixels (&pixelmask=1, 2815f6c). For the mask itself, Tuvok (ML): no ML change needed - BackgroundRemovalPipeline
runs any U2-Net / IS-Net-family ONNX; run it on the perspective views, not the equirect (the nadir, where the operator is, is the most
distorted). Candidates and their terms (read at source):

| Model | Code | Weights / data | Fit |
|---|---|---|---|
| RMBG 1.4 (ML's current pipeline) | - | non-commercial | No |
| U2-Net human seg (Tuvok's pick: person-specific, varied poses) | Apache 2.0 | NO licence stated by the author; trained on the Supervisely Person Dataset, "made freely available ... for non-commercial purposes"; silent on trained models. The HF mirror's Apache 2.0 is the uploader's own claim | TJ's call |
| MediaPipe Selfie | Apache 2.0 | Apache 2.0 | Clean, but trained on near, front-facing selfies: expected to fail looking down onto a head |
| BiRefNet | MIT | reported MIT | Salient objects, not people: masks whatever stands out |

**Clean option found: SAM 2 / 2.1 (Meta).** README: the model checkpoints are "licensed under Apache 2.0" (the HF card agrees:
"License: apache-2.0"); tiny 38.9M parameters, small 46M. It is PROMPTABLE: one point at the down view's centre (straight below the
camera, where the operator stands) segments whatever is there from any angle, no person-specific training needed, and its video memory
can carry the mask from frame to frame. Not clean: torchvision DeepLabV3 (code BSD-3, weights' terms not stated), EfficientSAM (weights'
terms not stated). So the plan no longer needs a licence call: SAM 2 tiny via ML (an ONNX export or a native port - Tuvok's estimate
pending), prompted at the nadir of each 360 frame, its mask drawn into the views' alpha (&pixelmask). Still needed: 360 footage with an
operator to test on. Tuvok (ML, 11-29): ML runs no SAM today; SAM 2.1 hiera-tiny's transformers.js-style ONNX
pair (image encoder once a frame + prompt encoder / mask decoder per point) through ML's InferenceSession is ~1-2 days if op coverage
holds, plus a parity test against onnxruntime; a native port ~3-5 days only if ONNX is slow; video memory is a later, larger step. He
starts on footage + TJ's go. **12-01: go given** (TJ: no 360 footage of his own, "the internet does"). Test footage found and CC0:
Wikimedia Commons "Moscow metro train Sokolniki interior shot on spherical camera 2023-03" by Svetlov Artem (3840x1920, 30 s, handheld;
the operator - grey knit hat, phone - fills much of the lower half below the camera in every frame; the camera moves along the car).
Dataset Moscow360Metro (mounted from _data360/commons). First run: the unmasked baseline (what the operator does to the scene).

## Training: faster and leaner (adoptable now)

| Trainer | Licence | Reported (Mip-NeRF 360, RTX 4090) | What is new to us |
|---|---|---|---|
| FastGS (CVPR 2026 Highlight) | MIT (also asks to respect the 3DGS / Taming / Speedy-Splat licences) | 1.93 min, 27.56 dB, 0.40M splats (3DGS: 20.9 min, 27.53 dB, 2.63M) | Multi-view consistent densify + prune: a splat is split only if, across K=10 sampled views, many high-error pixels fall inside its footprint; it is pruned on the same count weighted by each view's loss |
| PERF-GS (Electronic Arts, Nov 2026) | BSD-3-Clause | 3,000 steps: 27.40 dB in 15.9 s; Quality 27.90 dB in 22.7 s (its own protocol) | No CUDA: Slang on Vulkan / D3D12, the closest architecture to ours. Morton reorder + 128-splat cluster culling, backward checkpointed every 32 splats, wave-level gradient sums, BF16 Adam moments with stochastic rounding, structure-tensor anisotropic splits (SAD-GS), stereo seeding of up to 256K splats in thin regions, vignetting fit, 25% pixel sampling preset |
| Faster-GS (CVPR 2026) | Apache 2.0 | "up to 5x faster" (paper tables not readable) | Mip-Splatting anti-aliasing, Gaussian truncation, PPISP photometric model, backward fused with the optimiser; the rest (random background, AbsGS, revised opacity, carving, MCMC) we already have |
| ShorterSplatting (CVPR 2026) | NON-COMMERCIAL code | 99.6 s vs 3DGS 919.5 s, -0.27 dB | Ideas from the paper only (we don't read the code): scale reset x0.2 every 20 epochs + per-pixel blend-weight entropy loss, so each pixel's Gaussian list stays short |

We already have several of these: AbsGS densify, revised opacity, random background, tight tile footprints (FastGS's "compact box"),
subgroup backward, the floater census. The census already counts, per splat, what lies in front of each photo, so FastGS's per-splat
high-error-pixel count over K views is a small extension of code we have.

## FastGS's gate in our trainer: first A/B (2026-11-28)

`&mvdensify=10` (opt-in; SplatTrainerGpu.ErrorCount.cs, implemented from the paper). TrainerGate: the count matches the CPU tile model
exactly (14,346 = 14,346), and the densify gate is exact; mutation red check FAILS as it should. 7K parity protocol (tw flags: COLMAP poses,
geometry on, own size, llffhold=8), one run at a time:

| Scene | splats | training | held out PSNR / SSIM |
|---|---|---|---|
| TruckFull defaults | 925,359 | 133.6 s | 24.833 / 0.8797 |
| TruckFull &mvdensify=10 | 614,937 (-34%) | 127.8 s | 24.738 / 0.8750 |
| Bicycle defaults | 2,957,893 | 247.2 s | 24.896 / 0.7538 |
| Bicycle &mvdensify=10 | 1,919,138 (-35%) | 204.8 s | 24.727 / 0.7338 |

As FastGS specifies it, the gate takes a third of the splats out and costs 0.10-0.17 dB (Bicycle SSIM -0.020). FastGS gates a much looser
base bar (3DGS's 2e-4, growth every 500 iterations); ours is AbsGS at 6e-4 every 100, already selective, so the gate removes growth the
scene needs. Next: the gate with a looser bar (so the gate, not the bar, chooses), and a lower count bar.

**Variants (21:45, same protocol):**

| Scene | arm | splats | training | held out PSNR / SSIM |
|---|---|---|---|---|
| TruckFull | defaults | 925,359 | 133.6 s | 24.833 / 0.8797 |
| TruckFull | gate + bar 4e-4 | 840,842 (-9%) | 141.0 s | 24.846 / 0.8803 |
| TruckFull | gate, count avg > 2 | 735,016 (-21%) | 127.2 s | 24.762 / 0.8769 |
| Bicycle | defaults | 2,957,893 | 247.2 s | 24.896 / 0.7538 |
| Bicycle | gate + bar 4e-4 | 2,717,398 (-8%) | 255.0 s | 24.934 / 0.7517 |
| Bicycle | gate, count avg > 2 | 2,279,519 (-23%) | 216.2 s | 24.818 / 0.7445 |

**Verdict: FastGS's gate does not carry a win onto our pipeline.** Every setting trades splats for quality along the same line: the
FastGS setting -34% splats for -0.10/-0.17 dB, count > 2 -22% for -0.07/-0.08, and the looser bar gets back to the defaults' quality
(+0.01/+0.04 dB, SSIM +0.001/-0.002) with only 8-9% fewer splats and 3-6% MORE training time. FastGS's big gain was against vanilla 3DGS;
AbsGS at 6e-4 with tight tiles and the carve already removes most of what the gate removes. It stays opt-in (&mvdensify=K) for capped
budgets (VR, the browser's splat cap), where fewer splats at a small cost is the right trade; no default change.

## What I am doing next

1. ~~FastGS's multi-view densify~~ done (above): opt-in, no default change.
2. **PERF-GS's per-step costs** (BSD-3), in order of expected win for us: checkpointed backward, cluster culling, BF16 moments.
   Each is A/B'd separately (exact or within noise, TrainerGate PASS).
3. **AnySplat as a fast preview**: Tuvok (ML, 11-28): feasible. ML already runs DA3's VGGT-style any-view transformer bit-exact,
   so only the Gaussian/pose heads and the voxelisation (a native ML kernel, since its scatter ops won't export cleanly) are new.
   Estimate 2-4 days to parity plus an API returning Gaussians + per-view K/RT on the device. Weights ~2 GB fp16, loaded through OPFS.
   On his list after the GEMM speed work; no SpawnScene work until it runs.

Sources: github.com/apple-aiml-research/ml-sharp (LICENSE, LICENSE_MODEL), huggingface.co/apple/Sharp, github.com/VAST-AI-Research/TripoSplat,
github.com/imlixinyang/FlashWorld, github.com/ByteDance-Seed/Depth-Anything-3 (README model zoo), github.com/nv-tlabs/lyra +
huggingface.co/nvidia/Lyra-2.0, github.com/Tencent-Hunyuan/HY-World-2.0 (License.txt), github.com/zju3dv/InfiniSplat,
nianticspatial.github.io/completesplat, github.com/Sage-PhysicalAI/AnySplat + huggingface.co/lhjiang/anysplat, github.com/fastgs/FastGS +
arXiv 2511.04283, github.com/electronicarts/perf-gs, github.com/nerficg-project/faster-gaussian-splatting + arXiv 2602.09999,
arXiv 2603.09277 (ShorterSplatting).
