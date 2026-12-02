# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Run

```bash
cd SpawnScene
dotnet run
# Opens at https://localhost:5001
```

**Publish (release):**
```bash
dotnet publish ./SpawnScene/ --nologo -c:Release --output publish
```

**Tests:** `dotnet test SpawnScene.Tests -c Release` (NUnit; links app sources, CPU). The full run crashes the test host
around KorniaRacoLightGlueParityTests (2026-10-08; cause not pinned - cumulative, every test passes in two runs: `--filter
"FullyQualifiedName!~KorniaRacoLightGlueParity"` (542/542 in 33 min on 2026-11-28), then `"FullyQualifiedName~KorniaRacoLightGlueParity"`
7/7 in 7 min; `_runs/bones-cpu-suite.cmd` runs both). `autotest=kornia-parity` is the same parity check on WebGPU (copy
`_scratch/lg/ref/images_2x3x416x640.f32` and `_scratch/kornia/ref/k1024_*` into the publish's `wwwroot/test/kornia/`). After a package
upgrade also run a MULTI-photo sample (`autotest=samples&name=hamamni-baths&generate=1500`: 57/59 placed on ML 5.3.4, 55/59 on
5.8.38-5.8.40 - a different SfM trajectory from correctly rounded WebGPU math, pinecone unchanged at 87/95) and read `[Import] Error` / `not placed:`,
not just DONE. A feature matcher FAULT fails Generate (FeatureMatchingException); the SfM fallbacks must let it through. GPU checks run in the browser through
`tools/_cdp_*.js` against a served publish: `_cdp_trainer_gate.js` (trainer shaders vs CPU oracles), `_cdp_dataset.js`
(datasets, `AUTOTEST=project` for the user path, `AUTOTEST=textlab` for text rendering), `_cdp_page.js` (screenshot any
page; from Git Bash pass `MSYS_NO_PATHCONV=1`). Score captured views with `tools/score_views.py`.

**Other tools' scenes:** "Open scene file" and `?import=<url>` also take a 3DGS `.ply` (GaussianPly + GaussianPlyImport),
PlayCanvas's compressed `.ply` (SuperSplat's export; GaussianPly.ParseCompressed) and `.sog` (zip of WebP textures; SogMeta,
SogImport - WebP decoded by the browser into a WebGPU texture, never a 2D canvas, which premultiplies), Niantic's `.spz` v2/v3 (SpzImport) and
antimatter15's `.splat` (SplatFileImport), converted on the GPU into a new project. All are turned y-up by default (3DGS
PLYs are in their SfM frame, y down, and the other formats in circulation carry the same frame - Spark's examples turn
SPZ too); `&sceneup=keep` leaves them. Imports seat on the scene's dense core (20-80% box). Tests: GaussianPlyImportTests,
CompressedPlyImportTests (vs a port of PlayCanvas's decoder), SpzImportTests (Niantic's packing ported),
SplatFileImportTests, SogImportTests (vs a port of PlayCanvas's SOG iterator); the y-up turn is checked against SH physics. Verified 2026-10-08 on Inria's Train (7K PLY),
antimatter15's train.splat, Spark's butterfly/penguin .spz, PlayCanvas's biker/guitar compressed PLY and skull.sog (v2, SH 3; also unbundled: `?import=.../meta.json` fetches the textures beside it, pixel-identical). SPZ v4 (zstd
streams; Chrome's DecompressionStream has no zstd) is read since 2026-10-11: SpzImport.DecodeV4 decompresses the streams
with ZstdSharp.Port (MIT, pure C#) into the v3 stream the GPU converter already reads; v4 is stored y-UP (RUB), so it is
NOT given the y-up turn (PlayCanvas's biker.spz matches its compressed PLY); another declared frame is refused. A kernel
with no SH bands must bind three DISTINCT stand-in buffers (WebGPU refuses aliased read_write bindings; CPU tests cannot
see it). `_cdp_page.js` takes `PAGE_LOG=<regex>` to print the app's own console lines.

**Viewer VRAM (DEFAULT since 2026-10-12; `&shq8=0` / `&rowq=0` opt out): 8-bit SH (`&shq8`, 2026-10-11):** GpuGaussianRenderer.ShCompact keeps SH bands as 8-bit codes with a per-band step (GpuGaussianRenderer.ShCompact.cs; SphericalHarmonics.WgslPartAccessQ8): 180 -> 45 B a splat, Train 7K -95 MiB, render 60.1 dB vs f32 (max 1/255). f32 readers (ShRestBuffers, CopyShPartToIlgpu, readbacks, LOD) expand first and the next draw compacts; the step keeps the round trip bit-exact (`&shq8cycles=N` checks it). `&shq8sim=1` = the rounding simulated on f32. Research/viewer-memory-2026-10-11.md The draw vertex is 36 B since 2026-10-11 (SplatFormat.PackedBytes: scale f16, quaternion SNORM16 - f16 quaternions tilt needles, 9943cce): ~60 dB vs the 48-B f32 vertex on Train and on Brush Truck's needles, also zoomed. `&rowq` keeps the source rows compact too (36 B, GpuGaussianRenderer.RowCompact.cs): render identical; `PackedSplatBuffer` expands and pins f32 for the scene, brief reads use `BorrowRowsF32`; uploads hold compaction off (a mid-upload compaction once dropped a trainer's grown rows).

**Samples:** `wwwroot/samples/catalog.json` (SampleCatalog) - openly licensed Commons sets and photos in the
LostBeard/spawnscene-samples HF dataset, fetched through the hub's `/src` proxy (never huggingface.co directly).
`autotest=samples&name=<folder>` loads one into a project. Tools: commons_fetch.py, package_sample.py,
make_sample_catalog.py. Research/demo-samples-2026-10-07.md.

## Project Overview

SpawnScene is a fully client-side Blazor WebAssembly Gaussian Splatting application. It generates 3D scenes from a single photo using monocular depth estimation (DepthAnything V2), with the entire pipeline running on the GPU via WebGPU and SpawnDev.ILGPU. No server backend.

**Stack (2026-11-28):** .NET 10 / C# 13 (SDK 10 pinned by global.json), Blazor WASM (AOT by default, IL kept), SpawnDev.SpawnJS.Blazor 3.x (browser
interop), SpawnDev.ILGPU 5.4.x (WebGPU compute), SpawnDev.ILGPU.ML 5.8.x (GPU inference: Depth Anything V3, RaCo-ALIKED +
LightGlue+ learned matching), SpawnDev.GameUI (the WebGPU UI), native WebGPU (WGSL training and rendering shaders). Exact
versions: SpawnScene/SpawnScene.csproj. Multi-photo scenes: learned matching -> GPU SfM (five-point, rotation averaging,
GPU bundle adjustment) -> Gaussian splat training against the photos; one photo: monocular depth -> splats.

**Browser requirement:** WebGPU-capable (Chrome 113+, Edge 113+, Safari 18+). No fallbacks exist.

## GPU-First Pipeline Rule

**This is the most important architectural constraint.** Data must never leave the GPU unless unavoidable. Before any CPU readback, ask: can an ILGPU kernel or WebGPU shader do this instead?

Acceptable CPU transfers (must have `// CPU transfer: <reason>` comment):
- File I/O (images, PLY, SPLAT)
- Scalar metadata only (e.g. 2 floats min/max for UI)

Anti-patterns to avoid:
- `await outputTensor.GetDataAsync<Float32Array>()` — copies GPU→CPU; use `ExternalWebGPUMemoryBuffer` instead
- CPU packing loops + upload — use ILGPU kernel instead
- CPU colorization → ImageData — use ILGPU kernel + `WebGPUCanvasRenderer.PresentAsync()`
- Backend selection/fallback logic — WebGPU is always available, cast directly to `WebGPUAccelerator`
- `DepthResult` must hold only GPU-resident `MemoryBuffer1D<float>`, never `float[]` arrays

## Architecture

### Render Modes (`SplatRenderMode`)

The renderer supports two modes, switchable via `GpuGaussianRenderer.RenderMode`:

- **Sorted** (default since 2026-10-07) - sorted alpha blending (cull, radix sort, pack, render), at full resolution
  (`AdaptiveResMode.ForceFull`). The defaults live in the renderer so no path can forget them: the Generate button used to
  leave a fresh scene in Stochastic, and TJ saw floaters there that a reopen (sorted) did not show.
- **Stochastic** - sort-free stochastic rasterization with temporal accumulation, a Settings choice. 1-2 samples a pixel
  and a 0.15 alpha floor while moving: faint splats become visible floaters.

### GPU Pipeline (data flow)

```
Photo (CPU read, unavoidable)
  → Upload RGBA once → GPU
  → ILGPU PreprocessKernel (RGBA → NCHW 518x518)
  → ONNX WebGPU inference (DistillAnyDepth Small, default)
  → ILGPU ResizeKernel (518x518 → original res)
  → ILGPU MinMaxReduce (2 floats → CPU, UI metadata only)
  → ILGPU UnprojectAndPackKernel (depth + RGBA → 10 floats/splat)
  → ILGPU IdentityFill + WebGPU pack compute (one-time at upload)
  → Per frame (stochastic mode):
      → WebGPU stochastic splat render (billboard quads + stochastic discard + depth test)
      → WebGPU accumulation blend (temporal EMA into persistent texture)
      → WebGPU CAS display (sharpening → canvas)
  → Canvas
```

### Stochastic Render Loop

RAF → `RenderService.RenderFrame()` → `GpuGaussianRenderer.Render()` → `RenderStochastic()`.

Per frame, SPP × (stochastic render + accumulate) + 1 display pass:
1. **Stochastic splat render** → `_stochasticTexture`: billboard quads with EWA, fragment does stochastic discard (`u >= effective_alpha`), opaque writes with depth test.
2. **Accumulate blend** → `_accumTexture`: fullscreen EMA blend with weight `1/frameCount`.
3. **CAS display** → canvas: contrast-adaptive sharpening on accumulated result.

Key behaviors:
- **Moving camera:** `_accumFrameCount` resets to 0 each frame → no inter-frame ghosting. SPP sub-samples averaged within the frame only.
- **Still camera:** `_accumFrameCount` grows to 1024 → deep progressive convergence.
- **Velocity-adaptive SPP:** movement=2, convergence burst=3, converged=1.
- **Min alpha floor:** during movement, low-alpha edge fragments boosted to 0.15 survival → fills holes.
- **Velocity-adaptive dilation:** subtle splat fattening via uniform (max +5%) bridges sub-pixel gaps.

### Sorted Render Loop (legacy)

Same as before: `Sort()` polls `_syncTask.IsCompleted` (non-blocking). If sort completed, pack compute runs, then render with new vertex buffer. Sort is self-throttling: 50ms minimum floor.

### Adaptive Resolution

Canvas pixel dimensions halve during fast camera movement, restore when slow. Thresholds in `GpuGaussianRenderer`:
- `LowResEnterVelocity = 0.0002f`
- `LowResExitVelocity = 0.00005f`

### Key Services

| Service | Role |
|---|---|
| `GpuService` | ILGPU WebGPU accelerator lifecycle; device sharing with ORT via `GpuShareService` |
| `DepthEstimationService` | ONNX depth inference + GPU pre/post-processing kernels |
| `DepthToGaussianKernel` | ILGPU kernel: depth + RGBA → packed Gaussian buffer |
| `GpuSplatSorter` | ILGPU radix sort (sorted mode) + velocity tracking + identity fill (stochastic mode) |
| `GpuGaussianRenderer` | WebGPU renderer: stochastic + sorted pipelines, accumulation, CAS post-processing |
| `RenderService` | RAF render loop orchestration + scene upload coordination |
| `SceneManager` | Active scene + camera state, fires `OnSceneChanged`/`OnCameraChanged` events |
| `CameraController` | FPS-style camera (WASD + mouse look + scroll zoom) |

### Pages

- **Home** (`/`) — Landing page (standard Blazor HTML)
- **Studio** (`/studio`) — Unified tool page: project management + scene generation + 3D viewer. Entire UI rendered via WebGPU (no HTML elements). Uses `StudioLayout` (full-viewport, no sidebar).
- **DepthSplat** (`/depth-splat`) — Legacy: standalone depth estimation + generation UI
- **Viewer** (`/viewer`) — Legacy: standalone 3D splat viewer, loads `.ply`/`.splat` files

### WebGPU UI Framework (`UI/`)

Custom immediate-mode-style UI rendered entirely via WebGPU for VR compatibility:
- `FontAtlas` — runtime bitmap font atlas (OffscreenCanvas → GPUTexture, 4 sizes)
- `UIRenderer` — batched quad renderer (up to 4096 quads, single draw call overlay)
- `InputManager` — polling-based input (mouse/keyboard/gamepad, pending buffer pattern)
- `UIElement` — retained-mode tree with hit testing
- Components: `UILabel`, `UIButton`, `UIPanel`, `UISlider`

### Project System

- `ProjectService` — OPFS-backed CRUD for projects (source images, generated scenes, settings)
- `Project` / `ProjectSettings` / `ProjectSource` / `ProjectScene` — data models
- OPFS structure: `/spawnscene/projects.json` (index) + `/spawnscene/projects/{id}/` (files)

### Build Constraints (csproj)

- AOT by default (`SpawnSceneAot`, 2026-10-02): `RunAOTCompilation = true` with `WasmStripILAfterAOT = false` (ILGPU
  compiles kernels from IL at runtime) and `PublishTrimmed = true` (WASM AOT requires it; the SpawnScene assembly is
  rooted). The AOT publish takes about an hour; `-p:SpawnSceneAot=false` for a fast interpreted dev publish
- `CompressionEnabled = false`
- `TrimmerRootAssembly` entries for ILGPU, ILGPU.Algorithms, SpawnDev.ILGPU

### Training defaults worth knowing

- Densification uses AbsGS's signal (sum of per-pixel |dL/dmean2D|; bar 6e-4 since 2026-10-11, 8e-4 before, High / Max 4e-4)
  since 2026-10-06; `&absgrad=0` restores
  the reference signed sum (2e-4). Bicycle 7K held out +0.43 dB / SSIM +0.038 with fewer splats; Truck equal with 57%
  fewer. TrainerGate's `absgrad` case guards it.
- Versus the reference (gsplat, same photos held out, llffhold=8, COLMAP poses), TruckFull 30K: ours 24.95 dB / SSIM
  0.887 with 0.89M splats in 25 min, gsplat 25.13 / 0.877 with 3.79M (c49, 2026-10-06). `&mcmc=1` (gsplat MCMCStrategy)
  exists but lost its 7K A/B, so it is opt-in.
- **Floater carve** (default since 2026-10-07, `&carve=0` off): a GPU census (SplatTrainerGpu.Floaters) measures each
  splat's share of blending weight in front of the photos' surfaces; >= 0.9 is removed every 1000 iterations while
  densifying and at the end, plus splats under 1 px of weight in every photo. Bicycle 7K held out 25.01 -> 24.97 dB,
  SSIM 0.7630 -> 0.7643, sky drips and near-grass haze gone off the photo path; TruckFull 7K 23.74 -> 23.94 dB.
- **Free space against the photos' depth is a DEFAULT (2026-10-13; TJ: floaters "all over the room" off the photo path, "none
  of them show up on the depth maps"):** `&freespace=0.3` + `&freespacecover=1` (SplatTrainerGpu.FreeSpace; `&freespace=0`
  off). Loss per pixel = the opacity in front of (1 - 0.15) x the photo's DAv3 depth (1 - T_f), scaled by the opacity
  BEHIND it (cover: no push where nothing is behind, so a wrong far depth cannot open a hole). Only where the generate kept
  depth maps (our SfM; not COLMAP-posed benchmark runs). Held out vs off: pine cone 15.64 -> 16.51, Kitchen 31.71 -> 31.70,
  Bicycle 24.65 -> 24.65, Bathroom 19.22 -> 18.59 (one bright-window photo); the held-out photos' own depth agreed better
  on all. Judge floaters HELD OUT + Wander + `HELD-OUT PHOTO DEPTH` (`&depthcheck=1`), never supervised PSNR (COLMAP poses
  on the pine cone: 31.4 supervised / 12.4 held out). Research/floaters-photo-depth-2026-10-13.md. The census can also
  carve against the photos' depth (`&depthcarve=1`, weak: 39% -> 37% in front) and TrainerGate covers all of it.
- **Census: a pixel with no surface has nothing in front of it** (fixed 2026-10-07, 37c1fd2). Pixels that never turned
  opaque kept a 3e38 sentinel and every splat on them counted as a floater: the carve deleted the still-thin walls of
  TJ's Bathroom ("TONS of holes"). TrainerGate's thin-splat-in-a-hole case guards it. Bicycle unchanged by the fix
  (k1 25.06 / 0.7662 vs 25.07 / 0.7663). The end carve's splats are compacted before the save (GpuDensify PruneOnly).
- **Depth init + per-photo exposure gains are DEFAULTS (2026-10-08; Tuvok proposed, TJ approved; the gains are gated by `&exposure=auto` since 2026-10-09, below):** `DepthFusionInitStride` 4 (seeds from the
  photos' DAv3 depth where two views agree; `&depthinit=0` off) and exposure gains only (`&exposure=0` off, `=1`/`affine`
  the full 3x4). Bathroom held out 15.58 -> 18.57 dB with both, fair score (gains fitted on the left half, right half
  scored - logged as "held out RIGHT HALF") 18.88 -> 24.32 from the gains; Bicycle fair +0.16; Truck neutral.
- **Random training background is a DEFAULT (2026-10-08; Tuvok proposed, TJ approved; benchmark cost checked 2026-10-09: none, within noise on 5 runs):** each step composites over a random colour, zero-mean
  at half width ([-0.25, 0.25]; SplatTrainerGpu.RandomBackground/ZeroMeanBackground/BackgroundAmplitude). Over black a
  half-transparent wall matched the photos as well as a solid one: the black off the photo path in rooms was the
  background showing through (`&bg=1,0,1` captures over magenta). Bathroom see-through 12.0% -> 5.4% of off-path
  pixels, held out 18.82 dB (black 18.45-18.69); Truck neutral; Bicycle -0.04 fair. [0, 1] (the reference's) darkens
  scenes where T stays > 0 (Bicycle -0.37 dB). `&randombg=0` black, `=1` [0, 1], `&randombgamp=A`. Scoring, the
  census, held-out pose refinement and the TrainerGate stay over black (the gate's background stage = FD-verified).
- **Parity defaults (2026-10-09, Tuvok; TJ: "if you are sure, change them")** - measured on 11 benchmark scenes at 7K vs
  gsplat 1.5.3 and Brush v0.3.0 with one scorer (tools/rescore.py) plus the Bathroom phone capture; Research/parity-matrix.md,
  Research/overnight-2026-10-09.md. With all four: mean PSNR 26.98 vs Brush 26.95 / gsplat 26.73, SSIM 0.851 vs 0.841 / 0.833,
  LPIPS 0.190 vs 0.200 / 0.207; Bathroom fair 24.97 (24.85 before).
  1. Position lr decays 100x over the run's OWN length (`PositionLrMaxSteps` 0 = schedule length; was a fixed 30,000 that left
     a 7K run at 0.34x and underfitting). `&poslrsteps=30000` = old.
  2. `&exposure=auto` (ExposureAutoOption): per-photo gains only when the photos' EXIF exposure varies by >= 1/3 stop, or the
     photos carry no EXIF (unknown keeps gains); the dataset path (no EXIF read) uses gains for video sets only. Gains off was
     better on 8 of 9 fixed-exposure scenes (up to +1.4 dB), gains on are worth 5.9 dB fair on Bathroom (6.1 stops of EXIF
     spread). `&exposure=gains` forces on, `=0` off.
  3. Subgroup backward (SplatTrainerGpu.UseSubgroupBackward; SplatTrainerShaders.SubgroupBackward): WebGPU `subgroups`
     reduction that skips subgroups a splat does not touch - 1.6-1.8x faster training, same quality, TrainerGate PASS.
     Verified only on RTX 4000-series / Chrome 151 (subgroup size 32); no-feature devices keep the tree. `&subgroups=0` off.
  4. Revised opacity (SplatDensityControl.RevisedOpacity; GpuDensify + host oracle): clone + parent and split children get
     1 - sqrt(1 - a). Better on 10 of 11. `&revisedopacity=0` off.
  5. (2026-10-10) Log-scale lr 0.01 decaying to 0.006 over the run (Brush's; was a flat 0.005): better on all 11 benchmark
     scenes (+0.03..+0.53) and Bathroom (fair 25.15). With all five, in-app mean PSNR 27.26 (Brush 26.95, gsplat 26.73).
     `&scalelr=0.005&scalelrend=0` = old.
  6. (2026-10-10) Tight tile footprints (SplatTrainerGpu.TightTiles): emit_keys bins a splat into the per-axis box of the
     ellipse where opacity x weight >= 1/255 (capped at the 3-sigma square) - exact, TrainerGate PASS; keys -60%, training
     ~1.3x faster (Counter 316 -> 239 s, Train 192 -> 150 s). `&tighttiles=0` off.
  7. (2026-10-10) Deferred key count (SplatTrainerGpu.DeferKeyCount): a training step that does not read its loss no
     longer reads the emit counter back - the radix sort sizes itself from it on the GPU (GpuRadixSort.SortIndirect), ranges
     and scatter read a GPU-written count, demand peaks on the GPU and overflow is caught at the next sync. Exact (TrainerGate
     PASS, render bit-identical); Counter 239 -> 200 s, Train 148.5 -> 127.5 s, same scores. `&deferkeys=0` off.
  8. (2026-10-10) No densify apply probe (Studio.Training DensifyProbeOption): the 3-view before/after score at every
     densify was a log-only forensic costing ~1.2 ms a step with the GPU idle; Counter 204 -> 197 s, Train 128 -> 121 s,
     same scores. `&densifyprobe=1` brings it back. Diagnostic: `&cputimes=1` (encode vs wall vs densify per step).
  9. (2026-10-11) Densify bar 6e-4 (SplatDensityControl.GradientThreshold; was gsplat's absgrad 8e-4): all 11 benchmark
     scenes up (mean 27.26 -> 27.44) for ~10% more training time, ~1.3-1.7x splats; viewer 183 -> 155 fps (Bicycle, user
     path), scene 91 -> 120 MB. High / Max presets densify at 4e-4 (ReconstructionPresets.HighDensifyBar): at 15K it beat
     6e-4 on Train / Bonsai / Counter (+0.09 / +0.32 / +0.16) for ~27% more time.
     `&densifygrad=X` sets it on every path (was dataset-only before f9d5056).
  Diagnostics: `&blobpick=1` (splats painting bad held-out views), `&splatstats=1` (dataset path too), tools/gap_anatomy.py.
  Opt-ins: `&minviews=N`, `&camerabubble=X`, `&nearplane=X`.
- **Opt-ins under evaluation** (also on ANY Studio URL, e.g. `spawnscene.com/studio?depthinit=4&exposure=1`):
  `exposure=1` per-photo 3x4 affine exposure, the photos' mean folded into the scene at the end (TrainerGate exposure
  case); `depthinit=N` seeds from the photos' DAv3 depth where two views agree, coloured from the device decode
  (DepthFusionInit, DepthFusionInitTests). Bathroom both: held out 15.58 -> 18.27 dB, SSIM 0.709 -> 0.836 (g4).
  `edgesnap=1` single-photo depth edges snapped to colour (DepthEdgeSnap, DepthEdgeSnapTests); `inpaint=1` MI-GAN paints
  the hidden behind-edge and past-the-frame layers (HiddenLayerInpaint, LostBeard/spawnscene-models via the hub;
  autotest=inpaint-parity = onnxruntime to 3 decimals); `depthmodel=depth-anything-v3-base`;
  `depthloss=X` (with depthinit) depth supervision - L1 on the rendered inverse depth against each photo's scaled DAv3
  depth, X -> X/100 (SplatTrainerGpu.Depth; the `//DEPTH:` shader lines build the supervised pipelines, the defaults stay
  byte-identical; TrainerGate depth stage = finite differences). Edge snap's slope guard `snapmid` (0.3). Harness-only:
  `&carveunseenpx=W`, `&inpaintreach=X`, `&cellstretch=X`. Research/single-photo-tearing-2026-10-07.md, PLANS.md.
- **Capture feedback:** ProjectScene.PhotosPlaced/Total/NotPlaced; the scene card counts them, the Photos tab badges
  the photos SfM could not place. A photo held sideways enters SfM with transposed intrinsics and trains with one
  quarter turn; the focal calibration uses the majority intrinsics' pairs.
- **Splat size cap 0.1 x rig radius** (was 0.05, a leftover from i32 fixed-point gradients): far background at the cap
  shattered into tiny depth-drifting splats = dark specks in the sky off-path. Bicycle 7K held out 24.98 -> 25.07 dB,
  TruckFull 23.94 -> 24.10; no cap at all is worse on Truck (23.85) and brings sky drips back on Bicycle.
- Judge quality OFF the photo path too: Studio.Wander's views (in/up/low/out/mid, pan-0..7 = turning around at the rig
  centre with the photo count per heading, over-0/1 = outside the rig) in the project and dataset
  autotests, `tools/compose_wander.py <Dataset> <TAG>[,<TAG2>] [gsplat dir]`. Every held-out view sits beside a photo.
- Every per-splat / per-pixel WGSL pass dispatches through `SplatTrainerGpu.DispatchLinear` (wraps past 65535
  workgroups; the shader rebuilds the flat index from `num_workgroups`). An X-only dispatch dies past 4,194,240 items.
- `&gpumem=N` sets a run's training budget (a fresh harness profile is otherwise Auto = 4 GB, cap ~3.3M splats).

### Single photo: what a moved camera sees (2026-10-06)

- Focal length from EXIF, else DAv3's camera estimate (the old 1.2x-the-long-side guess made rooms 1.5-2x too deep).
- Each depth-grid splat spans its cell (`SplatCovariance.SurfaceDiskFromNeighbors`), so receding surfaces stay solid.
- `OcclusionFill` adds two hidden layers on the GPU: background behind every depth edge (max/min depth filters + a
  far-priority push-pull pyramid) and the photo continued 35% past its frame. `&occfill=0` turns it off. Room sample,
  empty share of a view moved 10-30% of the scene depth: 15-39% before, 0-3% after (13.7% on a 30% orbit).
- The viewer's Settings panel has **Scene depth** for photo scenes (`SplatRows.Relief`): splats slide along their own
  pixel rays, so the photo's view is unchanged and only the depth scales. `&scenedepth=k` sets it in a harness run.
- Measure with `autotest=generate-room&holeviews=1` and `SPAWNSCENE_EDIT_SHOT_ON='\[Holes\] VIEW (\w+) READY'`.

### Massive scenes: LOD tree, streaming, partitioned training (Plans/lod-streaming.md)

- **LOD tree** (`LodTree` CPU oracle, `GpuLodTree` GPU build, `LodMerge`): Tiny-LoD grid merges, monotone metric so the
  parallel cut is exact; `GpuSplatSorter` draws only the cut (compacted, prefix-sorted, drawn indirect), steered to a
  splat budget (`&lodbudget`, floored at the scene's tau). XR measures the cut at the eye's focal and gets a device
  budget (600K Quest browser / 1.5M tethered).
- **`.spawnscene` v3** (`LodChunkFile`): the tree breadth-first (`LodLayout`/`GpuLodLayout`, leaves = LOD size 0),
  16K-node run-aligned chunks gzipped one by one, each with its parent chunks (`Needs`). Written by `LodStreamWriter`
  one block at a time under a top (Export streaming = one block).
- **Streaming** (`GpuLodPager`, `&lodpool=N`): a fixed pool of pages; the paged cut stands a node in for missing
  children and asks for their chunk (priority = stand-in px); loads closed under `Needs`, evicts only unused pages
  (never one loaded since the previous readback). Sources: a File by slices (Open scene file), memory, or HTTP Range.
- **Partitioned training** (`&blocks=CxR`, Studio.Partition): coarse model + blocks with outside frozen; a result past
  one run's splat cap (or `&streamed=1`) is never merged - it is saved as a streamed project scene
  (`ProjectScene.Format = lod`, `scenes/{id}.spawnscene`) and always opened streamed.
- Tests: LodLayoutTests / LodPagerSimTests / GpuLodLayoutTests (CPU accelerator); `LodLayoutRealSceneTests` is Explicit.

### 360, masks and trainer experiments (2026-11-28 .. 12-01, Bones)

- **360 import in the browser:** a 2:1 photo (OnFileSelected) or video (VideoFrameExtractor) becomes Ring10 views on the GPU
  (Equirect360Converter + EquirectViewRenderer), each with its rig; RigCompletion places the views SfM misses. Datasets: Bigsur360Stills
  (picked 8K stills), Bigsur360Video / Bigsur360VideoWide (4K clips). vs COLMAP both paths: rotation ~0.07 deg, centres < 0.05%.
- **Evaluating video against stills:** take each frame's identity from the PIPELINE, never from a schedule. `&videoframetimes=1` logs the
  frame the browser shows per slot (requestVideoFrameCallback mediaTime); feed it to tools/map_video360_frames.py as MAP_MEDIA_TIMES. Two
  days of "the video path is 3% off" were this evaluation mapping frames to the wrong stills (Research/360-video-2026-10-15.md, top).
- **Opt-ins, measured, not defaults:** `&pixelmask=1` (the target's alpha weights the loss: masked pixels supervise nothing; TrainerGate
  "pixel mask"); `&mvdensify=K` (FastGS multi-view densify gate: -34% splats for -0.1..-0.17 dB, or equal quality with -8% splats);
  `&tbwd=1` (PERF-GS transposed backward: correct, 2-10% SLOWER than the subgroup backward on WebGPU - Plans/transposed-backward.md).
- **Person / operator masks:** SAM 2 (Apache 2.0 weights, promptable at the 360 nadir) is the clean model; Tuvok estimates 1-2 days for ML
  ONNX image mode; waits on TJ's go and footage with an operator (Research/splat-landscape-2026-11-28.md).
- **SpawnDev.Blazor.BootRecovery** (WORKAROUND, dotnet/runtime#135090) recovers a boot file the browser cached as failed; it fired for real
  on the live site 2026-12-01.
- The generate-room autotest's PASS waits for the scene's save, the viewer and the thumbnail (it used to race the OPFS save).
- **`tools/_cdp_dataset.js <Dataset> <iterations>`: the iteration count is the 2nd POSITIONAL argument.** A `TRAIN=` env var is ignored; a log
  that opens `=== <Dataset>, 0 iters ===` generated but never trained (two 2026-12-01 operator runs were untrained this way).
- **`&nadirmask=D`** (opt-in, 25cef13): 360 views' pixels within D degrees of the panorama's straight-down direction get loss weight 0
  (NadirMask; the masked unpack shader, x the alpha weight). TrainerGate "nadir mask", NadirMaskTests. The operator's head can reach near
  the horizon on a handheld clip (Moscow360Metro), so the cap alone cannot remove a person: that is SAM 2's job.
- **`&personmask=1`** (opt-in, e97c621, ML 5.8.54): D-FINE-S person boxes -> SAM 2.1 tiny box prompts on each 360 view's own GPU pixels,
  folded into per-view 256x256 GPU masks (ViewMask; TrainerGate "view mask") that the masked unpack applies. Pair with `&nadirmask=25` for the
  mount. Moscow A/B: removes the operator ghost and keeps the floor (cap 60 alone leaves floor junk) - Plans/operator-masking.md.
  PersonBoxFilter (dde81ac): person boxes under 3% of a view are skipped (`&personminarea`) - scenery false boxes (Bigsur sea rocks)
  are 0.07-1.5%, the operator 8-30%; Bigsur360Stills (no people) then masks 0 of 108 views. Offline checks: tools/offline_masks/.

### Disk hygiene (TJ, 2026-10-05)

One publish folder per purpose (`_pub_tuvok_est` 8104, `_pub_tuvok_gate` 8105), overwritten; every harness run deletes
its `spawnscene-harness-<port>` profile; an export lives in one place (`_pub_tuvok_est/wwwroot/samples`); screenshots
only for numbers being reported.

### Deployment

GitHub Actions workflow (`.github/workflows/deploy-to-github-pages.yml`, manual trigger) publishes to `gh-pages` branch: AOT with the
default WasmDedup (WasmDedup=false is non-production only; ILGPU 5.4.38 fixed the slow aot-instances step), 16 GB swap + a `[mem]`
sampler for the runner's memory peak, SDK 10 via global.json. It rewrites the base tag in `index.html` to `/SpawnScene/` and copies `index.html` to `404.html` for SPA routing.
