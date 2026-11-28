# 360 video and photos in the browser (plan, 2026-11-28, Bones)

Research/360-video-2026-10-15.md "Next" 2. Today a 360 source only works through `tools/equirect_to_views.py` (offline). Rig completion
(8d8eb32) is in, so once views carry `ProjectSource.RigFrame` / `RigViewFromPano`, SfM + RigCompletion place every view (Big Sur 120/120).

## What exists, and two debts in it (found while reading, not yet fixed)

- `VideoFrameExtractor` runs an embedded JavaScript block (`window.__spawnVideoFrames`: seek, canvas, Laplacian sharpness, JPEG via
  `OffscreenCanvas.convertToBlob`). AGENTS.md: never write raw JS - a missing wrapper is added to SpawnJS.
- Every frame crosses into .NET as JPEG `byte[]` (`bytes.ReadBytes()`), and `ProjectService.AddSourceAsync(..., byte[] data, ...)` writes
  it back out through a new Blob. Rule 4: bulk bytes stay in JS. `WriteBinaryAsync(dir, name, Uint8Array)` already exists (zero-copy).

## Design

1. **Source in, no .NET bytes:** `AddSourceAsync` overloads for `Blob` and `Uint8Array` (the existing byte[] one funnels into them).
   Frames stay a JS `Blob` from `convertToBlob` to OPFS.
2. **Frame decode on the GPU:** each chosen frame (sharpest per slot, as today) is drawn once and uploaded with
   `GPUQueue.copyExternalImageToTexture` (video element / ImageBitmap) - no getImageData readback for the full frame.
3. **Views on the GPU:** one WGSL (or ILGPU) pass per view: for each output pixel, ray = view_from_pano^T * pinhole ray,
   `EquirectProjection.PixelForDirection`, bilinear with x wrapping (the CPU `RenderView` is the oracle; its 5 tests carry over,
   including the white-noise odd-size seam test). Output to a canvas-backed texture, `convertToBlob('image/jpeg')`, OPFS.
4. **2:1 detection:** a source whose width is twice its height (within a pixel) is offered as 360 (user can override); the
   project records `RigFrame = <frame name>`, `RigViewFromPano = ViewRotation(heading, pitch)` per view (Ring10 by default).
5. **Wrappers:** whatever SpawnJS lacks for 1-3 (VideoFrame / requestVideoFrameCallback, copyExternalImageToTexture from a video,
   OffscreenCanvas.convertToBlob) is added to SpawnJS (Data's library), not written as JS here.

## Verify

- CPU oracle vs GPU views on a synthetic panorama (max |diff| per channel), seam test included.
- Big Sur clip end to end in the browser: same 120/120 placement and COLMAP comparison as the offline views
  (`tools/compare_pano_poses.py`).
- Rule 4 audit of the diff: no full-frame `byte[]`, no getImageData of a full frame.

## The debt is wider than the extractor (found 2026-11-28 07:50) - FIXED in c83ba88 (same day)

All of the below is done: photos are Blobs / OPFS Files end to end, the extractor has no script and no frame bytes, the harness
dumps use SpawnJS. What remains for the 360 import is the GPU equirect pass itself (Design 3-4).


Rule 4 (no bulk bytes in .NET) and "never raw JS" are broken on SpawnScene's whole photo I/O path, not just video import:
- `Studio.Training` (~2270, training targets): every project photo is read into .NET (`ProjectService.GetSourceAsync` -> `byte[]`),
  wrapped in a new Blob and decoded with createImageBitmap. Same for `http` dataset photos (`GetByteArrayAsync`).
- `VideoFrameStore` (dataset-video harness path) keeps frames as `byte[]`; `ProjectService.AddSourceAsync(byte[])` for every import.
- `Studio.TrainerRenderDump` evaluates its own JS block; `VideoFrameExtractor` its whole pipeline.
The right fix is the I/O path end to end: a source stays a JS `Blob` / OPFS `File` (ProjectService already has `GetSourceFileAsync`
used by generate, and a zero-copy `WriteBinaryAsync(Uint8Array)`), decoded straight to `ImageBitmap` / GPU; sharpness as an ILGPU
kernel; the extractor's seek/draw loop on SpawnJS wrappers (HTMLMediaElement.CurrentTime, OffscreenCanvas.ConvertToBlob, DrawImage
exist; a "seeked" event await may need adding to SpawnJS). Then the 360 import is a GPU pass on top of a clean path.

## Open for TJ

Bones' default: the I/O-path fix FIRST, as its own change (it touches every import and every training run, so it gets its own
full CPU suite + live drive), then the 360 import on top. Say if the order or the scope should differ.
