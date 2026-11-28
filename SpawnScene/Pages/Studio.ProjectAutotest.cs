using SpawnDev.SpawnJS.JSObjects;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

// ?autotest=project - the USER path end to end, not the dataset harness's own path.
public partial class Studio
{
    /// <summary>
    /// Build a project the way a user does (photos stored as project sources), press Generate (the real
    /// <see cref="GenerateMultiViewScene"/>: poses, init, TRAINING, save), then open the saved scene the way
    /// clicking it does, and capture the viewer at the first photo's pose before and after the reload.
    /// </summary>
    /// <remarks>
    /// The captures are the check: "project_live" (the trained scene still in memory) and "project_reloaded"
    /// (the same scene read back from OPFS) must match. Two red-check captures load the SAME saved scene the ways
    /// a broken load would - "project_misread_rgb" (SH DC colours drawn as RGB, what every load did before the
    /// colour flag) and "project_no_sh" (the SH bands missing) - so the comparison is shown to be able to fail.
    /// Speaks the dataset harness's markers ([Dataset] READY-FOR-CAPTURE free-..., DONE, FAIL):
    /// <c>AUTOTEST=project node tools/_cdp_dataset.js NAME ITERS</c>, with COUNT / STRIDE picking the photos.
    /// </remarks>
    /// <summary>&amp;preset=Draft|Standard|High|Max (harness): the project autotest's preset, applied as the UI applies it.</summary>
    public static string? AutotestPreset { get; set; }

    /// <summary>&amp;fillsetting=1 (harness): the project autotest's project has Fill unseen directions On (ProjectSettings.FillUnseen).</summary>
    public static bool AutotestFillSetting { get; set; }

    private async Task RunProjectAutotestAsync(string datasetName, int trainIters, int count, int stride,
        int maxSplats = 3_000_000, int trainRes = 1024, bool pageOnly = false)
    {
        Console.WriteLine(
            $"[Dataset] project autotest name={datasetName} train={trainIters} count={count} stride={stride}");
        try
        {
            if (!_gpuService.IsInitialized) await _gpuService.InitializeAsync();

            var manifest = await _importService.TryLoadManifestAsync(datasetName);
            List<string> allNames;
            string imageDir;
            // A video manifest goes through the USER path: the harness picks the file into the real <input type=file>
            // (CDP DOM.setFileInputFiles fires its change event), OnFileSelected -> AddVideoSourcesAsync -> OPFS
            // (Research/video-path-audit-2026-10-08.md, TJ 2026-10-08: "we say we support video ... never seen a test").
            string? video = manifest != null && !string.IsNullOrEmpty(manifest.Video) ? manifest.Video : null;
            if (video != null)
            {
                allNames = new List<string>();
                imageDir = "";
            }
            else if (manifest != null && manifest.Images.Count >= 2)
            {
                allNames = manifest.Images;
                imageDir = $"datasets/{datasetName}/{manifest.ImageDir}";
            }
            else if (datasetName == "Bathroom")
            {
                // TJ's phone capture (no manifest) - the gh-pages crash repro, 2026-09-28.
                allNames = ImageImportService.BathroomImages.ToList();
                imageDir = $"datasets/{datasetName}";
            }
            else
            {
                Console.WriteLine($"[Dataset] FAIL: {datasetName} has no photo manifest with 2+ images");
                return;
            }
            var names = allNames.Where((_, i) => i % Math.Max(1, stride) == 0).Take(count).ToList();

            // -- A project, with the photos stored exactly as the file picker stores them --
            var settings = new ProjectSettings { TrainIterations = trainIters, TrainMaxSplats = maxSplats, TrainMaxDimension = trainRes };
            // &preset=High (harness): the preset a user picks, applied as the Preset buttons apply it (iterations, training
            // size, keypoints, densify bar) - it replaces the harness's train= / resolution.
            if (AutotestPreset != null && ReconstructionPresets.All.Any(p => p.Name == AutotestPreset))
            {
                ReconstructionPresets.Apply(settings, AutotestPreset);
                trainIters = settings.TrainIterations;   // the checks below compare against what was trained
                Console.WriteLine($"[Dataset] preset {AutotestPreset}: {settings.TrainIterations} iterations, training size {settings.TrainMaxDimension}");
            }
            // &fillsetting=1 (harness): the project's own Fill unseen directions setting On, as the UI's On button sets it (no
            // URL &fillunseen, which would bypass the setting this checks).
            if (AutotestFillSetting) settings.FillUnseen = true;
            var project = await _projectService.CreateProjectAsync($"autotest {datasetName} {DateTime.Now:MMdd-HHmmss}", settings);
            var t0 = DateTime.UtcNow;
            if (video == null && manifest?.Pick == true)
            {
                // The USER path for photos: every image picked into the real <input type=file> at once (OnFileSelected).
                _projects = await _projectService.ListProjectsAsync();
                _activeProject = _projects.First(p => p.Id == project.Id);
                _state = StudioState.ProjectDetail;
                BuildProjectDetailUI();
                _fileSelectedDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                Console.WriteLine($"[Dataset] PICK-FILE input[type=file][accept^=\"image/*\"]|" +
                    string.Join(";", names.Select(n => $"{imageDir}/{n}")));
                var pickedPhotos = await Task.WhenAny(_fileSelectedDone.Task, Task.Delay(TimeSpan.FromMinutes(30)));
                _fileSelectedDone = null;
                _projects = await _projectService.ListProjectsAsync();
                var storedPhotos = _projects.First(p => p.Id == project.Id);
                if (pickedPhotos is not Task<bool> || storedPhotos.Sources.Count < 2)
                {
                    Console.WriteLine($"[Dataset] FAIL: the picked photos gave {storedPhotos.Sources.Count} sources");
                    return;
                }
                names = storedPhotos.Sources.Select(s => s.FileName).ToList();
            }
            else if (video != null)
            {
                if (!VideoFrameCountGiven && manifest!.VideoFrames > 0) VideoFrameCount = manifest.VideoFrames;
                _projects = await _projectService.ListProjectsAsync();
                _activeProject = _projects.First(p => p.Id == project.Id);
                _state = StudioState.ProjectDetail;
                BuildProjectDetailUI();
                _fileSelectedDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                Console.WriteLine($"[Dataset] PICK-FILE input[type=file][accept^=\"image/*\"]|datasets/{datasetName}/{video}");
                var picked = await Task.WhenAny(_fileSelectedDone.Task, Task.Delay(TimeSpan.FromMinutes(30)));
                _fileSelectedDone = null;
                _projects = await _projectService.ListProjectsAsync();
                var stored = _projects.First(p => p.Id == project.Id);
                if (picked is not Task<bool> || stored.Sources.Count < 2)
                {
                    Console.WriteLine($"[Dataset] FAIL: the picked video gave {stored.Sources.Count} frames");
                    return;
                }
                names = stored.Sources.Select(s => s.FileName).ToList();
            }
            foreach (var name in video != null || manifest?.Pick == true ? Enumerable.Empty<string>() : names)
            {
                using var photo = await FetchBlobAsync($"{imageDir}/{name}");
                // Real size, as the file picker records it; the bitmap's pixels are never read here.
                var (pw, ph) = await ImageSizeAsync(photo);
                // A manifest that declares its images as 360 views ("rig": "ring10") carries the rig into the project, as the
                // in-browser 360 import will; RigCompletion then poses the views SfM cannot place.
                var rig = manifest?.Rig == "ring10" ? RigCompletion.FromRing10Name(name) : null;
                await _projectService.AddSourceAsync(project.Id, name, photo, pw, ph, rig);
            }
            Console.WriteLine(
                $"[Dataset] project {project.Id}: {names.Count} photos stored in " +
                $"{(DateTime.UtcNow - t0).TotalSeconds:F1}s ({names.First()} .. {names.Last()})");

            _projects = await _projectService.ListProjectsAsync();
            // The project browser as a user lands on it, with this project in the list.
            _hideUiOverlay = false;
            _state = StudioState.ProjectBrowser;
            BuildProjectBrowserUI();
            await Task.Delay(1500);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_browser");
            await Task.Delay(2500);
            _activeProject = _projects.First(p => p.Id == project.Id);
            _state = StudioState.ProjectDetail;
            // The project page as a user sees it, settings included.
            _hideUiOverlay = false;
            BuildProjectDetailUI();
            await Task.Delay(1500);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_page");
            await Task.Delay(2500);
            // ...and scrolled to the bottom: the Training settings and Generate sit under the photo list.
            _projectDetailScroll?.ScrollToBottom();
            await Task.Delay(1500);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_page_settings");
            await Task.Delay(2500);
            if (pageOnly) { Console.WriteLine("[Dataset] DONE"); return; }
            // -- Generate, exactly as the button does --
            // No render-mode setup here: this used to force sorted / full resolution first "for deterministic captures",
            // which hid that the Generate button left the viewer in the stochastic renderer (TJ saw the freshly trained
            // scene full of floaters that a reopen did not show, 2026-10-07). The viewer state Generate leaves is checked.
            t0 = DateTime.UtcNow;
            await GenerateMultiViewScene();
            if (_gpuRenderer.RenderMode != SplatRenderMode.Sorted || _gpuRenderer.AdaptiveResMode != AdaptiveResMode.ForceFull)
            {
                Console.WriteLine($"[Dataset] FAIL: after Generate the viewer shows {_gpuRenderer.RenderMode} at " +
                    $"{_gpuRenderer.AdaptiveResMode} resolution; reopening a scene shows Sorted at ForceFull");
                return;
            }
            Console.WriteLine($"[Dataset] viewer after Generate: {_gpuRenderer.RenderMode}, {_gpuRenderer.AdaptiveResMode}");
            var liveScene = _sceneManager.ActiveScene;
            var saved = _activeProject?.Scenes.LastOrDefault();
            if (saved == null || liveScene == null)
            {
                Console.WriteLine($"[Dataset] FAIL: Generate produced no saved scene ({_statusMessage})");
                return;
            }
            Console.WriteLine(
                $"[Dataset] project scene {saved.Id} saved after {(DateTime.UtcNow - t0).TotalSeconds:F0}s: " +
                $"{saved.SplatCount:N0} splats, trained {saved.TrainedIterations:N0} iters, " +
                $"shDc={saved.ColoursAreShDc}, shDegree={saved.ShDegree}, {saved.SizeBytes / (1024 * 1024)} MB, " +
                $"{liveScene.TrainingViews.Count} training views");
            // The cap bounds ONE training run. A partitioned scene (Studio.Partition) trains each block under it and merges
            // what each keeps, so the scene may hold up to blocks x cap - growing past one run's budget is the point.
            long sceneCap = (long)maxSplats * TrainingBlocks.Columns * TrainingBlocks.Rows;
            if (saved.SplatCount > sceneCap)
            {
                Console.WriteLine($"[Dataset] FAIL: {saved.SplatCount:N0} splats exceeds the project's cap {sceneCap:N0}" +
                    (sceneCap != maxSplats ? $" ({maxSplats:N0} a block)" : ""));
                return;
            }
            if (trainIters > 0 && saved.TrainedIterations != trainIters)
            {
                Console.WriteLine($"[Dataset] FAIL: asked for {trainIters} iterations, the saved scene got {saved.TrainedIterations}");
                return;
            }
            // SH degree follows the reference schedule (one band per 1,000 iterations), so a 1,000-iteration scene
            // legitimately has none; expect exactly what the schedule reached on the last iteration.
            int expectDegree = trainIters > 0 ? SphericalHarmonics.DegreeForIteration(trainIters - 1) : 0;
            if (trainIters > 0 && (!saved.ColoursAreShDc || saved.ShDegree != expectDegree))
            {
                Console.WriteLine(
                    $"[Dataset] FAIL: trained scene saved with shDc={saved.ColoursAreShDc} shDegree={saved.ShDegree}, " +
                    $"expected shDc=True shDegree={expectDegree}");
                return;
            }

            // &exportcolmap=1: our SfM as COLMAP text (as the sample autotest does) - the 360 pose check compares it with COLMAP's own
            // spherical reconstruction (tools/compare_pano_poses.py).
            if (ExportColmapOption) await ExportColmapAsync();

            // &dumpheld=1: the trainer's render of every held-out photo's view (held-<name>-trainer.png), as the sample
            // autotest does - the Bathroom's free-space loss sat on ONE held-out photo (2026-10-13) and had to be looked at.
            if (DumpHeldOption)
                foreach (var hv in liveScene.TrainingViews.Where(v => !v.UsedForSupervision))
                {
                    await StashTrainerRenderAsync($"held-{System.IO.Path.GetFileNameWithoutExtension(hv.ImageName)}", hv.Camera);
                    await Task.Delay(1500);   // the harness polls every 500 ms
                }

            // -- Before and after the round trip through OPFS, from the same pose --
            var seat = liveScene.TrainingCameras.Count > 0 ? liveScene.TrainingCameras[0] : null;
            await CaptureProjectViewAsync("live", seat);

            await LoadProjectSceneAsync(saved);
            await CaptureProjectViewAsync("reloaded", seat);
            // Off the photo path, where TJ found the floaters every capture above missed (Studio.Wander).
            await CaptureWanderViewsAsync(liveScene);

            // SH storage: new saves are SphericalHarmonics.Parts files, and a scene saved before the split (one
            // row-major file) must load to the SAME part buffers, bit for bit, through the GPU split.
            // Skipped past 500K splats: it copies every SH float into .NET twice (1.9M splats = 2 x 342 MB), past the WASM
            // heap - c14 (TruckFull 30K) died here with OutOfMemoryException after a good training. A format check
            // needs no full-size scene.
            if (saved.ShDegree > 0 && saved.SplatCount > 500_000)
                Console.WriteLine($"[Dataset] legacy SH load check skipped ({saved.SplatCount:N0} splats > 500,000)");
            else if (saved.ShDegree > 0)
            {
                if (saved.ShParts != SphericalHarmonics.Parts)
                {
                    Console.WriteLine($"[Dataset] FAIL: scene saved SH as {saved.ShParts} parts, expected {SphericalHarmonics.Parts}");
                    return;
                }
                var fromParts = await _gpuRenderer.ReadShRestPartsAsync();
                if (fromParts == null) { Console.WriteLine("[Dataset] FAIL: the reloaded scene has no SH on the GPU"); return; }
                var rows = SphericalHarmonics.JoinParts(fromParts);
                using (var legacy = new Uint8Array(System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan()).ToArray()))
                    await _projectService.RewriteSceneShAsLegacyRowsAsync(project.Id, saved.Id, legacy);
                _projects = await _projectService.ListProjectsAsync();
                _activeProject = _projects.First(p => p.Id == project.Id);
                var legacyScene = _activeProject.Scenes.First(sc => sc.Id == saved.Id);
                await LoadProjectSceneAsync(legacyScene);
                var fromRows = await _gpuRenderer.ReadShRestPartsAsync();
                int bad = fromRows == null ? -1 : Enumerable.Range(0, fromParts.Length)
                    .Sum(part => fromParts[part].Length != fromRows[part].Length ? int.MaxValue / 4
                        : fromParts[part].Where((v, i) => BitConverter.SingleToInt32Bits(v) != BitConverter.SingleToInt32Bits(fromRows[part][i])).Count());
                Console.WriteLine(bad == 0
                    ? $"[Dataset] legacy SH load PASS: {rows.Length:N0} row-major floats split on the GPU to the same {SphericalHarmonics.Parts} part buffers, bit for bit"
                    : $"[Dataset] FAIL: legacy SH load differs from the part load ({bad} floats, -1 = no SH)");
                if (bad != 0) return;
            }

            // The viewer as a user sees it, its HUD (back, view buttons, stats) on.
            _state = StudioState.SceneViewer;
            _hideUiOverlay = false;
            BuildViewerHudUI();
            await Task.Delay(1500);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_viewer_hud");
            await Task.Delay(2500);
            // ...and with its render settings open.
            _showSettings = true;
            BuildViewerHudUI();
            await Task.Delay(1000);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_viewer_settings");
            await Task.Delay(2500);
            _showSettings = false;
            BuildViewerHudUI();

            // Red checks on the same loaded scene.
            if (saved.ColoursAreShDc)
            {
                _gpuRenderer.ColoursAreShDc = false;
                _gpuRenderer.RepackForDisplay();
                await CaptureProjectViewAsync("misread_rgb", seat);
                _gpuRenderer.ColoursAreShDc = true;
                _gpuRenderer.RepackForDisplay();
            }
            if (saved.ShDegree > 0)
            {
                _gpuRenderer.SetShRest(null, 0);
                _gpuRenderer.RepackForDisplay();
                await CaptureProjectViewAsync("no_sh", seat);
            }
            // The project page again, now with its generated scene: scenes sit above the photo grid.
            _state = StudioState.ProjectDetail;
            _hideUiOverlay = false;
            _projects = await _projectService.ListProjectsAsync();
            _activeProject = _projects.First(p => p.Id == project.Id);
            _projectTab = "Scenes"; // as Back from the viewer opens it
            BuildProjectDetailUI();
            await Task.Delay(2000);
            Console.WriteLine("[Dataset] READY-FOR-CAPTURE free-project_page_with_scene");
            await Task.Delay(2500);
            Console.WriteLine("[Dataset] DONE");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Dataset] FAIL: {ex}");
        }
    }

    private async Task CaptureProjectViewAsync(string name, CameraParams? seat)
    {
        if (seat != null) _cameraController?.SetPose(seat.Position, seat.Forward, seat.Up);
        _hideUiOverlay = true;
        await Task.Delay(1500);
        Console.WriteLine($"[Dataset] READY-FOR-CAPTURE free-project_{name}");
        await Task.Delay(2500);
    }
}
