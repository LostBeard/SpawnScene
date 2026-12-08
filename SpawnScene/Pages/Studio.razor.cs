using ILGPU;
using ILGPU.Runtime;
using Microsoft.AspNetCore.Components;
using Microsoft.AspNetCore.Components.Forms;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnScene.Models;
using SpawnScene.Services;
using SpawnDev.GameUI;
using SpawnDev.GameUI.Elements;
using SpawnDev.GameUI.Input;
using SpawnDev.GameUI.Rendering;

namespace SpawnScene.Pages;

public partial class Studio : IAsyncDisposable
{
    [Inject] private GpuService _gpuService { get; set; } = default!;
    [Inject] private SceneManager _sceneManager { get; set; } = default!;
    [Inject] private RenderService _renderService { get; set; } = default!;
    [Inject] private ProjectService _projectService { get; set; } = default!;
    [Inject] private DepthEstimationService _depthService { get; set; } = default!;
    [Inject] private DepthToGaussianKernel _gaussianKernel { get; set; } = default!;
    [Inject] private GpuGaussianRenderer _gpuRenderer { get; set; } = default!;
    [Inject] private HttpClient _http { get; set; } = default!;
    [Inject] private NavigationManager _nav { get; set; } = default!;
    [Inject] private XRService _xrService { get; set; } = default!;
    [Inject] private MultiViewGenerationService _multiViewService { get; set; } = default!;
    // The dataset autotest loads unposed captures through the ordinary import path.
    [Inject] private ImageImportService _importService { get; set; } = default!;
    [Inject] private GameUIService _gameUI { get; set; } = default!;
    [Inject] private SpawnJSRuntime _js { get; set; } = default!;
    [Inject] private VideoFrameExtractor _videoExtractor { get; set; } = default!;
    [Inject] private GpuDepthColorizer _depthColorizer { get; set; } = default!;
    // SpawnDev.ILGPU.ML — created on-demand after GPU init (not injected)

    private ElementReference _canvasRef;
    private ElementReference _containerRef;
    private InputFile? _fileInput;
    private CameraController? _cameraController;

    // Canvas sizing
    private int _canvasWidth = 960;
    private int _canvasHeight = 640;

    // Render loop
    private bool _renderLoopRunning;
    private ActionCallback<double>? _rafCallback;
    private Window? _window;
    private double _lastFrameTime;

    // Pointer lock
    private Document? _document;
    private bool _isPointerLocked;

    // XR (VR/AR)
    private WebGLXRBlit? _xrBlit;
    private bool _xrCasEnabled; // CAS sharpening in XR — off by default
    private bool _xrActive; // true while XR session is active (pauses canvas RAF)

    // GameUI root (screen-space overlay). Rebuilt per StudioState.
    private UIElement _uiRoot = new();
    private readonly HashSet<string> _prevKeysDown = new();

    // App state
    private enum StudioState { ProjectBrowser, ProjectDetail, SceneViewer, Testing }

    private StudioState _state = StudioState.ProjectBrowser;
    private List<Project>? _projects;
    private Project? _activeProject;
    private string? _statusMessage;
    private bool _pipelineBusy;
    private int _uiTrainIters = 500;
    private bool _uiTrainGeom = true;
    private string _uiDataset = "Bathroom";
    // Testing pose path: false = DAv3 cascade (product default). true = COLMAP/poses.par when
    // the dataset ships them. Bathroom has none - GT is DrJohnson/Truck/TempleRing only.
    private bool _uiUseGtPoses;
    private bool _uiInitFromCloud;

    // Thumbnail cache: key → (GPUTexture, GPUTextureView)
    private readonly Dictionary<string, (GPUTexture tex, GPUTextureView view)> _thumbnailCache = new();
    private string? _pendingThumbnailSceneId;
    private string? _pendingThumbnailProjectId;
    private int _thumbnailDelayFrames;
    /// <summary>Single-photo generates that finished: scene saved to OPFS and the viewer shown (the generate-room autotest waits for it).</summary>
    private int _singlePhotoScenesGenerated;
    private int _thumbnailHoldFrames;

    // GPU resources for UI overlay
    private GPUDevice? _device;
    private GPUQueue? _queue;
    private GPUCanvasContext? _context;
    private string _canvasFormat = "bgra8unorm";

    // Dynamic HUD labels (updated each frame)
    private UILabel? _hudSplatLabel;
    private UILabel? _hudFpsLabel;
    // Project training (TrainProjectSceneAsync): progress line + Stop button in the viewer HUD.
    private bool _trainingActive;
    private string _trainHudText = "";
    private UILabel? _hudTrainLabel;
    private UIScrollView? _projectDetailScroll; // the project page body (autotest scrolls it to capture the settings)
    private UILabel? _statusLabel;
    private UIPanel? _settingsPanel;
    private bool _showSettings;

    // Depth map visualization
    private GPUTexture? _depthMapTex;
    private GPUTextureView? _depthMapView;
    private int _depthMapW, _depthMapH;
    private bool _showDepthMap;

    protected override void OnInitialized()
    {
        _cameraController = new CameraController(_sceneManager);
        _sceneManager.OnSceneChanged += OnSceneChanged;
    }

    protected override async Task OnAfterRenderAsync(bool firstRender)
    {
        if (!firstRender) return;

        UpdateCanvasSize();
        StateHasChanged();
        await Task.Yield();

        // Attach canvas to the existing render service (for 3D scene rendering)
        await _renderService.AttachCanvasAsync(_canvasRef);

        // Get WebGPU device for UI rendering
        var webGpuAccel = _gpuService.WebGPUAccelerator;
        var nativeAccel = webGpuAccel.NativeAccelerator;
        // Same checks as the renderers: a missing device, queue or canvas context is named here, not a null deep in GameUI.
        _device = nativeAccel.NativeDevice
            ?? throw new InvalidOperationException("WebGPU native device is null");
        _queue = nativeAccel.Queue
            ?? throw new InvalidOperationException("WebGPU queue is null");

        using var canvas = _canvasRef.As<HTMLCanvasElement>();
        _context = canvas.GetContext<GPUCanvasContext>("webgpu")
            ?? throw new InvalidOperationException("the canvas gave no WebGPU context (it already holds another context type)");

        using var navigator = _js.Get<Navigator>("navigator");
        using var gpu = navigator.Gpu;
        if (gpu is not null)
            _canvasFormat = gpu.GetPreferredCanvasFormat();

        // Initialize SpawnDev.GameUI (WebGPU overlay, SDF fonts, unified input)
        _gameUI.Init(_device, _queue, _canvasFormat, _canvasRef, _canvasWidth, _canvasHeight);
        UITheme.Current = UITheme.Dark;

        // A device loss kills every GPU path, the canvas UI included: say so in HTML (Studio.razor).
        _gpuService.DeviceLostExplained += OnDeviceLost;
        if (_gpuService.DeviceLostExplanation is { } lost) OnDeviceLost(lost);

        // Load projects from OPFS and build initial UI
        _projects = await _projectService.ListProjectsAsync();
        BuildProjectBrowserUI();

        // If a scene is already loaded, switch to viewer
        if (_sceneManager.HasScene)
        {
            _state = StudioState.SceneViewer;
            _cameraController?.FitToScene();
            BuildViewerHudUI();
        }

        // Start render loop
        _window = _js.Get<Window>("window");
        _window.OnResize += OnWindowResize;

        _document = _js.Get<Document>("document");
        _document.OnPointerLockChange += OnPointerLockChange;
        _document.OnMouseMove += OnNativeMouseMove;

        StartRenderLoop();

        Console.WriteLine($"[Studio] Initialized: {_canvasWidth}×{_canvasHeight}, UI ready");

        // Optional automated gate: /studio?autotest=generate-room
        await RunAutotestIfRequestedAsync();
        // ?import=<url>: open a .spawnscene file (Studio.SceneFile.cs).
        await RunImportIfRequestedAsync();
        // ?export=latest: download the newest saved scene as a .spawnscene (harness; no UI clicks).
        await RunExportIfRequestedAsync();
    }

    /// <summary>
    /// Browser automation entry: create a project, load the Room sample, generate a scene.
    /// Triggered by query <c>?autotest=generate-room</c>. Logs <c>[Autotest] PASS</c> / <c>FAIL</c>.
    /// </summary>
    private async Task RunAutotestIfRequestedAsync()
    {
        var uri = new Uri(_nav.Uri);
        // Manual query parse — avoid Microsoft.AspNetCore.WebUtilities package dep in WASM.
        var query = uri.Query.TrimStart('?').Split('&', StringSplitOptions.RemoveEmptyEntries)
            .Select(p => p.Split('=', 2))
            .Where(p => p.Length == 2)
            .ToDictionary(p => Uri.UnescapeDataString(p[0]), p => Uri.UnescapeDataString(p[1]),
                StringComparer.OrdinalIgnoreCase);
        // Experimental options a USER can try on any Studio URL (TJ, to compare on the live site; defaults unchanged):
        // ?edgesnap=1 (single-photo depth edges snapped to colour), ?inpaint=1 (MI-GAN paints the hidden layers),
        // ?depthinit=4 (multi-photo seeds from DAv3 depth), ?exposure=1 (per-photo exposure), ?depthmodel=<id>.
        if (query.TryGetValue("edgesnap", out var uEs)) DepthToGaussianKernel.EdgeSnapEnabled = uEs is "1" or "true";
        if (query.TryGetValue("inpaint", out var uIp)) DepthToGaussianKernel.InpaintHiddenLayer = uIp is "1" or "true";
        if (query.TryGetValue("inpaintmodel", out var uIm) && uIm is "lama" or "migan") HiddenLayerInpaint.Model = uIm;
        if (query.TryGetValue("depthlossend", out var depthLossEndQ) && float.TryParse(depthLossEndQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var depthLossEndV))
            DepthLossEndFraction = Math.Clamp(depthLossEndV, 1e-4f, 1f);
        if (query.TryGetValue("depthloss", out var depthLossQ) && float.TryParse(depthLossQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var depthLossV) && depthLossV > 0f)
        {
            DepthLossOption = Math.Clamp(depthLossV, 0f, 10f);
            MultiViewGenerationService.KeepDepthTargets = true;
        }
        // &depthcarve=1: the floater carve measures against the photos' depth maps (Studio.Training DepthCarveOption);
        // &depthcheck=1 only reports the census against them. &depthcarvemargin=M, &depthcarver=R (map pixels).
        if (query.TryGetValue("depthcarve", out var dcq)) DepthCarveOption = dcq is "1" or "true";
        if (query.TryGetValue("depthcheck", out var dckq)) DepthCheckOption = dckq is "1" or "true";
        if (DepthCarveOption || DepthCheckOption) MultiViewGenerationService.KeepDepthTargets = true;
        if (query.TryGetValue("preset", out var presetQ) && !string.IsNullOrWhiteSpace(presetQ)) AutotestPreset = presetQ;
        if (query.TryGetValue("fillsetting", out var fsetQ)) AutotestFillSetting = fsetQ is "1" or "true";
        if (query.TryGetValue("depthinitmode", out var dimq)) MultiViewGenerationService.DepthFusionKeepUncontradicted = dimq == "free";
        if (query.TryGetValue("depthtargetpx", out var dtpq) && int.TryParse(dtpq, out var dtpv))
            MultiViewGenerationService.DepthTargetLongSide = Math.Clamp(dtpv, 64, 4096);
        // &freespace=X: the free-space loss against the photos' depth maps (SplatTrainerGpu.FreeSpace), weight X;
        // &freespacemargin=M, &freespacer=R.
        if (query.TryGetValue("freespace", out var fsq2) && float.TryParse(fsq2, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fsv))
        {
            FreeSpaceOption = Math.Clamp(fsv, 0f, 100f);   // 0 = off (the default is 0.3)
            FreeSpaceFromQuery = true;
            SplatTrainerGpu.FreeSpace = FreeSpaceOption > 0f;
            if (FreeSpaceOption > 0f) MultiViewGenerationService.KeepDepthTargets = true;
        }
        if (query.TryGetValue("freespacemargin", out var fsmq) && float.TryParse(fsmq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fsmv)) FreeSpaceMargin = Math.Clamp(fsmv, 0f, 0.9f);
        if (query.TryGetValue("freespacer", out var fsrq) && int.TryParse(fsrq, out var fsrv)) FreeSpaceRadius = Math.Clamp(fsrv, 0, 8);
        // &solid=X: the solid-surface term (SplatTrainerGpu.SolidSurfaceWeight; needs the free-space build and the depth maps).
        if (query.TryGetValue("solid", out var solidQ) && float.TryParse(solidQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var solidV))
        {
            SolidSurfaceOption = Math.Clamp(solidV, 0f, 100f);
            if (SolidSurfaceOption > 0f) { SplatTrainerGpu.FreeSpace = true; MultiViewGenerationService.KeepDepthTargets = true; }
        }
        // &dualopacity=1: two opacities per splat - the depth terms reach only the geometric one (SplatTrainerGpu.DualOpacity);
        // &appinit=X: alpha' at the start.
        if (query.TryGetValue("dualopacity", out var dualQ)) SplatTrainerGpu.DualOpacity = dualQ is "1" or "true";
        if (query.TryGetValue("appinit", out var appQ) && float.TryParse(appQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var appV)) SplatTrainerGpu.AppearanceOpacityInit = Math.Clamp(appV, 0.01f, 0.999f);
        if (query.TryGetValue("anisoreg", out var anisoQ))
        {
            var ap = anisoQ.Split(',');
            if (float.TryParse(ap[0], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var aw))
                NeedleRegOption = (Math.Max(0f, aw), ap.Length > 1 && float.TryParse(ap[1], System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var ar) ? Math.Max(1f, ar) : 4f);
        }
        if (query.TryGetValue("solidgeom", out var solidGQ)) SolidSurfaceOpacityOnlyOption = solidGQ is "0" or "false";
        if (query.TryGetValue("freespaceagree", out var fsAgreeQ) && fsAgreeQ is "1" or "true")
        {
            FreeSpaceAgreeOption = true;
            DepthFusionInit.KeepAgreementMaps = true;
        }
        if (query.TryGetValue("solidagree", out var solidAQ) && solidAQ is "1" or "true")
        {
            SolidSurfaceAgreeOption = true;
            DepthFusionInit.KeepAgreementMaps = true;
        }
        if (query.TryGetValue("solidagreetol", out var solidATQ) && float.TryParse(solidATQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var solidATV)) DepthFusionInit.AgreementRelTol = Math.Clamp(solidATV, 0.005f, 1f);
        if (query.TryGetValue("solidedge", out var solidXQ))
        {
            var ep = solidXQ.Split(',');
            if (ep.Length == 2 && int.TryParse(ep[0], out var er)
                && float.TryParse(ep[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var eratio))
                SolidSurfaceEdge = (Math.Clamp(er, 0, 16), Math.Max(1f, eratio));
        }
        if (query.TryGetValue("soliddetail", out var solidDQ))
        {
            var parts = solidDQ.Split(',');
            if (parts.Length == 2 && float.TryParse(parts[0], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var dlo)
                && float.TryParse(parts[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var dhi))
                SolidSurfaceDetail = (Math.Max(0f, dlo), Math.Max(0f, dhi));
        }
        if (query.TryGetValue("solidend", out var solidEQ) && float.TryParse(solidEQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var solidEV)) SolidSurfaceEnd = Math.Clamp(solidEV, 0f, 1f);
        if (query.TryGetValue("solidmargin", out var solidMQ) && float.TryParse(solidMQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var solidMV)) SolidSurfaceMargin = Math.Clamp(solidMV, 0f, 4f);
        // &freespacecover=1: the free-space push scaled by the opacity behind the splats in front (SplatTrainerGpu.FreeSpaceCover).
        if (query.TryGetValue("freespacefar", out var fsfq) && float.TryParse(fsfq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fsfv))
            FreeSpaceFarOption = Math.Max(0f, fsfv);
        if (query.TryGetValue("freespacecover", out var fscq)) FreeSpaceCover = fscq is "1" or "true";
        if (query.TryGetValue("depthcarvemargin", out var dcmq) && float.TryParse(dcmq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var dcmv)) DepthCarveMargin = Math.Clamp(dcmv, 0f, 0.9f);
        if (query.TryGetValue("depthcarver", out var dcrq) && int.TryParse(dcrq, out var dcrv)) DepthCarveRadius = Math.Clamp(dcrv, 0, 8);
        if (query.TryGetValue("inpaintreach", out var uIr) && float.TryParse(uIr, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var uIrv)) OcclusionFill.InpaintMaskReach = Math.Clamp(uIrv, 1f, 4f);
        if (query.TryGetValue("depthinit", out var uDi) && int.TryParse(uDi, out var uDiv)) _multiViewService.DepthFusionInitStride = Math.Max(0, uDiv);
        if (query.TryGetValue("exposure", out var uEx)) { ExposureOption = uEx is not ("0" or "false"); ExposureGainsOnlyOption = uEx is not ("1" or "true" or "affine"); ExposureAutoOption = uEx == "auto"; }
        if (query.TryGetValue("depthmodel", out var uDm) && !string.IsNullOrWhiteSpace(uDm)) DepthModelOverride = uDm;
        if (!query.TryGetValue("autotest", out var mode))
            return;

        // Any autotest mode (the dataset AND project paths): &llffhold=N holds out every Nth photo by image index;
        // &blocks=CxR trains in C columns by R rows of blocks (Studio.Partition). Parsed in the dataset branch only,
        // the project path silently ran a single, unscored run (2026-10-05).
        if (query.TryGetValue("llffhold", out var lhq) && int.TryParse(lhq, out var lhv)) LlffHold = Math.Max(0, lhv);
        if (query.TryGetValue("holdname", out var holdNameQ)) HoldName = holdNameQ ?? "";
        if (query.TryGetValue("blocks", out var blq))
        {
            var bp = blq.Split('x', 'X');
            if (bp.Length == 2 && int.TryParse(bp[0], out var bc) && int.TryParse(bp[1], out var br) && bc >= 1 && br >= 1)
                TrainingBlocks = (Math.Min(bc, 8), Math.Min(br, 8));
        }
        // &absgrad=0: densify on the reference signed sum at its 2e-4 bar instead of AbsGS (the default, 6e-4).
        // &densifygrad sets the bar either way.
        // &superres=off|auto|on: override the project's super-resolution setting (Studio.SuperRes).
        if (query.TryGetValue("superres", out var superResQ))
            SuperResOverride = superResQ switch { "off" or "0" => SuperResolutionMode.Off, "on" or "1" => SuperResolutionMode.On, _ => SuperResolutionMode.Auto };
        // &occfill=0: no hidden background layer behind a single photo's depth edges (DepthToGaussianKernel.OcclusionFillEnabled).
        if (query.TryGetValue("occfill", out var ofq)) DepthToGaussianKernel.OcclusionFillEnabled = ofq is not ("0" or "false");
        // &rigcomplete=0 (harness A/B): leave a 360 frame's unplaced views unplaced, as before RigCompletion (8d8eb32).
        if (query.TryGetValue("rigcomplete", out var rcq)) MultiViewGenerationService.RigCompletionEnabled = rcq is not ("0" or "false");
        // &mcmc=1: MCMC density (Studio.Training McmcOption) instead of clone/split/prune.
        if (query.TryGetValue("mcmc", out var mcq)) McmcOption = mcq is "1" or "true";
        // &videoframetimes=1 (diagnostic): log the frame the browser really shows for each extracted video slot (VideoFrameExtractor).
        if (query.TryGetValue("videoframetimes", out var vftq)) VideoFrameExtractor.LogDisplayedFrameTimes = vftq is "1" or "true";
        // &pixelmask=1: the target's alpha weights the loss (SplatTrainerGpu.PixelMask) - masked pixels supervise nothing.
        if (query.TryGetValue("pixelmask", out var pmq)) SplatTrainerGpu.PixelMask = pmq is "1" or "true";
        // &personmask=1 (&personbar=X): people in 360 views (the operator, passers-by) supervise nothing - D-FINE boxes -> SAM 2 (PersonMasks).
        if (query.TryGetValue("personmask", out var psq) && psq is "1" or "true") { PersonMasks.Enabled = true; SplatTrainerGpu.PixelMask = true; }
        if (query.TryGetValue("personbar", out var pbq) && float.TryParse(pbq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var pbv)) PersonMasks.DetectBar = Math.Clamp(pbv, 0.05f, 0.95f);
        if (query.TryGetValue("personminarea", out var pmaq) && float.TryParse(pmaq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var pmav)) PersonBoxFilter.MinAreaFraction = Math.Clamp(pmav, 0f, 1f);
        // &nadirmask=D: 360 views' pixels within D degrees of straight down supervise nothing (NadirMask; the operator / tripod under the camera).
        if (query.TryGetValue("nadirmask", out var nmq) && float.TryParse(nmq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var nmd)) SplatTrainerGpu.NadirMaskDeg = Math.Clamp(nmd, 0f, 89f);
        // &tbwd=1: the transposed (per-splat) raster backward (SplatTrainerGpu.Transposed; Plans/transposed-backward.md).
        if (query.TryGetValue("tbwd", out var tbq)) SplatTrainerGpu.TransposedBackward = tbq is "1" or "true";
        // &mvdensify=K (&mvthresh=X, &mvmin=N): FastGS multi-view consistent densification (Studio.Training MultiViewDensifyViews).
        if (query.TryGetValue("mvdensify", out var mvdq) && int.TryParse(mvdq, out var mvk)) MultiViewDensifyViews = Math.Max(0, mvk);
        if (query.TryGetValue("mvthresh", out var mvtq) && float.TryParse(mvtq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var mvt)) MultiViewDensifyThreshold = mvt;
        if (query.TryGetValue("mvmin", out var mvmq) && int.TryParse(mvmq, out var mvm)) MultiViewDensifyMinAvg = Math.Max(0, mvm);
        if (query.TryGetValue("absgrad", out var agq))
        {
            AbsGradOption = agq is not ("0" or "false");
            if (!query.ContainsKey("densifygrad"))
                SplatDensityControl.GradientThreshold = AbsGradOption ? SplatDensityControl.DefaultGradientThreshold : 2e-4f;
        }
        // &densifygrad=X: the densify bar (SplatDensityControl.GradientThreshold; AbsGS default 6e-4). Global (was dataset-only,
        // 2026-10-11: the project path ignored it, so a user-path test of a lower bar trained the default).
        if (query.TryGetValue("densifygrad", out var dgq) && float.TryParse(dgq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var dgf))
        {
            SplatDensityControl.GradientThreshold = dgf;
            DensifyBarFromQuery = true;
        }
        // &mipfilter=F: the Mip-Splatting 3D filter as a per-splat scale floor while training (0.2 = the paper's; 0 = off).
        // Global (was dataset-only), so the user path can be measured with it too.
        if (query.TryGetValue("mipfilter", out var mfq) && float.TryParse(mfq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var mfv))
            SplatTrainerGpu.MipFilter = Math.Max(0f, mfv);
        // Random training background (SplatTrainerGpu.RandomBackground; the reference's --random_background), so surfaces
        // the photos saw must be opaque to match them. DEFAULT (2026-10-08): zero-mean at half width, [-0.25, 0.25].
        // &randombg=0 trains over black; =1 the reference's [0, 1] at full width (r0/q0); =2 zero-mean (width from
        // &randombgamp, default 0.5; u0/u1 were =2&randombgamp=1).
        if (query.TryGetValue("randombg", out var rbgq))
        {
            SplatTrainerGpu.RandomBackground = rbgq is not ("0" or "false");
            SplatTrainerGpu.ZeroMeanBackground = rbgq != "1";
            if (rbgq == "1") SplatTrainerGpu.BackgroundAmplitude = 1f;
        }
        // &fillunseen=1: after training, paint what no photo saw around the capture position (Studio.Fill, opt-in).
        if (query.TryGetValue("fillunseen", out var fuq)) { FillUnseenOption = fuq is "1" or "true"; FillUnseenFromQuery = true; }
        if (query.TryGetValue("filloverlap", out var fovq) && float.TryParse(fovq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fovv)) UnseenFill.DiskOverlap = Math.Clamp(fovv, 0.5f, 3f);
        if (query.TryGetValue("fillknown", out var fknq) && float.TryParse(fknq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fknv)) UnseenFill.KnownCoverage = Math.Clamp(fknv, 0.05f, 0.99f);
        if (query.TryGetValue("filldump", out var fdmq)) FillDumpOption = fdmq is "1" or "true";
        // &exportcolmap=1 (harness): after Generate, our SfM as COLMAP text for a reference trainer (Studio.ColmapExport).
        if (query.TryGetValue("exportcolmap", out var ecq)) ExportColmapOption = ecq is "1" or "true";
        if (query.TryGetValue("dumpheld", out var dhq)) DumpHeldOption = dhq is "1" or "true";
        if (query.TryGetValue("depthdump", out var depthDumpQ) && int.TryParse(depthDumpQ, out var depthDumpV)) DepthDumpOption = Math.Max(0, depthDumpV);
        if (query.TryGetValue("splatstats", out var splatStatsQ)) SplatStatsOption = splatStatsQ is "1" or "true";
        // &maxscale=F: the splat size cap, F x the rig radius (default 0.1, Studio.Training.MaxScaleFraction). Every mode:
        // the parity ablation needs it on the project / sample path (Hamamni's blurred vault, 2026-10-08).
        if (query.TryGetValue("maxscale", out var msq) && float.TryParse(msq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var msf))
            MaxScaleFraction = msf;
        // &opacitylr=X: the training opacity learning rate (logit; default 0.025, gsplat 0.05) - parity, every mode.
        if (query.TryGetValue("opacitylr", out var opLrQ) && float.TryParse(opLrQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var opLrV))
            TrainOpacityLr = Math.Max(0f, opLrV);
        // &opacitycap=0: the opacity reset keeps its schedule but does not cap opacity (gsplat 1.5.3 never resets).
        if (query.TryGetValue("opacitycap", out var opCapQ)) OpacityResetCaps = opCapQ is not ("0" or "false");
        // &projectrefine=0: no camera refinement in the project path (parity ablation; it is on for the user's scenes).
        if (query.TryGetValue("projectrefine", out var projRefQ)) ProjectRefinePoses = projRefQ is not ("0" or "false");
        // &poslrsteps=N: steps the position-lr decay (100x) is measured against (default 30,000 = 3DGS's
        // position_lr_max_steps; gsplat's 7K-end run decays over its own 7,000). Parity 2026-10-09: we underfit the
        // TRAINING views (Train supervised 20.09 vs gsplat's held-out 20.42) and a 7K run ends at 0.34x the start rate.
        if (query.TryGetValue("poslrsteps", out var plsq) && int.TryParse(plsq, out var plsv) && plsv > 0)
            PositionLrMaxSteps = plsv;
        // &scalelr=X / &scalelrend=Y / &shramp=0: Brush's schedule pieces (Studio.Training ScaleLrStart / ScaleLrEnd / ShDegreeRamp).
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        if (query.TryGetValue("scalelr", out var slq) && float.TryParse(slq, System.Globalization.NumberStyles.Float, inv, out var slv) && slv > 0f)
            ScaleLrStart = slv;
        if (query.TryGetValue("scalelrend", out var sleq) && float.TryParse(sleq, System.Globalization.NumberStyles.Float, inv, out var slev))
            ScaleLrEnd = Math.Max(0f, slev);
        if (query.TryGetValue("shramp", out var shrq)) ShDegreeRamp = shrq is not ("0" or "false");
        // &shelllog=1: far-shell growth at every densify, by densify vs between (Studio.Training ShellLogOption).
        if (query.TryGetValue("shelllog", out var shellLogQ)) ShellLogOption = shellLogQ is "1" or "true";
        // &relocate=1: with &growth=brush, pruned splats are relocated onto survivors drawn by opacity (Studio.Training RelocateOption).
        if (query.TryGetValue("relocate", out var relocateQ)) RelocateOption = relocateQ is "1" or "true";
        // &growmax=1: densify on the max over views of the screen gradient (SplatTrainerGpu.MaxViewGrad, Brush).
        if (query.TryGetValue("growmax", out var growMaxQ)) SplatTrainerGpu.MaxViewGrad = growMaxQ is "1" or "true";
        // &fargrow=R: no clone / split past R camera spreads (Studio.Training FarGrowSpreads).
        if (query.TryGetValue("fargrow", out var farGrowQ) && float.TryParse(farGrowQ,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var farGrow))
            FarGrowSpreads = farGrow;
        // &farprune=R: prune splats past R camera spreads at each densify (Studio.Training FarPruneSpreads).
        if (query.TryGetValue("farprune", out var farPruneQ) && float.TryParse(farPruneQ,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var farPrune))
            FarPruneSpreads = farPrune;
        // &shq8sim=1: the viewer rounds SH bands to 8 bits (GpuGaussianRenderer.ShQuantizeSimulate) - fidelity check.
        if (query.TryGetValue("shq8sim", out var shq8Q)) GpuGaussianRenderer.ShQuantizeSimulate = shq8Q is "1" or "true";
        // &shq8=0: the viewer keeps SH bands f32 (default: 8-bit codes, GpuGaussianRenderer.ShCompact).
        if (query.TryGetValue("shq8", out var shq8C)) GpuGaussianRenderer.ShCompact = shq8C is "1" or "true";
        // &rowq=0: the viewer keeps f32 source rows (default: compact, GpuGaussianRenderer.RowCompact).
        if (query.TryGetValue("rowq", out var shq8Cr)) GpuGaussianRenderer.RowCompact = shq8Cr is "1" or "true";
        if (query.TryGetValue("shq8cycles", out var shq8Cn) && int.TryParse(shq8Cn, out var shq8Ck)) GpuGaussianRenderer.ShCompactCycles = shq8Ck;
        // &skymap=1: a learned sky map behind the splats (SplatTrainerGpu.SkyMap); &skylr=X its Adam lr.
        if (query.TryGetValue("skymap", out var skyMapQ)) SplatTrainerGpu.SkyMap = skyMapQ is "1" or "true";
        if (query.TryGetValue("skylr", out var skyLrQ) && float.TryParse(skyLrQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var skyLr))
            SplatTrainerGpu.SkyLr = skyLr;
        // &shmax=N: cap the trained SH degree (Studio.Training ShMaxDegree).
        if (query.TryGetValue("shmax", out var shMaxQ) && int.TryParse(shMaxQ, out var shMax)) ShMaxDegree = Math.Clamp(shMax, 0, 3);
        // &videoframes=N: frames taken from a picked video (Studio.Projects VideoFrameCount; default 120).
        if (query.TryGetValue("videoframes", out var vfq) && int.TryParse(vfq, out var vfn)) { VideoFrameCount = Math.Max(2, vfn); VideoFrameCountGiven = true; }
        // &growth=brush: Brush v0.3.0 growth (SplatDensityControl.BrushGrowth; pair with DENSIFYFRAC / &densifyfrac).
        if (query.TryGetValue("growth", out var grq)) SplatDensityControl.BrushGrowth = grq == "brush";
        // &initscale=X: initial splat size multiplier (SparsePointCloudInit.ScaleMultiplier).
        if (query.TryGetValue("initscale", out var isq) && float.TryParse(isq, System.Globalization.NumberStyles.Float, inv, out var isv) && isv > 0f)
            SparsePointCloudInit.ScaleMultiplier = isv;
        // &blobpick=1: pick the splats painting badly-scored held-out views (Studio.BlobPick).
        if (query.TryGetValue("blobpick", out var bpq)) BlobPickOption = bpq is "1" or "true";
        // &blobpickviews=a,b: the held-out views (photo stems) blobpick examines, on a 12x8 grid.
        if (query.TryGetValue("blobpickviews", out var bpvq))
            BlobPickViews = bpvq.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        // &minviews=N: remove splats in frame of fewer than N supervised photos at every carve (Studio.CameraBubble).
        if (query.TryGetValue("minviews", out var mvq) && int.TryParse(mvq, out var mvi)) MinViewsSupport = Math.Max(0, mvi);
        // &camerabubble=X: remove splats within X camera-spreads of a supervised camera at every carve (Studio.CameraBubble).
        if (query.TryGetValue("camerabubble", out var cbq) && float.TryParse(cbq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var cbv))
            CameraBubbleSpread = Math.Max(0f, cbv);
        // &revisedopacity=1: clone / split opacities 1 - sqrt(1 - a) (SplatDensityControl.RevisedOpacity).
        if (query.TryGetValue("revisedopacity", out var revOpQ)) SplatDensityControl.RevisedOpacity = revOpQ is "1" or "true";
        // &densifyprobe=1: score 3 views before/after every densify apply (Studio.Training DensifyProbeOption).
        if (query.TryGetValue("densifyprobe", out var densifyProbeQ)) DensifyProbeOption = densifyProbeQ is "1" or "true";
        // &cputimes=1: CPU encode ms per training step vs loop wall ms (Studio.Training CpuTimesOption).
        if (query.TryGetValue("cputimes", out var cpuTimesQ)) CpuTimesOption = cpuTimesQ is "1" or "true";
        // &gputimes=1: GPU timestamps per training pass (SplatTrainerGpu.GpuTimes).
        if (query.TryGetValue("gputimes", out var gpuTimesQ)) SplatTrainerGpu.GpuTimes = gpuTimesQ is "1" or "true";
        // &bgcache=1: reuse bind groups across dispatches (SplatTrainerGpu.CacheBindGroups).
        if (query.TryGetValue("bgcache", out var bgcq)) SplatTrainerGpu.CacheBindGroups = bgcq is "1" or "true";
        // &deferkeys=0: read the key count back every training step again (SplatTrainerGpu.DeferKeyCount, default on).
        if (query.TryGetValue("deferkeys", out var dkq)) SplatTrainerGpu.DeferKeyCount = dkq is "1" or "true";
        // &tighttiles=1: opacity-aware per-axis tile footprints in emit_keys (SplatTrainerGpu.TightTiles).
        if (query.TryGetValue("tighttiles", out var ttq)) SplatTrainerGpu.TightTiles = ttq is "1" or "true";
        // &fusescatter=1: fold the scatter pass into the subgroup backward (SplatTrainerGpu.FuseScatter).
        if (query.TryGetValue("fusescatter", out var fsq)) SplatTrainerGpu.FuseScatter = fsq is "1" or "true";
        // &subgroups=1: the backward pass's tile reduction by subgroup operations (SplatTrainerGpu.UseSubgroupBackward).
        if (query.TryGetValue("subgroups", out var subgQ)) SplatTrainerGpu.UseSubgroupBackward = subgQ is "1" or "true";
        // &nearplane=X: the trainer's near-plane cull in scene units (default 0.2; SplatTrainerGpu.NearPlane).
        if (query.TryGetValue("nearplane", out var npq) && float.TryParse(npq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var npv) && npv > 0f)
            SplatTrainerGpu.NearPlane = npv;
        // &randombgamp=A: the random background's width scale (default 0.5).
        if (query.TryGetValue("randombgamp", out var rbaq) && float.TryParse(rbaq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var rbav))
            SplatTrainerGpu.BackgroundAmplitude = Math.Max(0f, rbav);
        // &carve=S / &carvemargin=M: remove splats with share S of their weight in front of the photos' surfaces after
        // training (Studio.Training FloaterCensusAsync); the census itself is always reported.
        if (query.TryGetValue("carve", out var cvq) && float.TryParse(cvq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var cvv))
            CarveFloaterShare = Math.Clamp(cvv, 0f, 1f);
        if (query.TryGetValue("carvemargin", out var carveMarginQ) && float.TryParse(carveMarginQ,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var cmv))
            CarveFrontMargin = Math.Clamp(cmv, 0f, 0.9f);
        if (query.TryGetValue("carveevery", out var ceq) && int.TryParse(ceq, out var cei)) CarveEveryIters = Math.Max(0, cei);
        if (query.TryGetValue("carveunseen", out var cuq)) CarveUnseen = cuq is "1" or "true";
        // &depthinit=N: seed splats from the photos' DAv3 depth where two views agree, every N pixels (DepthFusionInit).
        if (query.TryGetValue("depthinit", out var depthInitQ) && int.TryParse(depthInitQ, out var depthInitV))
            _multiViewService.DepthFusionInitStride = Math.Max(0, depthInitV);
        if (query.TryGetValue("depthtol", out var dtq) && float.TryParse(dtq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var dtv))
            _multiViewService.DepthFusionRelTol = Math.Clamp(dtv, 0.001f, 0.5f);
        // &edgesnap=1: single-photo depth edges snapped to the photo's colour edges (DepthEdgeSnap).
        if (query.TryGetValue("edgesnap", out var esq)) DepthToGaussianKernel.EdgeSnapEnabled = esq is "1" or "true";
        if (query.TryGetValue("cellstretch", out var cellStretchQ) && float.TryParse(cellStretchQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var cellStretchV)) DepthToGaussianKernel.MaxCellStretch = Math.Max(1f, cellStretchV);
        if (query.TryGetValue("snapr", out var snapRq) && int.TryParse(snapRq, out var snapRv)) DepthEdgeSnap.GridRadius = snapRv;
        if (query.TryGetValue("snapstep", out var ssq2) && float.TryParse(ssq2, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var ssv2)) DepthEdgeSnap.StepScale = ssv2;
        if (query.TryGetValue("snapmid", out var snapMidQ) && float.TryParse(snapMidQ, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var snapMidV)) DepthEdgeSnap.MaxMidFraction = Math.Clamp(snapMidV, 0.05f, 1f);
        if (query.TryGetValue("depthmodel", out var dmq) && !string.IsNullOrWhiteSpace(dmq))
        {
            DepthModelOverride = dmq;
            if (DepthEstimationService.AvailableModels.Any(m => m.Id == dmq)) MultiViewGenerationService.MultiViewDepthModelId = dmq;
        }
        if (query.TryGetValue("inpaint", out var ipq)) DepthToGaussianKernel.InpaintHiddenLayer = ipq is "1" or "true";
        // &exposure=1: per-photo exposure compensation (Studio.Training.ExposureOption).
        if (query.TryGetValue("exposure", out var exq)) { ExposureOption = exq is not ("0" or "false"); ExposureGainsOnlyOption = exq is not ("1" or "true" or "affine"); ExposureAutoOption = exq == "auto"; }
        if (query.TryGetValue("carveunseenpx", out var cupq) && float.TryParse(cupq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var cupv))
            CarveUnseenMinWeight = Math.Max(0f, cupv);
        // &pick=view@x,y;...: explain wander pixels - the splats painting them, with their census (Studio.Wander).
        if (query.TryGetValue("pick", out var pickQ)) ParseWanderPicks(pickQ);
        // &pixelgs=G: Pixel-GS depth scaling of the densification gradient (G = gamma, 0.37 in the paper; 0 = off).
        if (query.TryGetValue("pixelgs", out var pgq) && float.TryParse(pgq,
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var pgv))
            SplatTrainerGpu.PixelGsDepthGamma = Math.Max(0f, pgv);
        // &streamed=1: a partitioned run is saved as a streamed scene (Studio.Partition) even when it would fit merged.
        if (query.TryGetValue("streamed", out var stq)) StreamedPartitionOption = stq is "1" or "true";
        // &gpumem=N: this run's training GPU memory budget in GB (the Settings choice; not saved - a fresh harness
        // profile would otherwise always train at Auto).
        if (query.TryGetValue("gpumem", out var gmq) && int.TryParse(gmq, out var gmi) && GpuMemoryBudget.ChoicesGB.Contains(gmi))
            _gpuMemoryGB = gmi;
        if (query.TryGetValue("lodtau", out var ltq) && float.TryParse(ltq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var ltv))
            LodTauOption = Math.Max(0f, ltv);
        if (query.TryGetValue("lodbudget", out var lbq) && int.TryParse(lbq, out var lbv))
            LodBudgetOption = Math.Max(0, lbv);
        if (query.TryGetValue("frozendiag", out var fdq)) DiagnoseFrozenDensify = fdq is "1" or "true";
        if (query.TryGetValue("coarse", out var crq) && float.TryParse(crq, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var crv))
            PartitionCoarseFraction = Math.Clamp(crv, 0f, 0.9f);

        // &xralpha=1: AR passthrough even when the session reports an opaque blend mode (the emulator has no
        // camera feed and reports opaque), to exercise the transparent path.
        if (query.TryGetValue("xralpha", out var xrAlphaQ))
            _xrForceAlpha = xrAlphaQ is "1" or "true";
        // &xrclear=1: XR eye views clear to magenta (an empty view vs a broken copy).
        if (query.TryGetValue("xrclear", out var xrClearQ))
            GpuGaussianRenderer.XRDebugClear = xrClearQ is "1" or "true";
        // &bg=r,g,b (harness, 0..1, every autotest mode): the viewer's clear colour. A bright one shows where splats do
        // not cover a pixel (the scene is trained over black, so a hole and a dark surface look the same on the default).
        if (query.TryGetValue("bg", out var bgq))
        {
            var bgv = bgq.Split(',').Select(t => double.Parse(t, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            if (bgv.Length == 3) _gpuRenderer.BackgroundColor = (bgv[0], bgv[1], bgv[2]);
            Console.WriteLine($"[Autotest] viewer background {_gpuRenderer.BackgroundColor}");
        }
        // &resize=native|letterbox - A/B the depth preprocessing on one build.
        if (query.TryGetValue("resize", out var resize))
        {
            DepthEstimationService.ResizeMode = resize.ToLowerInvariant() switch
            {
                "native" or "nativeaspect" => SpawnDev.ILGPU.ML.Pipelines.DepthResizeMode.NativeAspect,
                "letterbox" => SpawnDev.ILGPU.ML.Pipelines.DepthResizeMode.Letterbox,
                _ => throw new ArgumentException($"resize={resize}: expected native or letterbox"),
            };
        }
        Console.WriteLine($"[Autotest] depth resize mode {DepthEstimationService.ResizeMode}");

        if (mode == "textlab")
        {
            await RunTextLabAsync();
            return;
        }

        if (mode == "aotprobe")
        {
            if (!_gpuService.IsInitialized) await _gpuService.InitializeAsync();
            await RunAotProbeAsync(query.TryGetValue("probe", out var prq) && int.TryParse(prq, out var pri) ? pri : 0);
            return;
        }

        if (mode == "trainer-gate")
        {
            // &sortref=1: also time the ILGPU.Algorithms RadixSortPairs the WGSL sort replaced (interpreted builds only).
            _gateSortReference = query.TryGetValue("sortref", out var sortref) && sortref == "1";
            await RunTrainerGateAsync();
            return;
        }

        if (mode == "dav3-pose")
        {
            // How good ARE the recovered cameras, measured against poses we know?
            int poseN = query.TryGetValue("n", out var pn) && int.TryParse(pn, out var pni) ? pni : 6;
            int posePatches = query.TryGetValue("patches", out var pq) && int.TryParse(pq, out var pqi)
                ? pqi : DepthEstimationService.SafeMultiViewPatches;
            query.TryGetValue("dataset", out var poseDataset);
            int[]? poseViews = query.TryGetValue("views", out var pv)
                ? pv.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray()
                : null;
            await RunDav3PoseGateAsync(poseN, posePatches, poseDataset ?? "TempleRing", poseViews);
            return;
        }

        if (mode == "novel-view")
        {
            query.TryGetValue("view", out var viewName);
            // ?onlyview=N restricts the dense unproject to a single view (diagnostic).
            int onlyView = query.TryGetValue("onlyview", out var ov) && int.TryParse(ov, out var ovi) ? ovi : -1;
            bool globalScale = query.TryGetValue("globalscale", out var gs) && gs is "1" or "true";
            // ?train=N runs N photometric optimisation steps before the first pose is parked.
            int trainIters = query.TryGetValue("train", out var tr) && int.TryParse(tr, out var tri) ? tri : 0;
            // ?upright=1 stands each source photograph up before depth inference.
            bool upright = query.TryGetValue("upright", out var ur) && ur is "1" or "true";
            // ?geom=1 also optimises position, scale and rotation, not just colour and opacity.
            bool geom = query.TryGetValue("geom", out var gm) && gm is "1" or "true";
            // ?patches=N binds a square NxN ViT patch grid for depth. 37 = the familiar 518.
            int nvPatches = query.TryGetValue("patches", out var np) && int.TryParse(np, out var npi)
                ? npi : DepthEstimationService.SafeMultiViewPatches;
            await RunNovelViewAutotestAsync(
                viewName ?? "templeR0016", onlyView, globalScale, trainIters, upright, geom, nvPatches);
        }
        else if (mode == "depthmap")
        {
            // Dump one depth map for visual comparison at a chosen patch budget.
            string img = query.TryGetValue("img", out var im) ? im : "samples/living-room-hd-2.jpg";
            int dmPatches = query.TryGetValue("patches", out var dp) && int.TryParse(dp, out var dpi)
                ? dpi : 37;
            bool disp = query.TryGetValue("disparity", out var ds) && ds is "1" or "true";
            await RunDepthMapAutotestAsync(img, dmPatches, disp);
        }
        else if (mode == "inpaint-parity")
        {
            await RunInpaintParityAsync();
        }
        else if (mode == "kornia-parity")
        {
            // The learned matcher's graphs on WebGPU vs onnxruntime (Studio.KorniaParity.cs).
            await RunKorniaParityAsync();
        }
        else if (mode == "samples")
        {
            // The catalog's "try a sample" path: &name=<folder> into a new project, as the button does (Studio.Projects).
            // &generate=N: then train it (N iterations) and capture the result - the live site's end-to-end training check.
            await RunSampleAutotestAsync(query.TryGetValue("name", out var sn) ? sn : "kitchen",
                query.TryGetValue("generate", out var sgq) && int.TryParse(sgq, out var sgi) ? sgi : 0);
        }
        else if (mode == "project")
        {
            // The USER path: a project from a dataset's photos, Generate (train + save), reopen. See Studio.ProjectAutotest.cs.
            string pname = query.TryGetValue("name", out var pn2) ? pn2 : "TruckFull";
            int piters = query.TryGetValue("train", out var pt2) && int.TryParse(pt2, out var pti2) ? pti2 : 1000;
            int pcount = query.TryGetValue("count", out var pc2) && int.TryParse(pc2, out var pci2) ? pci2 : 24;
            int pstride = query.TryGetValue("stride", out var ps2) && int.TryParse(ps2, out var psi2) ? psi2 : 1;
            int pmax = query.TryGetValue("maxsplats", out var pm2) && int.TryParse(pm2, out var pmi2) ? pmi2 : ReconstructionPresets.DeviceMaxSplats;
            int pres = query.TryGetValue("trainres", out var pr2) && int.TryParse(pr2, out var pri2) ? pri2 : 1024;
            bool ppage = query.TryGetValue("pageonly", out var pp2) && pp2 is "1" or "true";
            // &importmax=N: longest edge photos are decoded at (0 = full size - the red check for the managed-heap
            // blow-up TJ hit on gh-pages with 35 Bathroom photos; default 1024).
            if (query.TryGetValue("importmax", out var imq) && int.TryParse(imq, out var imv))
                ImageImportService.MaxImportDimension = Math.Max(0, imv);
            await RunProjectAutotestAsync(pname, piters, pcount, pstride, pmax, pres, ppage);
        }
        else if (mode == "dataset")
        {
            // The unposed path: a real capture with no calibration file.
            string name = query.TryGetValue("name", out var dn) ? dn : "Bathroom";
            int iters = query.TryGetValue("train", out var dt) && int.TryParse(dt, out var dti) ? dti : 0;
            bool dgeom = query.TryGetValue("geom", out var dg) && dg is "1" or "true";
            int maxDim = query.TryGetValue("maxdim", out var md) && int.TryParse(md, out var mdi) ? mdi : 720;
            // ?poses=dav3 keeps depth and cameras in one frame (product default after
            // DrJohnson 2026-09-23). ?poses=sfm / auto remain for A/B.
            string poses = query.TryGetValue("poses", out var pp) ? pp : "dav3";
            // ?patches=N binds a square NxN ViT patch grid. 37 = the familiar 518. Same
            // meaning as the novel-view harness; it used to mean a TOTAL here, which made
            // PATCHES=64 bind a 7x9 grid.
            int patches = query.TryGetValue("patches", out var pb) && int.TryParse(pb, out var pbi)
                ? pbi : DepthEstimationService.SafeMultiViewPatches;
            // ?anchors=N views shared by every chunked pass. Three is the minimum that determines
            // a similarity, but a minimal sample always fits itself, so four is the fewest that
            // can DETECT a bad anchor and five the fewest that can identify which.
            if (query.TryGetValue("anchors", out var an) && int.TryParse(an, out var ani))
                _multiViewService.ChunkAnchorCount = ani;
            // &ba=0 skips bundle adjustment; &baiters=N sets LM iterations per round.
            if (query.TryGetValue("ba", out var bav))
                _multiViewService.BundleAdjust = bav is not ("0" or "false");
            if (query.TryGetValue("baiters", out var bai) && int.TryParse(bai, out var baii))
                _multiViewService.BundleAdjustIterations = baii;
            // &gtintrinsics=1 (dataset runs, diagnosis): BA holds the COLMAP intrinsics fixed.
            if (query.TryGetValue("gtintrinsics", out var gtiq))
                DiagnoseWithGroundTruthIntrinsics = gtiq is "1" or "true";
            // &bagtinit=1 (dataset runs, diagnosis): BA starts from the COLMAP poses.
            // 1 = full GT poses, 2 = GT rotations only, 3 = GT positions only.
            if (query.TryGetValue("bagtinit", out var bgtq))
                DiagnoseFromGroundTruthPoses = bgtq is "true" ? 1 : int.TryParse(bgtq, out var bgti) ? bgti : 0;
            // &globalinit=0: bundle adjustment starts from the depth cascade instead of the global SfM solution (the default).
            if (query.TryGetValue("globalfocal", out var gsf) && double.TryParse(gsf, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var gsfd))
                _multiViewService.GlobalSfmFocalOverride = gsfd;
            if (query.TryGetValue("globalgtrot", out var ggr))
                DiagnoseGlobalWithGroundTruthRotations = ggr is "1" or "true";
            // &denseinit=0: with the learned front end, no dense FAST/BRIEF triangulation for the initial cloud (A/B).
            if (query.TryGetValue("denseinit", out var dinq))
                _multiViewService.DenseInitFromBriefFeatures = dinq is not ("0" or "false");
            if (query.TryGetValue("densepx", out var dpq) && double.TryParse(dpq, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var dpv))
                _multiViewService.DenseReprojectionPixels = dpv;
            if (query.TryGetValue("denseangle", out var dangq) && double.TryParse(dangq, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var dangv))
                _multiViewService.DenseMinParallaxDeg = dangv;
            // &densefast=N / &densemax=N: FAST threshold and feature cap of the dense FAST/BRIEF pass (learned front end).
            if (query.TryGetValue("densefast", out var dfastq) && int.TryParse(dfastq, out var dfastv))
                _importService.DenseFastThreshold = Math.Clamp(dfastv, 1, 255);
            if (query.TryGetValue("densemax", out var dmaxq) && int.TryParse(dmaxq, out var dmaxv))
                _importService.DenseMaxFeatures = Math.Max(1, dmaxv);
            // &core=0: keep every placed camera instead of the strongly connected core; &coremin=N its link strength (shared points).
            if (query.TryGetValue("core", out var coq))
                _multiViewService.KeepStrongCore = coq is not ("0" or "false");
            // &symtrace=1: log live GPU storage through each turned-180 check.
            if (query.TryGetValue("symtrace", out var symTraceQ))
                ImageImportService.TraceTurnedMemory = symTraceQ is "1" or "true";
            // &symcheck=0: re-registration skips the turned-180 symmetric-pair check; &symratio=F its inlier ratio.
            if (query.TryGetValue("symcheck", out var symQ))
                _multiViewService.CheckSymmetricPairs = symQ is not ("0" or "false");
            if (query.TryGetValue("symratio", out var symRatioQ) && double.TryParse(symRatioQ, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var symRatio))
                _multiViewService.SymmetricInlierRatio = symRatio;
            // &resectrot=0: re-registration skips the verified-pair rotation check on resected cameras (A/B).
            if (query.TryGetValue("resectrot", out var resectRotQ))
                _multiViewService.CheckResectionRotations = resectRotQ is not ("0" or "false");
            // &coretrace=1: log each placed camera's strongest shared-point links before the core is kept.
            if (query.TryGetValue("coretrace", out var coreTraceQ))
                _multiViewService.TraceCoreLinks = coreTraceQ is "1" or "true";
            if (query.TryGetValue("coremin", out var cmq) && int.TryParse(cmq, out var cmi))
                _multiViewService.CoreSharedPoints = Math.Max(1, cmi);
            // &relpose=f: relative poses decomposed from the verification's F instead of a calibrated five-point E-RANSAC (A/B).
            if (query.TryGetValue("relpose", out var rpq))
                _multiViewService.CalibratedRelativePoses = rpq is not ("f" or "F" or "0");
            // &relposefilter=0: tracks from every verified pair, not only the rotation-consistent ones (A/B).
            if (query.TryGetValue("relposefilter", out var rpf))
                _multiViewService.FilterPairsByRotation = rpf is not ("0" or "false");
            if (query.TryGetValue("globalinit", out var gsi))
                _multiViewService.UseGlobalSfmInit = gsi is "1" or "true";
            // &pairangle=N: BA pair candidates within N degrees by cascade pose (default 45; 180 = every pair with 15+ matches).
            if (query.TryGetValue("pairangle", out var pa) && float.TryParse(pa, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var paf))
                _multiViewService.MaxPairAngleDeg = paf;
            if (query.TryGetValue("bacg", out var bacg) && int.TryParse(bacg, out var bacgi))
                _multiViewService.BundleAdjustCgIterations = bacgi;
            if (query.TryGetValue("barel", out var barel) && double.TryParse(barel, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var bareld))
                GpuBundleAdjuster.RelativeStopOverride = bareld;
            // &gpugp=0: the global init's managed positioning instead of GpuGlobalPositioner (A/B); &gptrace=1 logs its attempts.
            if (query.TryGetValue("gpugp", out var ggq))
                _multiViewService.UseGpuGlobalPositioning = ggq is not ("0" or "false");
            if (query.TryGetValue("gptrace", out var gtq) && gtq is "1" or "true")
                GpuGlobalPositioner.Trace = m => Console.WriteLine($"[GlobalPos] {m}");
            // &gpuba=0: the managed bundle adjuster instead of GpuBundleAdjuster (A/B).
            if (query.TryGetValue("gpuba", out var gbq))
                _multiViewService.UseGpuBundleAdjust = gbq is not ("0" or "false");
            // &bacapture=0: GPU BA without WebGPU dispatch capture/replay of its CG batches (A/B).
            if (query.TryGetValue("bacapture", out var bcq))
                GpuBundleAdjuster.UseDispatchCapture = bcq is not ("0" or "false");
            // &batrace=1: log every GPU BA attempt that is not accepted, and the device state behind it.
            if (query.TryGetValue("batrace", out var btq))
                GpuBundleAdjuster.TraceAttempts = btq is "1" or "true";
            // &tracecarry=1: log each densify-carry operation before it runs.
            if (query.TryGetValue("tracecarry", out var tcq))
                SplatTrainerGpu.TraceCarrySteps = tcq is "1" or "true";
            // &pooltrace=1: the ML pool's misses by rent name, per [GPU] chunk report. &pooltrace=2 adds the pool's
            // ownership trace, which logs EVERY violation as it happens - on DAv3 ~500 ALIEN-RETURN lines per pass
            // (40,709 by chunk 80 in b23), so it is opt-in separately.
            if (query.TryGetValue("pooltrace", out var ptq) && ptq is "1" or "2" or "true")
            {
                SpawnDev.ILGPU.ML.Tensors.BufferPool.TraceFreshAllocNames = true;
                SpawnDev.ILGPU.ML.Tensors.BufferPool.TracePoolOwnership = ptq == "2";
            }
            // &bufsites=1: record who allocates every WebGPU buffer; the [GPU] reports then list the top creation sites.
            if (query.TryGetValue("bufsites", out var bsq))
            {
                SpawnDev.ILGPU.WebGPU.WebGPUBufferAccounting.CaptureCreationSites = bsq is "1" or "true";
                SpawnDev.ILGPU.WebGPU.WebGPUBufferAccounting.CreationSiteDepth = 5;   // pool frames hide the real caller at 3
            }
            // &unloaddepth=1: unload the depth model before training (A/B for the densify-carry device loss).
            if (query.TryGetValue("unloaddepth", out var udq))
                _unloadDepthBeforeTraining = udq is "1" or "true";
            // Features: RaCo-ALIKED + LightGlue+ (LearnedFeatureMatcher) by default; &features=brief for FAST/BRIEF features and pair
            // matches; &lgk=1024|3072 its keypoint budget, &lgpairs=N pairs per matcher run.
            if (query.TryGetValue("features", out var ftq))
                _importService.UseLearnedFeatures = ftq is not ("brief" or "fast");
            if (query.TryGetValue("lgk", out var lgk) && int.TryParse(lgk, out var lgki))
                LearnedFeatureMatcher.KeypointBudget = lgki;
            if (query.TryGetValue("lgretrieval", out var lgr) && int.TryParse(lgr, out var lgri))
                _importService.LearnedAllPairsUpTo = Math.Max(0, lgri);
            if (query.TryGetValue("lgtopk", out var lgt) && int.TryParse(lgt, out var lgti))
                _importService.LearnedRetrievalTopK = Math.Max(1, lgti);
            if (query.TryGetValue("lgprofile", out var lgpr))
                LearnedFeatureMatcher.ProfileSecondRun = lgpr is "1" or "true";
            if (query.TryGetValue("lgpairs", out var lgp) && int.TryParse(lgp, out var lgpi))
                LearnedFeatureMatcher.PairsPerRun = Math.Max(1, lgpi);
            // &verify=cpu: verify matched pairs with the CPU estimator instead of GpuEpipolarRansac (A/B).
            if (query.TryGetValue("verify", out var vq))
                _multiViewService.GpuPairVerification = vq != "cpu";
            // &bainit=0: per-view depth-shell init even when BA produced a sparse cloud (A/B).
            // &targetmb=N: the resident training-target budget (MiB). 256 shrank Truck's 126 views to 734 px.
            // &trainprofile=1: wait after each training-step phase and log the per-phase ms (diagnostic).
            // &maxradpx=N: densify prunes splats whose 3-sigma screen radius exceeded N px (post-reset). Off by default.
            if (query.TryGetValue("maxradpx", out var mrq) && float.TryParse(mrq,
                    System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var mrv) && mrv > 0)
                SplatDensityControl.MaxScreenRadiusPx = mrv;
            // &importmax=N (any autotest): longest edge photos are decoded at for features and SfM (default 1024; 0 = full
            // size). Pose precision follows keypoint precision: bicycle at 1024 px fit BA to 1.45 px RMS where COLMAP, at
            // 4946 px, is sub-pixel - and the own-SfM run lost 5 dB held-out to the COLMAP-pose one (2026-10-04).
            if (query.TryGetValue("importmax", out var imq0) && int.TryParse(imq0, out var imv0))
                ImageImportService.MaxImportDimension = Math.Max(0, imv0);
            // &refineposes=1: photometric camera refinement while training (and test-time for held-out views);
            // &poselr=R,T: its rotation (rad) and translation (x spread) steps per update.
            if (query.TryGetValue("refineposes", out var refPq))
            {
                RefinePoses = refPq is "1" or "true";
                RefineTestPosesOnly = refPq == "2";   // control: held-out cameras only
            }
            if (query.TryGetValue("poselr", out var plq))
            {
                var poseLrParts = plq.Split(',');
                if (poseLrParts.Length == 2 && float.TryParse(poseLrParts[0], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var plr)
                    && float.TryParse(poseLrParts[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var plt))
                { PoseLrRotation = plr; PoseLrTranslation = plt; }
            }
            // &render=sorted|stochastic: draw scenes with that renderer, in any autotest mode (A/B the viewer itself).
            if (query.TryGetValue("render", out var rmq))
            {
                _gpuRenderer.RenderMode = rmq == "sorted" ? SplatRenderMode.Sorted : SplatRenderMode.Stochastic;
                Console.WriteLine($"[Autotest] render mode {_gpuRenderer.RenderMode}");
            }
            // &shdeg=N: cap the viewer's SH degree after training (the trainer-render dump uses the same).
            if (query.TryGetValue("shdeg", out var shq) && int.TryParse(shq, out var shv))
                ViewerShDegreeCap = Math.Max(0, shv);
            // &cas=N: the viewer's CAS sharpening strength 0..1 (0 = none; default 0.5).
            if (query.TryGetValue("cas", out var casq) && float.TryParse(casq,
                    System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var casv))
                _gpuRenderer.SharpeningStrength = casv;
            // &lodpx=N: the viewer's screen-space LOD cull threshold in pixels (0 = draw every splat).
            if (query.TryGetValue("lodpx", out var lpx) && float.TryParse(lpx,
                    System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var lpxv))
                _gpuRenderer.LodCullPixels = Math.Max(0f, lpxv);
            if (query.TryGetValue("trainprofile", out var tpv))
                ProfileTrainPhases = tpv is "1" or "true";
            if (query.TryGetValue("targetmb", out var tmb) && int.TryParse(tmb, out var tmbi) && tmbi > 0)
                MaxTargetStackBytes = (long)tmbi * 1024 * 1024;
            if (query.TryGetValue("badump", out var bdv))
                _multiViewService.DumpFailedResections = bdv is "1" or "true";
            if (query.TryGetValue("bainit", out var bin))
                _multiViewService.InitFromBundlePoints = bin is not ("0" or "false");
            // ?n=N views per joint forward. The default is a starting point, not a measured
            // limit; the first pass proves whatever is asked for on this device and backs off.
            if (query.TryGetValue("n", out var nn) && int.TryParse(nn, out var nni))
                DepthEstimationService.MaxMultiViewImages = nni;
            // ?outside=1 keeps splats the screening reference cannot see (default ON after
            // DrJohnson 2026-09-23: outside=false zeroed non-ref views). ?outside=0 restores the
            // object-centric screen. ?relthresh=N is how closely depths must agree.
            if (query.TryGetValue("outside", out var ov2))
                _multiViewService.KeepOutsideReferenceView = ov2 is "1" or "true";
            if (query.TryGetValue("relthresh", out var rt) && float.TryParse(rt, out var rtf))
                _multiViewService.ConsistencyRelThreshold = rtf;
            // ?budget=N splats for the initialisation. More views at a FIXED budget is sparser
            // coverage per view, not richer coverage - 34 views at 1.5M chose subsample 5 and
            // gave each view ~31k splats where a 6-view run gave ~40k each.
            if (query.TryGetValue("budget", out var bg) && int.TryParse(bg, out var bgi))
                _multiViewService.SplatBudget = bgi;
            // ?poslr=N scales the position rate (?maxscale moved to the options every mode reads).
            if (query.TryGetValue("poslr", out var pl) && float.TryParse(pl, out var plf))
                PositionLrScale = plf;
            // ?heldevery=N evaluates held-out PSNR every N cycles (0 = only at the ends).
            if (query.TryGetValue("heldevery", out var he) && int.TryParse(he, out var hei))
                HeldOutEveryCycles = hei;
            // ?densify=N runs adaptive density control every N ITERATIONS (reference: 100).
            if (query.TryGetValue("densify", out var dnq) && int.TryParse(dnq, out var dni))
                DensifyEveryIters = dni;
            // ?densifyuntil=N stops densify/opacity-reset after iteration N (Kerbl: 15000).
            if (query.TryGetValue("densifyuntil", out var duq) && int.TryParse(duq, out var dui))
                DensifyUntilIter = dui;
            // ?densifyfrac=X keeps only the top fraction of above-threshold candidates (Brush: 0.2).
            if (query.TryGetValue("densifyfrac", out var dfq) && float.TryParse(dfq,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var dff))
                SplatDensityControl.GrowthSelectFraction = dff;
            // ?densifynoop=1 runs the whole densify APPLY path (host round trip, Resize, Adam/SH
            // remap, renderer re-upload) on an EMPTY plan every period. Bisects "the apply path
            // damages the model" from "the clones/splits/prunes do".
            if (query.TryGetValue("densifynoop", out var dnoq) && dnoq == "1")
                DensifyNoOp = true;
            // ?maxdensify=N caps splat count during densify (default 450k; growhost OOM'd ~780k).
            if (query.TryGetValue("maxdensify", out var mdnq) && int.TryParse(mdnq, out var mdni))
                MaxDensifiedSplats = mdni;
            // ?opacityreset=N caps every opacity every N ITERATIONS (reference: 3000), which
            // also unlocks the size prunes - without it nothing removes a bloated splat.
            if (query.TryGetValue("opacityreset", out var orq) && int.TryParse(orq, out var ori))
                OpacityResetEveryIters = ori;
            // ?poslrdecay=N is how far the position rate falls over PositionLrMaxSteps; 1 = off.
            if (query.TryGetValue("poslrdecay", out var pdq) && float.TryParse(pdq, out var pdf))
                PositionLrDecay = pdf;
            if (query.TryGetValue("capturetwice", out var ctq)) CaptureTwice = ctq == "1";
            if (query.TryGetValue("capturesubsets", out var csq)) CaptureSubsets = csq == "1";
            // Training D-SSIM is per RGB channel (the reference); ?ssimrgb=0 computes it on luma.
            if (query.TryGetValue("ssimrgb", out var srq)) SplatTrainerGpu.SsimPerChannel = !(srq == "0" || srq == "false");
            // Geometry Adam steps splats with no gradient too (torch Adam, the reference); ?denseadam=0 skips them.
            if (query.TryGetValue("denseadam", out var daq)) SplatTrainerGpu.DenseGeometryAdam = !(daq == "0" || daq == "false");
            // The densify gradient averages over every step a splat projected on screen (the reference's radii > 0);
            // ?densifydenom=contrib averages only over the steps it received a gradient.
            if (query.TryGetValue("densifydenom", out var ddq)) SplatTrainerGpu.DensifyDenominatorFrustum = ddq != "contrib";
            // Each epoch's views train in a fresh random order (the reference); ?shuffleviews=0 = file order; ?shuffleseed=N.
            if (query.TryGetValue("shuffleviews", out var svq)) ShuffleViews = !(svq == "0" || svq == "false");
            if (query.TryGetValue("shuffleseed", out var ssq) && int.TryParse(ssq, out var ssi)) ShuffleViewsSeed = ssi;
            // ?fitone=N trains against view N alone - a ceiling on what the rasteriser and its
            // gradients can express, independent of supervision or scheduling.
            if (query.TryGetValue("fitone", out var foq) && int.TryParse(foq, out var foi))
                FitSingleViewIndex = foi;
            // ?pruneunseen=0 keeps splats no supervised view constrained (default: drop them
            // after the first cycle - measured as ~half a depth-shell scene).
            if (query.TryGetValue("pruneunseen", out var pu))
                PruneUnconstrainedAfterCycle = pu is not ("0" or "false");
            // ?skipzerograd=1 stops colour/opacity Adam stepping splats with no gradient, the
            // guard adam_geometry has always had for position. Off by default: its effect on the
            // held-out curve is the measurement.
            if (query.TryGetValue("skipzerograd", out var sz))
                SkipZeroGradientSteps = sz is "1" or "true";
            // ?gtposes=1 uses the dataset's own COLMAP poses and skips pose recovery, so the
            // optimiser can be measured without the pose error folded in.
            bool gtPoses = query.TryGetValue("gtposes", out var gp) && gp is "1" or "true";
            // ?init=points initialises from the dataset's sparse SfM cloud instead of
            // unprojecting a depth map per view - the 3DGS reference initialisation.
            bool cloudInit = query.TryGetValue("init", out var ini) && ini is "points" or "cloud";
            await RunDatasetAutotestAsync(name, iters, dgeom, maxDim, poses, patches, gtPoses, cloudInit);
            return;
        }

        if (mode != "generate-room")
            return;

        Console.WriteLine($"[Autotest] starting mode={mode}");
        try
        {
            var project = await _projectService.CreateProjectAsync($"Autotest {DateTime.UtcNow:HHmmss}");
            _projects = await _projectService.ListProjectsAsync();
            _activeProject = project;
            OnOpenProject(project);

            // &sample=<file in samples/> (harness): another sample photo instead of the Room.
            string sampleFile = query.TryGetValue("sample", out var smq) && !string.IsNullOrWhiteSpace(smq) ? smq : "room.png";
            // &sampleurl=<catalog folder> (harness): a catalog single photo, through the catalog's base (the hub).
            if (query.TryGetValue("sampleurl", out var suq) && !string.IsNullOrWhiteSpace(suq))
            {
                await EnsureSampleCatalogAsync();
                var entry = _sampleCatalog?.Samples.FirstOrDefault(sm => sm.Folder == suq && !sm.IsSet)
                    ?? throw new InvalidOperationException($"no single-photo sample '{suq}' in samples/catalog.json");
                await LoadSampleImage(suq, _sampleCatalog!.Base.TrimEnd('/') + "/" + entry.Folder + "/" + entry.Images[0]);
            }
            else
                await LoadSampleImage(Path.GetFileNameWithoutExtension(sampleFile), "samples/" + sampleFile);
            if (_activeProject.Sources.Count == 0)
                throw new InvalidOperationException("Room sample did not load");
            // &subsample=1 (harness): the High preset's one splat a pixel.
            if (query.TryGetValue("subsample", out var ssq) && int.TryParse(ssq, out var ssv) && ssv > 0)
                _activeProject.Settings.Subsample = ssv;

            // Drive the same path as the Generate Scene button (single-image).
            var generateDone = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int generatedBefore = _singlePhotoScenesGenerated;
            void OnDone()
            {
                if (_state == StudioState.SceneViewer && _sceneManager.HasScene)
                    generateDone.TrySetResult();
            }
            _sceneManager.OnSceneChanged += OnDone;
            try
            {
                OnGenerateSceneClicked();
                // Poll for success or surfaced error status (OnGenerateSceneClicked is async void).
                var pollDeadline = DateTime.UtcNow.AddMinutes(10);
                while (DateTime.UtcNow < pollDeadline)
                {
                    if (generateDone.Task.IsCompleted) break;
                    if (_statusMessage != null
                        && (_statusMessage.StartsWith("Error", StringComparison.OrdinalIgnoreCase)
                            || _statusMessage.Contains('❌')))
                        throw new InvalidOperationException(_statusMessage);
                    await Task.Delay(250);
                }
                if (!generateDone.Task.IsCompleted)
                    throw new TimeoutException("Generate did not finish within 10 minutes");
            }
            finally
            {
                _sceneManager.OnSceneChanged -= OnDone;
            }

            // generateDone fires when the scene becomes ACTIVE, before it is saved: the save (GPU readback + 78 MB to OPFS) and the
            // switch to the viewer come after it. A harness that acts on PASS (tools/_cdp_edit.js) clicked the project page while it
            // still read "Saving ... to storage" whenever the save outlasted the fixed wait below (live, 2026-11-29: the edit flow found
            // no viewer and edited nothing; the morning's run had won that race by 0.12 s). PASS now waits for the viewer and the
            // scene card's thumbnail.
            var savedDeadline = DateTime.UtcNow.AddMinutes(2);
            // The generate path counts itself done only after the save and the switch to the viewer; then the thumbnail.
            while (DateTime.UtcNow < savedDeadline && (_singlePhotoScenesGenerated == generatedBefore || _pendingThumbnailSceneId != null))
                await Task.Delay(100);
            if (_singlePhotoScenesGenerated == generatedBefore)
                throw new TimeoutException($"Generate: the scene was not saved and shown within 2 minutes (status: {_statusMessage ?? "none"})");

            // Convergence diagnostics: a still camera should accumulate samples (stochastic mode).
            for (int k = 0; k < 3; k++)
            {
                await Task.Delay(1500);
                Console.WriteLine($"[Autotest] stochastic accumulated {_gpuRenderer.StochasticAccumulatedSamples} samples, " +
                    $"velocity {_gpuRenderer.SmoothedCameraVelocity:E2}, frames {_gpuRenderer.FramesSubmitted}");
            }
            Console.WriteLine($"[Autotest] PASS — scene with {_sceneManager.ActiveScene?.Count ?? 0} splats");
            // &holeviews=1 (harness): the single-photo scene from cameras moved off the photo's, over a magenta clear
            // colour, so every hole the move opens is countable in a screenshot (tools/_cdp_edit.js SHOT_ON).
            // &scenedepth=k (harness): the viewer's Scene depth slider, set before the hole views.
            if (query.TryGetValue("scenedepth", out var sdq) && float.TryParse(sdq, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out var sdk))
                await SetSceneDepthAsync(sdk);
            // &holebg=0: keep the normal background (screenshots) instead of the measurement magenta.
            if (query.ContainsKey("holeviews")) await RunHoleViewsAsync(magenta: !(query.TryGetValue("holebg", out var hbq) && hbq == "0"));
            // &xrhook=1: expose window.__spawnsceneEnterXR(mode) so a harness can enter WebXR (tools/_cdp_xr.js). It must be
            // called from a user gesture (CDP Runtime.evaluate userGesture), which requestSession requires.
            if (query.ContainsKey("xrhook"))
            {
                _xrHook ??= new ActionCallback<string>(m => _ = EnterXRAsync(m));
                _js.Set("__spawnsceneEnterXR", _xrHook);
                Console.WriteLine("[Autotest] XR hook ready");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Autotest] FAIL: {ex}");
        }
    }

    ActionCallback<string>? _xrHook;

    string? _deviceLostText;

    void OnDeviceLost(string explanation)
    {
        _deviceLostText = explanation;
        _ = InvokeAsync(StateHasChanged);
    }

    void ReloadPage() => _nav.NavigateTo(_nav.Uri, forceLoad: true);

    public async ValueTask DisposeAsync()
    {
        _gpuService.DeviceLostExplained -= OnDeviceLost;
        _renderLoopRunning = false;
        _sceneManager.OnSceneChanged -= OnSceneChanged;

        if (_window != null)
        {
            _window.OnResize -= OnWindowResize;
            _window.Dispose();
        }
        if (_document != null)
        {
            _document.OnPointerLockChange -= OnPointerLockChange;
            _document.OnMouseMove -= OnNativeMouseMove;
            _document.Dispose();
        }

        if (_xrService.IsSessionActive)
            await _xrService.ExitSessionAsync();

        _xrBlit?.Dispose();
        _xrBlit = null;

        _gameUI.Dispose();
        _rafCallback?.Dispose();

        // Clean up thumbnail textures
        foreach (var (tex, view) in _thumbnailCache.Values)
        {
            view.Dispose();
            tex.Destroy();
            tex.Dispose();
        }
        _thumbnailCache.Clear();

        // Clean up depth map visualization
        _depthMapView?.Dispose();
        _depthMapTex?.Destroy();
        _depthMapTex?.Dispose();
        _depthMapView = null;
        _depthMapTex = null;
    }

    /// <summary>
    /// Colorize depth on the GPU and upload as a UI texture.
    /// Uses MinDepth/MaxDepth already computed on GPU — no full-map .NET readback/colorize loop.
    /// </summary>
    private async Task CaptureDepthMapAsync(DepthResult depthResult)
    {
        if (_device == null || _queue == null || depthResult.RawDepthGpu == null) return;

        _depthMapView?.Dispose(); _depthMapView = null;
        _depthMapTex?.Destroy(); _depthMapTex?.Dispose(); _depthMapTex = null;

        int w = depthResult.Width;
        int h = depthResult.Height;

        var result = await _depthColorizer.ColorizeToTextureAsync(depthResult, _device, _queue, w, h);
        if (result == null) return;

        _depthMapTex = result.Value.tex;
        _depthMapView = result.Value.view;
        _depthMapW = w;
        _depthMapH = h;
    }

    /// <summary>Plasma-like colormap kept for any remaining CPU viz callers.</summary>
    private static void DepthColormap(float t, out byte r, out byte g, out byte b)
    {
        ReadOnlySpan<float> kr = stackalloc float[] { 0.05f, 0.46f, 0.80f, 0.97f, 0.94f };
        ReadOnlySpan<float> kg = stackalloc float[] { 0.03f, 0.07f, 0.14f, 0.51f, 0.98f };
        ReadOnlySpan<float> kb = stackalloc float[] { 0.53f, 0.67f, 0.37f, 0.09f, 0.13f };
        float seg = t * 4f;
        int lo = Math.Clamp((int)seg, 0, 3);
        float s = seg - lo;
        r = (byte)((kr[lo] + s * (kr[lo + 1] - kr[lo])) * 255f);
        g = (byte)((kg[lo] + s * (kg[lo + 1] - kg[lo])) * 255f);
        b = (byte)((kb[lo] + s * (kb[lo + 1] - kb[lo])) * 255f);
    }
}
