using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// Free space (TJ 2026-10-13: "thousands of floaters in the final results and none of them show up on the depth maps"):
/// every photo's depth map says the space between the camera and its surface is empty. The loss per pixel is the opacity
/// piled up in front of that surface, 1 - T_f (T_f = transmittance after the last splat closer than (1 - margin) x the
/// photo's depth), so a faint floater gets the same push as an opaque one - unlike the depth loss
/// (SplatTrainerGpu.Depth), whose L1 on the blended MEAN inverse depth barely moves for a splat carrying 5% of a pixel.
/// <para>
/// Build-time switch <see cref="FreeSpace"/> (the backward's <c>//FREE:</c> lines, binding 17); per step the view's map
/// comes from <see cref="SetDepthTarget"/> and <see cref="FreeSpaceWeight"/> scales it (0 = off: the prep writes zeros).
/// The prep pass (SplatTrainerShaders.FreeSpacePrep) maps pixels to the map exactly as the floater census does, so the
/// census measures this loss (TrainerGate photo-depth case).
/// </para>
/// </summary>
public sealed partial class SplatTrainerGpu
{
    /// <summary>Build the backward with the free-space term (read when the pipelines are built). <c>&amp;freespace=X</c>.</summary>
    public static bool FreeSpace { get; set; } = true;

    /// <summary>The term's weight (lambda; the loss is lambda x the mean over pixels of 1 - T_f). 0 = no term this step.</summary>
    public float FreeSpaceWeight { get; set; }

    /// <summary>
    /// Solid surface (TJ 2026-12-07: a see-through pine cone, walls that are not walls; SplatTrainerShaders backward): the
    /// loss is lambda x the mean over mapped pixels of T_s, the light left after the last splat nearer than (1 +
    /// <see cref="SolidSurfaceMargin"/>) x the photo's depth (the farthest map depth within <see cref="FreeSpaceRadius"/>).
    /// Needs the <see cref="FreeSpace"/> build. 0 = off.
    /// </summary>
    public float SolidSurfaceWeight { get; set; }

    /// <summary>
    /// Detail gate (lo, hi): the solid-surface weight at a pixel x (1 - smoothstep(lo, hi, detail)), detail = |Laplacian| of
    /// the photo's luminance averaged over 3x3 (0..1 colour units). hi &lt;= lo = no gate. Measured on the photos at 1024 px:
    /// pine cone 80% of pixels under 0.02, Bathroom 75%, Kitchen 43%, Bicycle 10%.
    /// </summary>
    public (float Lo, float Hi) SolidSurfaceDetail { get; set; }

    /// <summary>
    /// Depth-edge guard (radius in map px, ratio): no solid-surface push where the map's depth within the radius spans more
    /// than x ratio - thin things in front of far ones (a rack before a window, chair slats) whose gaps the map cannot resolve.
    /// Radius 0 = off.
    /// </summary>
    public (int Radius, float Ratio) SolidSurfaceEdge { get; set; }

    /// <summary>
    /// Push only where the photo's depth is corroborated by another view and seen through by none
    /// (DepthFusionInit.DepthTargets.Agree, passed to <see cref="SetDepthTarget"/>). Without an agreement map: no push.
    /// </summary>
    public bool SolidSurfaceAgree { get; set; }

    /// <summary>
    /// The solid term reaches the opacity only, never position / scale / rotation (&amp;solidgeom=0). Kitchen 2026-12-07: with
    /// two opacities the solid term still cost 29.41 dB (default 31.54) - the crops showed the window / wall geometry MOVED, and
    /// the term's gradient also flowed into the geometry through the same dL/d alpha.
    /// </summary>
    public bool SolidSurfaceOpacityOnly { get; set; }

    /// <summary>The ray must be opaque by (1 + margin) x the photo's depth.</summary>
    public float SolidSurfaceMargin { get; set; } = 0.15f;

    /// <summary>In front = closer than (1 - margin) x the photo's depth.</summary>
    public float FreeSpaceMargin { get; set; } = 0.15f;

    /// <summary>
    /// Far cut (world units; 0 = none): no free space at pixels whose photo depth (nearest in the window) lies beyond it.
    /// Studio sets it to &amp;freespacefar=K x the camera-rig radius.
    /// </summary>
    public float FreeSpaceFarDepth { get; set; }

    /// <summary>Free space only where the depth target's agreement map corroborates the map (&amp;freespaceagree; needs the
    /// agreement maps passed to <see cref="SetDepthTarget"/> - without them free space is unchanged and Studio warns).</summary>
    public bool FreeSpaceAgree { get; set; }

    /// <summary>
    /// Cover mode: scale each pixel's term by the opacity BEHIND the splats in front of the photo's surface
    /// (B = 1 - T_final / T_f). Floaters in front of something solid get the whole push; splats with nothing behind them
    /// keep their opacity, so a wrong far depth (a blown-out window) cannot open a see-through hole.
    /// </summary>
    public bool FreeSpaceCover { get; set; }

    /// <summary>The photo's surface at a pixel = the nearest map depth within this many map pixels (edges, thin parts).</summary>
    public int FreeSpaceRadius { get; set; } = 1;

    bool _freeBuilt;   // this trainer's pipelines carry the //FREE: lines (FreeSpace when they were built)
    GPUComputePipeline? _freeSpacePrep;
    MemoryBuffer1D<float, Stride1D.Dense>? _freePx;     // 4 per pixel: front 1/z, free weight, far 1/z, solid weight
    MemoryBuffer1D<float, Stride1D.Dense>? _freeNoMap;
    GPUBuffer? _freeCfgBuf;

    /// <summary>The free-space build needs one storage buffer more than the plain backward (12; 13 with the depth loss).</summary>
    void CheckFreeSpaceLimits()
    {
        if (!FreeSpace) return;
        int maxStorage = _gpu.WebGPUAccelerator.NativeAccelerator.MaxStorageBuffersPerShaderStage;
        if (maxStorage < 12)
        {
            FreeSpace = false;
            Console.WriteLine($"[Trainer] free space off: the device allows {maxStorage} storage buffers a shader, it needs 12");
        }
    }

    /// <summary>Per-pixel thresholds and weights for this step's view into <see cref="_freePx"/> (zeros without a map).</summary>
    void DispatchFreeSpacePrep(int pixels)
    {
        var accel = _gpu.WebGPUAccelerator;
        _freeSpacePrep ??= MakePipeline(SplatTrainerShaders.FreeSpacePrep, "free_space_prep");
        _freeCfgBuf ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 80, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        _freeNoMap ??= accel.Allocate1D<float>(4);
        if (_freePx == null || _freePx.Length < 4L * pixels)
        {
            _freePx?.Dispose();
            _freePx = accel.Allocate1D<float>(4L * pixels);
        }
        bool mapped = (FreeSpaceWeight > 0f || SolidSurfaceWeight > 0f) && _depthMaps != null;
        var f = new float[]
        {
            mapped ? _depthScale : 0f, mapped ? _depthMapW : 1f, mapped ? _depthMapH : 1f, Math.Max(0, FreeSpaceRadius),
            1f - Math.Clamp(FreeSpaceMargin, 0f, 0.9f), FreeSpaceWeight / Math.Max(1, pixels), FreeSpaceCover ? 1f : 0f, Math.Max(0f, FreeSpaceFarDepth),
            1f + Math.Clamp(SolidSurfaceMargin, 0f, 4f), (SolidSurfaceAgree && _depthAgree == null ? 0f : SolidSurfaceWeight) / Math.Max(1, pixels),
            SolidSurfaceDetail.Lo, SolidSurfaceDetail.Hi,
            Math.Clamp(SolidSurfaceEdge.Radius, 0, 16), Math.Max(1f, SolidSurfaceEdge.Ratio), SolidSurfaceAgree && _depthAgree != null ? 1f : 0f, SolidSurfaceOpacityOnly ? 1f : 0f,
        };
        var nu = new uint[] { (uint)_width, (uint)_height, mapped ? (uint)_depthMapOffset : 0u, mapped && FreeSpaceAgree && _depthAgree != null ? 1u : 0u };
        var bytes = new byte[80];
        Buffer.BlockCopy(f, 0, bytes, 0, 64);
        Buffer.BlockCopy(nu, 0, bytes, 64, 16);
        _queue!.WriteBuffer(_freeCfgBuf, 0, bytes);
        DispatchLinear(_freeSpacePrep, pixels, groupSize: 256, entries: new[]
        {
            Buf(0, (mapped ? _depthMaps! : _freeNoMap).GetGPUBuffer()!), Buf(1, _freePx.GetGPUBuffer()!), Buf(2, _freeCfgBuf),
            Buf(3, _target!.GetGPUBuffer()!), Buf(4, (mapped && _depthAgree != null ? _depthAgree : _freeNoMap).GetGPUBuffer()!),
        });
    }

    /// <summary>
    /// Gate only: the last forward's final transmittance per pixel (CPU transfer: one float a pixel, at gate scale). With
    /// nothing behind the photo's surface it is the solid-surface term's T_s.
    /// </summary>
    public Task<float[]> ReadFinalTransmittanceAsync() => _outFinalT!.CopyToHostAsync<float>(0, (long)_width * _height);

    /// <summary>The backward's binding 17 (call after <see cref="DispatchFreeSpacePrep"/>).</summary>
    GPUBindGroupEntry FreeSpaceEntry() => Buf(17, _freePx!.GetGPUBuffer()!);

    void DisposeFreeSpace()
    {
        _freePx?.Dispose(); _freePx = null;
        _freeNoMap?.Dispose(); _freeNoMap = null;
        _freeCfgBuf?.Destroy(); _freeCfgBuf = null;
        _freeSpacePrep = null;
    }
}
