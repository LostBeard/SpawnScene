using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnScene.Models;

namespace SpawnScene.Services;

/// <summary>
/// Multi-view consistent densification (FastGS, Ren et al., CVPR 2026, arXiv 2511.04283; MIT - implemented here from the paper, the
/// CUDA rasterizer it ships is a fork of Inria's non-commercial one and was not read). At a densify step K sampled training views are
/// rendered; in each, a pixel is HIGH ERROR when its channel-mean |render - photo|, min-max normalised over the view, exceeds a
/// threshold (0.1). Per splat the census counts the high-error pixels it contributes to (the forward pass's own blending rules), summed
/// over the K views. A splat grows only when that count averaged over the views is above 5: growth goes where several views agree the
/// picture is wrong, not wherever one view's gradient is large. FastGS: Mip-NeRF 360 at 3DGS quality with 0.40M splats instead of 2.63M.
/// All on the GPU (Rule 4): the gate zeroes the gradient sum of a splat that fails, so GpuDensify never sees it as a candidate.
/// </summary>
public sealed partial class SplatTrainerGpu
{
    GPUComputePipeline? _errMapPipe, _errCountPipe, _errGatePipe;
    MemoryBuffer1D<float, Stride1D.Dense>? _errMap;          // 1 per pixel: channel-mean |render - photo|
    MemoryBuffer1D<uint, Stride1D.Dense>? _errRange;         // [0] min, [1] max of the map, as float bits (the map is >= 0)
    MemoryBuffer1D<uint, Stride1D.Dense>? _errCount;         // 1 per splat: high-error pixels over the views so far
    GPUBuffer? _errCfgBuf;
    int _errViews;

    /// <summary>Views the multi-view count has accumulated since <see cref="ResetErrorCount"/>.</summary>
    public int ErrorCountViews => _errViews;

    /// <summary>Start a multi-view error count over <paramref name="splatCount"/> splats.</summary>
    public void ResetErrorCount(int splatCount)
    {
        var accel = _gpu.WebGPUAccelerator;
        _errMapPipe ??= MakePipeline(ErrorMapWgsl, "error_map");
        _errCountPipe ??= MakePipeline(ErrorCountWgsl, "error_count");
        _errGatePipe ??= MakePipeline(ErrorGateWgsl, "error_gate");
        _errCfgBuf ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 16, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        long pixels = (long)_width * _height;
        if (_errMap == null || _errMap.Length < pixels) { _errMap?.Dispose(); _errMap = accel.Allocate1D<float>(pixels); }
        _errRange ??= accel.Allocate1D<uint>(4);
        if (_errCount == null || _errCount.Length < splatCount) { _errCount?.Dispose(); _errCount = accel.Allocate1D<uint>(Math.Max(1, splatCount)); }
        _errCount.MemSetToZero();
        accel.FlushPendingCommands();   // the clear ahead of the raw dispatches below
        _errViews = 0;
    }

    /// <summary>
    /// Add one view to the count. The caller has set the view's photo as the target (<see cref="SetTargetFrom"/>); this renders the view,
    /// maps its error and credits every splat for each high-error pixel it blends into (normalised error above
    /// <paramref name="lossThreshold"/>).
    /// </summary>
    public async Task AccumulateErrorCountAsync(MemoryBuffer1D<float, Stride1D.Dense> splatBuf, int splatCount,
        CameraParams cam, float depthNear, float depthFar, float lossThreshold)
    {
        await RenderForwardAsync(splatBuf, splatCount, cam, depthNear, depthFar, readback: false);
        if (LastKeyCount == 0) return;
        long pixels = (long)_width * _height;
        // min starts at +inf, max at 0 (float bits order as unsigned integers for values >= 0).
        var init = new byte[16];
        Buffer.BlockCopy(new uint[] { 0x7F800000u, 0u, 0u, 0u }, 0, init, 0, 16);
        _queue!.WriteBuffer(_errRange!.GetGPUBuffer()!, 0, init);
        WriteU32x4(_errCfgBuf!, (uint)pixels, (uint)_width, 0u, 0u);
        DispatchLinear(_errMapPipe!, pixels, new[]
        {
            Buf(0, _outColour!.GetGPUBuffer()!), Buf(1, _target!.GetGPUBuffer()!), Buf(2, _errMap!.GetGPUBuffer()!),
            Buf(3, _errRange!.GetGPUBuffer()!), Buf(4, _errCfgBuf!),
        }, groupSize: 256);
        WriteVec4(_errCfgBuf!, lossThreshold, 0f, 0f, 0f);
        Dispatch(_errCountPipe!, _tilesX, _tilesY, new[]
        {
            Buf(0, _uniformBuf!), Buf(1, splatBuf.GetGPUBuffer()!), Buf(2, _ranges!.GetGPUBuffer()!),
            Buf(3, _values!.GetGPUBuffer()!), Buf(4, _errCount!.GetGPUBuffer()!), Buf(5, _errCfgBuf!),
            Buf(6, _errMap!.GetGPUBuffer()!), Buf(7, _errRange!.GetGPUBuffer()!), Buf(11, _splatColour!.GetGPUBuffer()!),
        });
        _errViews++;
    }

    /// <summary>
    /// Zero the densify gradient of every splat whose high-error count over the views is below <paramref name="minTotal"/>
    /// (FastGS: floor(count / K) &gt; 5, i.e. count &gt;= 6 K), so the next densify cannot grow it. Pruning is untouched.
    /// </summary>
    public void GateDensifyStatsByErrorCount(int splatCount, uint minTotal)
    {
        WriteU32x4(_errCfgBuf!, (uint)splatCount, minTotal, 0u, 0u);
        DispatchLinear(_errGatePipe!, splatCount, new[]
        {
            Buf(0, _errCount!.GetGPUBuffer()!), Buf(1, _densifyStats!.GetGPUBuffer()!), Buf(2, _errCfgBuf!),
        }, groupSize: 256);
    }

    /// <summary>The per-splat counts (CPU transfer: tests and diagnostics only).</summary>
    public async Task<uint[]> ReadErrorCountAsync(int splatCount)
    {
        await _gpu.WebGPUAccelerator.SynchronizeAsync();
        return await _errCount!.CopyToHostAsync<uint>(0, splatCount);
    }

    /// <summary>The last view's error map and its [min, max] (CPU transfer: tests only).</summary>
    public async Task<(float[] Map, float Min, float Max)> ReadErrorMapAsync()
    {
        await _gpu.WebGPUAccelerator.SynchronizeAsync();
        var map = await _errMap!.CopyToHostAsync<float>(0, (long)_width * _height);
        var r = await _errRange!.CopyToHostAsync<uint>(0, 2);
        return (map, BitConverter.UInt32BitsToSingle(r[0]), BitConverter.UInt32BitsToSingle(r[1]));
    }

    // Per pixel: channel-mean |render - photo| (the render clamped to [0, 1] as eval_sse does: a blown-out window scores against
    // the 8-bit photo it is compared with), and the view's min / max by atomics on the float bits (all values >= 0).
    const string ErrorMapWgsl = @"
@group(0) @binding(0) var<storage, read>       rendered : array<f32>;   // 3 per pixel
@group(0) @binding(1) var<storage, read>       photo    : array<f32>;   // 3 per pixel (the working target)
@group(0) @binding(2) var<storage, read_write> err      : array<f32>;   // 1 per pixel
@group(0) @binding(3) var<storage, read_write> range    : array<atomic<u32>>;
@group(0) @binding(4) var<uniform>             cfg      : vec4<u32>;    // x pixels

@compute @workgroup_size(256)
fn error_map(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= cfg.x) { return; }
    var e = 0.0;
    for (var c = 0u; c < 3u; c = c + 1u) {
        e = e + abs(clamp(rendered[p * 3u + c], 0.0, 1.0) - photo[p * 3u + c]);
    }
    e = e / 3.0;
    err[p] = e;
    atomicMin(&range[0], bitcast<u32>(e));
    atomicMax(&range[1], bitcast<u32>(e));
}
";

    // The forward pass's front-to-back walk (FloaterCensus's, one walk): every splat that blends into a high-error pixel
    // (alpha >= MIN_ALPHA before the MIN_T stop) gets one count. Loop bounds are uniform across the workgroup.
    static readonly string ErrorCountWgsl = SplatTrainerShaders.Common + @"
@group(0) @binding(2) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values : array<u32>;
@group(0) @binding(4) var<storage, read_write> counts : array<atomic<u32>>;
@group(0) @binding(5) var<uniform> cfg : vec4<f32>;                          // x normalised-error threshold
@group(0) @binding(6) var<storage, read> err : array<f32>;
@group(0) @binding(7) var<storage, read> range : array<u32>;
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;

fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}

var<workgroup> sh_centre : array<vec2<f32>, 256>;
var<workgroup> sh_conic  : array<vec3<f32>, 256>;
var<workgroup> sh_opacity: array<f32, 256>;
var<workgroup> sh_index  : array<u32, 256>;

@compute @workgroup_size(16, 16, 1)
fn error_count(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let tile = wg.y * u.tiles.x + wg.x;
    let px = wg.x * TILE + (li % TILE);
    let py = wg.y * TILE + (li / TILE);
    let inside = px < u32(u.viewport.x) && py < u32(u.viewport.y);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let tr = ranges[tile];

    // A pixel is high error when its error, normalised over the view (min-max), is above the threshold. A flat map
    // (max == min) has no high-error pixel.
    var high = false;
    if (inside) {
        let lo = bitcast<f32>(range[0]);
        let hi = bitcast<f32>(range[1]);
        if (hi > lo) {
            high = (err[py * u32(u.viewport.x) + px] - lo) / (hi - lo) > cfg.x;
        }
    }

    var t = 1.0;
    var done = !high;
    var base = tr.x;
    loop {
        if (base >= tr.y) { break; }
        let batch = min(256u, tr.y - base);
        if (li < batch) {
            let idx = values[base + li];
            let p = project(idx);
            sh_centre[li] = p.centre;
            sh_conic[li] = p.conic;
            sh_opacity[li] = select(0.0, p.opacity, p.valid);
            sh_index[li] = idx;
        }
        workgroupBarrier();
        if (!done) {
            for (var k = 0u; k < batch; k = k + 1u) {
                let g = splat_weight(sh_conic[k], sh_centre[k], pixel);
                if (g <= 0.0) { continue; }
                let alpha = min(MAX_ALPHA, sh_opacity[k] * g);
                if (alpha < MIN_ALPHA) { continue; }
                let test_t = t * (1.0 - alpha);
                if (test_t < MIN_T) { done = true; break; }
                atomicAdd(&counts[sh_index[k]], 1u);
                t = test_t;
            }
        }
        workgroupBarrier();
        base = base + batch;
    }
}
";

    // A splat with fewer than cfg.y high-error pixels over the views loses its densify gradient (stats[2 i], the pixel-gradient sum).
    const string ErrorGateWgsl = @"
@group(0) @binding(0) var<storage, read>       counts : array<u32>;
@group(0) @binding(1) var<storage, read_write> stats  : array<f32>;   // 2 per splat: pixel-gradient sum, visible count
@group(0) @binding(2) var<uniform>             cfg    : vec4<u32>;    // x splats, y minimum count

@compute @workgroup_size(256)
fn error_gate(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= cfg.x) { return; }
    if (counts[i] < cfg.y) { stats[2u * i] = 0.0; }
}
";
}
