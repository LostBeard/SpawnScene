using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// Transposed (per-splat) raster backward, after PERF-GS (Electronic Arts, BSD-3-Clause, backward_persplat.slang) - Plans/transposed-backward.md.
/// The default backward walks a tile's keys back to front with all 256 pixels in lockstep and ends EVERY key in a workgroup reduction:
/// 51-59% of a training step's GPU time, 7.7x the forward (bones-tbwd-profile, 2026-11-29). Here each subgroup owns a BUCKET of 64
/// consecutive keys of the tile, each lane one key per 32-lane chunk, and walks the tile's pixels; a lane sums its key's gradients over
/// the pixels in registers. Per pixel the lanes rebuild their transmittance T_i and the colour in front of them with subgroup prefix
/// scans, starting from a checkpoint the forward wrote at the bucket's first key ((T, colour) at that pixel before it). One lane = one
/// key = one slot of the per-key gradient buffers the scatter pass already folds, so it needs no atomics and no barrier per key.
///
/// v1 (opt-in, <c>&amp;tbwd=1</c>): subgroup size 32 or more; not with depth supervision, free space, the sky map or the fused scatter
/// (those terms ride on the old backward - the frame falls back to it and says so once).
/// </summary>
public sealed partial class SplatTrainerGpu
{
    /// <summary><c>&amp;tbwd=1</c>: use the transposed backward where it applies (read when the pipelines are built).</summary>
    public static bool TransposedBackward { get; set; }

    /// <summary>Keys a checkpoint bucket spans (two 32-lane chunks).</summary>
    const int TbwdBucket = 64;

    GPUComputePipeline? _rasterForwardT, _rasterBackwardT, _bucketBasePipe;
    MemoryBuffer1D<uint, Stride1D.Dense>? _bucketBase;              // per tile: first checkpoint slot (prefix of buckets); [tiles] = total
    GPUBuffer? _bucketCfg;
    MemoryBuffer1D<float, Stride1D.Dense>? _ckptEven, _ckptOdd;   // vec4 (T, R, G, B) per pixel per bucket, by slot parity
    MemoryBuffer1D<float, Stride1D.Dense>? _ctot;                 // 3 per pixel: the splats' colour sum(T a c), no background
    bool _tbwdBuilt, _tbwdFrame, _tbwdFallbackSaid, _tbwdTooBigSaid;

    /// <summary>Whether this trainer has the transposed pipelines (set when the pipelines are built).</summary>
    public bool TransposedBackwardBuilt => _tbwdBuilt;

    void BuildTransposed()
    {
        _tbwdBuilt = false;
        if (!TransposedBackward) return;
        var accel = _gpu.WebGPUAccelerator;
        bool subgroups = accel.NativeAccelerator.EnabledFeatures.Contains("subgroups");
        int minSize = (accel.Device as WebGPUILGPUDevice)?.SubgroupMinSize ?? 0;
        if (!subgroups || minSize < 32)
        {
            Console.WriteLine($"[Trainer] tbwd: needs subgroups of 32 lanes or more (feature {(subgroups ? "on" : "off")}, min size {minSize}) - old backward");
            return;
        }
        _rasterForwardT = MakePipeline(TransposedForwardSource(SplatTrainerShaders.RasterForward), "raster_forward");
        _rasterBackwardT = MakePipeline(TransposedBackwardWgsl, "raster_backward_t");
        _bucketBasePipe = MakePipeline(BucketBaseWgsl, "bucket_base");
        _bucketCfg ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 16, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        _tbwdBuilt = true;
        Console.WriteLine($"[Trainer] tbwd: transposed backward built (subgroup size {minSize}-{(accel.Device as WebGPUILGPUDevice)?.SubgroupMaxSize})");
    }

    /// <summary>
    /// Decide, at the forward, whether this frame runs the transposed backward, and make sure its checkpoints fit. The backward of the
    /// same step reads <see cref="_tbwdFrame"/>, so the forward that wrote the checkpoints and the backward that reads them always agree.
    /// </summary>
    bool PrepareTransposedFrame(bool depth)
    {
        _tbwdFrame = false;
        if (!_tbwdBuilt) return false;
        if (depth || _freeBuilt || SkyMap || FusedScatterActive)
        {
            if (!_tbwdFallbackSaid)
                Console.WriteLine($"[Trainer] tbwd: {(depth ? "depth supervision" : _freeBuilt ? "free space" : SkyMap ? "the sky map" : "the fused scatter")} " +
                    "is on - those frames keep the old backward (tbwd v1)");
            _tbwdFallbackSaid = true;
            return false;
        }
        // Slot of (tile, bucket) = floor(range.x / 64) + tile + bucket: injective across tiles (a tile's buckets never reach the next
        // tile's first slot), so no prefix sum is needed; at most keys / 64 + tiles + 1 slots.
        long slots = _values!.Length / TbwdBucket + (long)_tilesX * _tilesY + 2;
        long perBuffer = (slots + 1) / 2 * 256 * 4;   // floats
        long bytes = perBuffer * 4;
        if (bytes > MaxStorageBindingBytes())
        {
            if (!_tbwdTooBigSaid)
                Console.WriteLine($"[Trainer] tbwd: checkpoints need {bytes / 1048576.0:F0} MiB a binding, over the device's limit - old backward");
            _tbwdTooBigSaid = true;
            return false;
        }
        var accel = _gpu.WebGPUAccelerator;
        if (_ckptEven == null || _ckptEven.Length < perBuffer)
        {
            _ckptEven?.Dispose(); _ckptOdd?.Dispose();
            _ckptEven = accel.Allocate1D<float>(perBuffer);
            _ckptOdd = accel.Allocate1D<float>(perBuffer);
            Console.WriteLine($"[Trainer] tbwd: checkpoints {2 * bytes / 1048576.0:F0} MiB ({slots:N0} slots for {_values.Length:N0} keys)");
        }
        long ctot = (long)_width * _height * 3;
        if (_ctot == null || _ctot.Length < ctot) { _ctot?.Dispose(); _ctot = accel.Allocate1D<float>(ctot); }
        int tiles = _tilesX * _tilesY;
        if (_bucketBase == null || _bucketBase.Length < tiles + 1) { _bucketBase?.Dispose(); _bucketBase = accel.Allocate1D<uint>(tiles + 1); }
        WriteU32x4(_bucketCfg!, (uint)tiles, 0u, 0u, 0u);
        Dispatch(_bucketBasePipe!, 1, 1, new[] { Buf(0, _ranges!.GetGPUBuffer()!), Buf(1, _bucketBase.GetGPUBuffer()!), Buf(2, _bucketCfg!) });
        _tbwdFrame = true;
        return true;
    }

    /// <summary>
    /// Workgroups for the flat backward: enough 256-invocation groups that every checkpoint slot of the key capacity gets a subgroup
    /// (8 a group at the minimum 32 lanes), capped - the kernel strides, so any count is correct and the cap only bounds launch cost.
    /// </summary>
    (int X, int Y) TransposedGrid()
    {
        long slots = _values!.Length / TbwdBucket + (long)_tilesX * _tilesY + 2;
        long groups = Math.Clamp((slots + 7) / 8, 1, 16384);
        return LinearGrid(groups * 256, 256);
    }

    GPUBindGroupEntry[] TransposedForwardExtra() => new[]
    {
        Buf(18, _ctot!.GetGPUBuffer()!), Buf(19, _ckptEven!.GetGPUBuffer()!), Buf(20, _ckptOdd!.GetGPUBuffer()!),
        Buf(21, _bucketBase!.GetGPUBuffer()!),
    };

    void DisposeTransposed()
    {
        _ckptEven?.Dispose(); _ckptOdd?.Dispose(); _ctot?.Dispose(); _bucketBase?.Dispose();
        _ckptEven = _ckptOdd = _ctot = null; _bucketBase = null;
        _bucketBasePipe?.Dispose(); _bucketCfg?.Destroy(); _bucketCfg?.Dispose();
        _rasterForwardT?.Dispose(); _rasterBackwardT?.Dispose();
    }

    // ---------------------------------------------------------------- the forward, with checkpoints

    const string TfBindOld = @"@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
";
    const string TfBindNew = @"@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
// Transposed backward (SplatTrainerGpu.Transposed): the splats' colour per pixel (no background) and, at the first key of every
// 64-key bucket of the tile, (T, colour) BEFORE that key, in the slot floor(range.x / 64) + tile + bucket (by parity: even / odd).
@group(0) @binding(18) var<storage, read_write> ctot_out : array<f32>;
@group(0) @binding(19) var<storage, read_write> ckpt_even : array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> ckpt_odd : array<vec4<f32>>;
@group(0) @binding(21) var<storage, read> bucket_base : array<u32>;
fn ckpt_write(slot : u32, li : u32, v : vec4<f32>) {
    let i = (slot >> 1u) * 256u + li;
    if ((slot & 1u) == 0u) { ckpt_even[i] = v; } else { ckpt_odd[i] = v; }
}
";
    const string TfLoopOld = @"            for (var k = 0u; k < batch; k = k + 1u) {
";
    const string TfLoopNew = @"            for (var k = 0u; k < batch; k = k + 1u) {
                let kt = base + k - range.x;
                if ((kt & 63u) == 0u) { ckpt_write(bucket_base[tile] + (kt >> 6u), li, vec4<f32>(t, acc)); }
";
    const string TfOutOld = @"        out_final_t[o] = t;
";
    const string TfOutNew = @"        out_final_t[o] = t;
        ctot_out[o * 3u + 0u] = acc.x; ctot_out[o * 3u + 1u] = acc.y; ctot_out[o * 3u + 2u] = acc.z;
";

    static string TransposedForwardSource(string forward)
    {
        // SplatTrainerShaders.cs is CRLF and this file LF: compare (and emit) LF, which WGSL does not care about.
        forward = forward.Replace("\r\n", "\n");
        foreach (var old in new[] { TfBindOld, TfLoopOld, TfOutOld })
            if (forward.Split(old).Length != 2)
                throw new InvalidOperationException("TransposedForwardSource: RasterForward changed - update the checkpoint writes");
        return forward.Replace(TfBindOld, TfBindNew).Replace(TfLoopOld, TfLoopNew).Replace(TfOutOld, TfOutNew);
    }

    // ---------------------------------------------------------------- per tile: the first checkpoint slot

    // One workgroup: each invocation sums a contiguous run of tiles' bucket counts (ceil(keys / 64); 0 for an empty tile), a workgroup scan
    // of the 256 partials, then each invocation writes its run's exclusive prefix. [tiles] = the frame's slot count.
    const string BucketBaseWgsl = @"
@group(0) @binding(0) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> base : array<u32>;
@group(0) @binding(2) var<uniform> cfg : vec4<u32>;   // x = tiles
var<workgroup> part : array<u32, 256>;

fn buckets(t : u32) -> u32 {
    let r = ranges[t];
    return select(0u, (r.y - r.x + 63u) / 64u, r.y > r.x);
}

@compute @workgroup_size(256)
fn bucket_base(@builtin(local_invocation_index) li : u32) {
    let n = cfg.x;
    let per = (n + 255u) / 256u;
    let t0 = min(li * per, n);
    let t1 = min(t0 + per, n);
    var sum = 0u;
    for (var t = t0; t < t1; t = t + 1u) { sum = sum + buckets(t); }
    part[li] = sum;
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d * 2u) {
        var v = 0u;
        if (li >= d) { v = part[li - d]; }
        workgroupBarrier();
        part[li] = part[li] + v;
        workgroupBarrier();
    }
    var acc = part[li] - sum;   // exclusive prefix of this invocation's run
    for (var t = t0; t < t1; t = t + 1u) { base[t] = acc; acc = acc + buckets(t); }
    if (li == 255u) { base[n] = part[255]; }
}
";

    // ---------------------------------------------------------------- the transposed backward

    static readonly string TransposedBackwardWgsl = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + SplatTrainerShaders.Common + @"
@group(0) @binding(2) var<storage, read> ranges  : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values  : array<u32>;
@group(0) @binding(4) var<storage, read> final_t : array<f32>;   // 1 per pixel, from forward
@group(0) @binding(5) var<storage, read> end_idx : array<u32>;   // 1 per pixel, from forward
@group(0) @binding(6) var<storage, read> dL_dpix : array<f32>;   // 3 per pixel
@group(0) @binding(7) var<storage, read_write> grad_a : array<f32>;   // dR, dG, dB per key
@group(0) @binding(8) var<storage, read_write> grad_b : array<f32>;   // dOpacity, dCentre.x, dCentre.y
@group(0) @binding(9) var<storage, read_write> grad_c : array<f32>;   // dConic a, b, c
@group(0) @binding(10) var<storage, read_write> densify_abs : array<atomic<u32>>; // 2 per splat: sum |dPx|, |dPy|
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
@group(0) @binding(18) var<storage, read> ctot_in : array<f32>;            // 3 per pixel: the splats' colour (no background)
@group(0) @binding(19) var<storage, read> ckpt_even : array<vec4<f32>>;
@group(0) @binding(20) var<storage, read> ckpt_odd : array<vec4<f32>>;
@group(0) @binding(21) var<storage, read> bucket_base : array<u32>;   // per tile: first slot; [tiles] = the frame's slot count

fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}
fn densify_abs_add(i : u32, v : f32) {
    var old = atomicLoad(&densify_abs[i]);
    loop {
        let r = atomicCompareExchangeWeak(&densify_abs[i], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}

const BUCKET : u32 = 64u;

var<workgroup> sg_next : atomic<u32>;

// v2: load-balanced over the WHOLE FRAME. Subgroups stride over every checkpoint slot s = bucket_base[tile] + bucket (bucket_base =
// the prefix over tiles of their bucket counts, BucketBaseWgsl), and a slot finds its tile by binary search: the LARGEST tile whose base
// is <= s (empty tiles - ranges (0, 0) - share their base with the next tile, so the largest is the one that owns the slot). A first
// try searched floor(range.x / 64) + tile directly, which empty tiles' (0, 0) ranges make non-monotone: TrainerGate FAIL, 37,465 ppm. v1 ran a tile per workgroup: a tile under 64 keys idled 7 of its 8 subgroups. Every key of every
// bucket is written (zero where no pixel reached it), so no zero pass either.
fn tile_of_slot(s : u32, ntiles : u32) -> u32 {
    var lo = 0u;
    var hi = ntiles - 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi + 1u) / 2u;
        if (bucket_base[mid] <= s) { lo = mid; } else { hi = mid - 1u; }
    }
    return lo;
}

@compute @workgroup_size(256, 1, 1)
fn raster_backward_t(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) nwg : vec3<u32>,
    @builtin(local_invocation_index) li : u32,
    @builtin(subgroup_invocation_id) lane : u32,
    @builtin(subgroup_size) sgs : u32
) {
    // This subgroup's index in the workgroup (no assumption about which invocations form a subgroup).
    if (li == 0u) { atomicStore(&sg_next, 0u); }
    workgroupBarrier();
    var sid = 0u;
    if (subgroupElect()) { sid = atomicAdd(&sg_next, 1u); }
    sid = subgroupBroadcastFirst(sid);
    let nsg = 256u / sgs;
    let chunks = max(1u, BUCKET / sgs);   // 2 at 32 lanes, 1 at 64 or more
    let ntiles = u.tiles.x * u.tiles.y;
    let slots = bucket_base[ntiles];
    let vw = u32(u.viewport.x);
    let vh = u32(u.viewport.y);
    let stride = nwg.x * nwg.y * nsg;

    for (var s = (wg.x + wg.y * nwg.x) * nsg + sid; s < slots; s = s + stride) {
        let tile = tile_of_slot(s, ntiles);
        let range = ranges[tile];
        let b = s - bucket_base[tile];
        let nb = (range.y - range.x + BUCKET - 1u) / BUCKET;
        if (b >= nb) { continue; }   // a tile's spare slot (uniform: s is)
        let kb = range.x + b * BUCKET;
        let ci = (s >> 1u) * 256u;
        let odd = (s & 1u) == 1u;
        let tx0 = i32((tile % u.tiles.x) * TILE);
        let ty0 = i32((tile / u.tiles.x) * TILE);

        // This lane's keys (one per chunk) projected once for the whole bucket.
        var ok : array<bool, 2>;
        var cen : array<vec2<f32>, 2>;
        var con : array<vec3<f32>, 2>;
        var col : array<vec3<f32>, 2>;
        var opa : array<f32, 2>;
        var aA : array<vec4<f32>, 2>;   // dR, dG, dB, dOpacity
        var aB : array<vec4<f32>, 2>;   // dCentreX, dCentreY, dConicA, dConicB
        var aC : array<f32, 2>;         // dConicC
        var aAbs : array<vec2<f32>, 2>; // sum |dCentreX|, |dCentreY|
        for (var j = 0u; j < 2u; j = j + 1u) {
            let off = j * sgs + lane;
            let k = kb + off;
            ok[j] = j < chunks && off < BUCKET && k < range.y;
            aA[j] = vec4<f32>(0.0); aB[j] = vec4<f32>(0.0); aC[j] = 0.0; aAbs[j] = vec2<f32>(0.0);
            cen[j] = vec2<f32>(0.0); con[j] = vec3<f32>(0.0); col[j] = vec3<f32>(0.0); opa[j] = 0.0;
            if (ok[j]) {
                let q = project(values[k]);
                cen[j] = q.centre; con[j] = q.conic; col[j] = q.colour;
                opa[j] = select(0.0, q.opacity, q.valid);
            }
        }

        // Only the pixels some key of the bucket can reach: per key, the box of the ellipse where opacity x weight >= 1/255 (alpha's
        // floor; splat_weight itself has no cutoff, so not the 3-sigma extent - an opaque splat reaches ~3.3 sigma), plus a pixel,
        // unioned over the subgroup and clamped to the tile and the viewport.
        var rx0 = tx0 + 16; var rx1 = tx0 - 1; var ry0 = ty0 + 16; var ry1 = ty0 - 1;
        for (var j = 0u; j < 2u; j = j + 1u) {
            if (ok[j] && opa[j] * 255.0 > 1.0) {
                let kk = 2.0 * log(opa[j] * 255.0);
                let det = con[j].x * con[j].z - con[j].y * con[j].y;
                if (det > 0.0) {
                    let ex = sqrt(max(kk * con[j].z / det, 0.0)) + 1.0;
                    let ey = sqrt(max(kk * con[j].x / det, 0.0)) + 1.0;
                    rx0 = min(rx0, i32(floor(cen[j].x - ex - 0.5)));
                    rx1 = max(rx1, i32(ceil(cen[j].x + ex - 0.5)));
                    ry0 = min(ry0, i32(floor(cen[j].y - ey - 0.5)));
                    ry1 = max(ry1, i32(ceil(cen[j].y + ey - 0.5)));
                }
            }
        }
        rx0 = max(subgroupMin(rx0), tx0); rx1 = min(min(subgroupMax(rx1), tx0 + 15), i32(vw) - 1);
        ry0 = max(subgroupMin(ry0), ty0); ry1 = min(min(subgroupMax(ry1), ty0 + 15), i32(vh) - 1);
        let rw = select(0, rx1 - rx0 + 1, rx1 >= rx0);
        let rh = select(0, ry1 - ry0 + 1, ry1 >= ry0);

        for (var q = 0; q < rw * rh; q = q + 1) {
            let gx = rx0 + q % rw;
            let gy = ry0 + q / rw;
            let o = u32(gy) * vw + u32(gx);
            // The old backward's clamp, for the same reason (a stale end must not walk off the tile's list).
            let e_p = min(max(end_idx[o], range.x), range.y);
            if (e_p <= kb) { continue; }   // the pixel stopped before this bucket (uniform: q is)
            let p = u32((gy - ty0) * 16 + (gx - tx0));
            var ck : vec4<f32>;
            if (odd) { ck = ckpt_odd[ci + p]; } else { ck = ckpt_even[ci + p]; }
            var T = ck.x;
            var C = ck.yzw;
            let dl = vec3<f32>(dL_dpix[o * 3u + 0u], dL_dpix[o * 3u + 1u], dL_dpix[o * 3u + 2u]);
            let ctot = vec3<f32>(ctot_in[o * 3u + 0u], ctot_in[o * 3u + 1u], ctot_in[o * 3u + 2u]);
            let tfin = final_t[o];
            let bgd = dot(u.background.xyz, dl);
            let pixel = vec2<f32>(f32(gx) + 0.5, f32(gy) + 0.5);
            for (var j = 0u; j < chunks; j = j + 1u) {
                let k = kb + j * sgs + lane;
                let live = ok[j] && k < e_p;
                var g = 0.0;
                if (live) { g = splat_weight(con[j], cen[j], pixel); }
                let raw = opa[j] * g;
                let alpha = min(MAX_ALPHA, raw);
                let hit = live && opa[j] > 0.0 && g > 0.0 && alpha >= MIN_ALPHA;
                // No lane of this chunk blends into the pixel: T and the colour pass through unchanged - skip the scan.
                if (!subgroupAny(hit)) { continue; }
                let a = select(0.0, alpha, hit);
                // ONE fused scan of the per-key maps (T, C) -> (T m, C + T v), m = 1 - a, v = a c: composing first (m1, v1) then
                // (m2, v2) gives (m1 m2, v1 + m1 v2) (PERF-GS blendPrefixExclusive). Hillis-Steele over the subgroup, then a shift by one.
                var mi = 1.0 - a;
                var vi = a * col[j];
                for (var d = 1u; d < sgs; d = d * 2u) {
                    let m_lo = subgroupShuffleUp(mi, d);
                    let v_lo = subgroupShuffleUp(vi, d);
                    if (lane >= d) { vi = v_lo + m_lo * vi; mi = m_lo * mi; }
                }
                let m_up = subgroupShuffleUp(mi, 1u);
                let v_up = subgroupShuffleUp(vi, 1u);
                let m_ex = select(1.0, m_up, lane >= 1u);
                let v_ex = select(vec3<f32>(0.0), v_up, lane >= 1u);
                // T_i before this key, the colour in front of it, and this key's own colour term.
                let Ti = T * m_ex;
                let front = C + T * v_ex;
                let wc = (a * Ti) * col[j];
                if (hit) {
                    // The colour BEHIND this key as the pixel sees it (the old walk's rec, times T_i (1 - a)).
                    let behind = ctot - front - wc;
                    let inv = 1.0 / max(1.0 - a, 1e-4);
                    var dL_dalpha = Ti * dot(col[j], dl) - dot(behind, dl) * inv;
                    // The background behind the pixel is scaled by T_final (the old backward's bg_dot term).
                    dL_dalpha = dL_dalpha - tfin * inv * bgd;
                    // A clamped alpha is constant in opacity: zero derivative (as the old backward).
                    let soft = raw < MAX_ALPHA;
                    let dd = pixel - cen[j];
                    let dL_dpower = select(0.0, opa[j] * dL_dalpha * g, soft);
                    let dCx = dL_dpower * (con[j].x * dd.x + con[j].y * dd.y);
                    let dCy = dL_dpower * (con[j].z * dd.y + con[j].y * dd.x);
                    aA[j] = aA[j] + vec4<f32>((a * Ti) * dl, select(0.0, g * dL_dalpha, soft));
                    aB[j] = aB[j] + vec4<f32>(dCx, dCy, dL_dpower * (-0.5 * dd.x * dd.x), dL_dpower * (-dd.x * dd.y));
                    aC[j] = aC[j] + dL_dpower * (-0.5 * dd.y * dd.y);
                    aAbs[j] = aAbs[j] + vec2<f32>(abs(dCx), abs(dCy));
                }
                // Into the next chunk: the whole chunk's map (the last lane's inclusive one).
                let m_tot = subgroupShuffle(mi, sgs - 1u);
                let v_tot = subgroupShuffle(vi, sgs - 1u);
                C = C + T * v_tot;
                T = T * m_tot;
            }
        }

        for (var j = 0u; j < 2u; j = j + 1u) {
            if (ok[j]) {
                let k = kb + j * sgs + lane;
                let b3 = k * 3u;
                grad_a[b3 + 0u] = aA[j].x; grad_a[b3 + 1u] = aA[j].y; grad_a[b3 + 2u] = aA[j].z;
                grad_b[b3 + 0u] = aA[j].w; grad_b[b3 + 1u] = aB[j].x; grad_b[b3 + 2u] = aB[j].y;
                grad_c[b3 + 0u] = aB[j].z; grad_c[b3 + 1u] = aB[j].w; grad_c[b3 + 2u] = aC[j];
                let splat = values[k];
                if (aAbs[j].x != 0.0) { densify_abs_add(splat * 2u, aAbs[j].x); }
                if (aAbs[j].y != 0.0) { densify_abs_add(splat * 2u + 1u, aAbs[j].y); }
            }
        }
    }
}
";
}
