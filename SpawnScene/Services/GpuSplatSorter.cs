using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnScene.Models;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SpawnScene.Services;

/// <summary>
/// GPU-based radix sort for Gaussian splats (<see cref="GpuRadixSort"/>, WGSL, 8 bits a pass).
/// Zero CPU readback per frame — all data stays on GPU.
///
/// Pipeline per sort frame:
///   1. CullAndDistanceKernel: writes a sort key to each of N slots.
///      Visible splats → DistMax - quantized depth (far = small) + original index.
///      Culled splats  → -1 (0xFFFFFFFF, sorts LAST) + index -1.
///   2. Ascending radix sort on ALL N pairs → back to front, culled last.
///      High quality: 32-bit keys (4 passes). Standard/Fast: 16-bit keys (2 passes).
///   3. Pack shader checks idx &lt; 0 → writes transparent vertex, fragment shader discards.
/// </summary>
public class GpuSplatSorter : IDisposable
{
    private readonly GpuService _gpu;
    private const int FloatsPerSplat = SplatFormat.Floats; // pos3 + color3 + scale3 + opacity1 + quat4

    // ILGPU buffers — persistent across frames
    private MemoryBuffer1D<float, Stride1D.Dense>? _packedDataBuf;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _compactRows;   // GpuGaussianRenderer.RowCompact; _packedDataBuf is null then
    private Action<Index1D, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        CullParams>? _cullDistanceCompactKernel;
    private MemoryBuffer1D<int, Stride1D.Dense>? _distanceBuf;   // int32 depth keys (int.MinValue = culled)
    private MemoryBuffer1D<int, Stride1D.Dense>? _indicesBuf;    // splat indices (-1 = culled sentinel)

    private int _splatCount;
    private int _lastSortVisibleCount; // count from last sort (for non-sort frames)

    // Kernel delegate — frustum cull + distance in one pass
    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,  // packedData
        ArrayView1D<int, Stride1D.Dense>,    // outDistances
        ArrayView1D<int, Stride1D.Dense>,    // outIndices
        CullParams>? _cullDistanceKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, CullParams>? _cullDistanceLodKernel;

    // ── LOD tree cut (Plans/lod-streaming.md): when set, the scene's rows are the tree's nodes ──
    MemoryBuffer1D<int, Stride1D.Dense>? _lodParent;
    MemoryBuffer1D<float, Stride1D.Dense>? _lodBounds, _lodSize;
    int _lodLeafCount;

    // Paged (streamed) tree, GpuLodPager: the rows are a pool of pages; _lodParent holds parent SLOTS (-2 = empty slot),
    // plus each slot's child chunk, the chunk -> page table and a want flag per chunk. The pager fills them; the sorter
    // owns them like any scene's (a new upload drops them).
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, CullParams>? _cullDistanceLodPagedKernel;
    MemoryBuffer1D<int, Stride1D.Dense>? _lodChildChunk, _lodChunkPage, _lodWant;
    int _lodChunkCount, _lodPageNodes;
    int _lodSortCount;
    Action<Index1D, ArrayView1D<int, Stride1D.Dense>, int, int>? _fillInt;

    /// <summary>
    /// How many sorted entries an LOD cut gets: the last drawn count with room to grow (x1.25 + 8192), all of them
    /// before the first count. A cut that outgrows it draws its overflow unsorted until the next sort (one sort,
    /// rarely): a 4M-slot pool drawing 500K no longer sorts 4M keys.
    /// </summary>
    static int SortCountFor(int lastDrawn, int slots)
        => lastDrawn < 0 ? slots : (int)Math.Min(slots, lastDrawn + lastDrawn / 4L + 8192);
    bool _lodPaged;
    Task<int[]>? _lodWantRead;

    int _lodPages;

    /// <summary>
    /// After each paged cut, one value a chunk then one a page (0 = none): a wanted chunk's priority (1 + 16 x the px
    /// of the node standing in for it) and a page's (1 + 16 x the px of its drawn nodes' largest parent, i.e. what an
    /// eviction would show instead). GpuLodPager loads and evicts by them.
    /// </summary>
    public event Action<int[], int[]>? LodChunksWanted;

    /// <summary>The LOD cut threshold in pixels: a node is drawn once its view size is at most this.</summary>
    public float LodTau { get; set; } = 1.5f;

    /// <summary>
    /// The scene's own threshold, the budget's floor: a budget only coarsens the cut when it is over (tau above this),
    /// never refines it below the scene's quality setting. Steering below it chased a count that residency (a stream
    /// still loading) or saturation (every leaf already drawn) held down: DrJohnson in VR sank tau to 0.0007 px and
    /// climbed back ~2.6% a readback.
    /// </summary>
    public float LodTauFloor { get; set; } = 1e-4f;

    /// <summary>
    /// When &gt; 0, the focal length (px) the LOD cut measures node sizes with, instead of the sort camera's. XR sorts
    /// once for both eyes through a wide ~182 px head camera; an eye has ~4x the pixel density, so measuring with the
    /// head camera would stop refining ~4x too early - a blurry headset view.
    /// </summary>
    public float LodFocalOverride { get; set; }

    /// <summary>True while the scene is an LOD tree drawn through its cut.</summary>
    public bool LodActive => _lodParent != null;

    /// <summary>
    /// Splats to draw a frame through the LOD cut; 0 keeps <see cref="LodTau"/> fixed. With a budget, tau follows the
    /// measured count (Spark's model: a constant number of splats a frame, whatever the scene's size).
    /// </summary>
    public int LodBudget { get; set; }

    /// <summary>Nodes the last completed LOD cut drew (in view), or -1 before the first count arrives.</summary>
    public int LodDrawn { get; private set; } = -1;

    MemoryBuffer1D<int, Stride1D.Dense>? _lodDrawnCount;

    /// <summary>
    /// While an LOD tree is drawn: the GPU count of nodes the last submitted cut drew. The sort puts culled sentinels
    /// last, so the first that-many sorted indices are the cut; the renderer packs and draws only those (indirect).
    /// </summary>
    public MemoryBuffer1D<int, Stride1D.Dense>? LodDrawnCountBuffer => _lodParent != null ? _lodDrawnCount : null;
    Task<int[]>? _lodCountRead;
    long _lodLogTick;
    bool _lodSettledLogged;

    /// <summary>
    /// Fold a finished drawn-count readback in and, with a budget, steer tau toward it. On a surface the drawn count
    /// goes roughly as 1 / tau^2, so tau moves by the square root of the ratio, damped and clamped.
    /// </summary>
    void UpdateLodBudget()
    {
        if (_lodWantRead is { IsCompleted: true } wantRead)
        {
            _lodWantRead = null;
            if (!wantRead.IsFaulted)
            {
                var flags = wantRead.Result;
                if (flags.Length >= _lodChunkCount + _lodPages)
                    LodChunksWanted?.Invoke(flags[.._lodChunkCount], flags[_lodChunkCount..(_lodChunkCount + _lodPages)]);
            }
        }
        if (_lodCountRead is not { IsCompleted: true } read) return;
        _lodCountRead = null;
        if (read.IsFaulted) return;
        int drawn = read.Result[0];
        LodDrawn = drawn;
        bool settled = true;
        if (LodBudget > 0 && drawn > 0)
        {
            float ratio = MathF.Sqrt(drawn / (float)LodBudget);
            ratio = Math.Clamp(ratio, 0.7f, 1.4f);
            float next = Math.Clamp(LodTau * ratio, MathF.Max(1e-4f, LodTauFloor), 256f);
            if (MathF.Abs(next - LodTau) > 0.02f * LodTau)
            {
                LodTau = next;
                _sortPending = true;   // re-cut at the new threshold
                settled = false;
            }
        }
        // Log every 2 s while it moves, and once whenever it settles (a still camera stops sorting, so stops counting).
        if (Environment.TickCount64 - _lodLogTick > 2000 || (settled && !_lodSettledLogged))
        {
            _lodLogTick = Environment.TickCount64;
            Console.WriteLine($"[LOD] drawn {drawn:N0} of {_splatCount:N0} nodes, tau {LodTau:G3} px" +
                (LodBudget > 0 ? $", budget {LodBudget:N0}" : "") + (settled ? " (settled)" : ""));
        }
        _lodSettledLogged = settled;
    }

    /// <summary>
    /// Draw the current scene (whose rows must be an LOD tree's nodes, leaves first) through its cut. Takes ownership of
    /// the three arrays; any new upload drops them (they belong to that scene).
    /// </summary>
    public void SetLod(MemoryBuffer1D<int, Stride1D.Dense> parent, MemoryBuffer1D<float, Stride1D.Dense> bounds,
        MemoryBuffer1D<float, Stride1D.Dense> size, int leafCount)
    {
        ClearLod();
        _lodParent = parent; _lodBounds = bounds; _lodSize = size; _lodLeafCount = leafCount;
        ResetSortState();
    }

    /// <summary>
    /// Draw the current scene - a pool of pages a <c>GpuLodPager</c> fills - through a paged LOD cut
    /// (LodLayout.InCutPaged): per slot its parent slot (-1 root, -2 empty), sphere, LOD size (0 = leaf) and child chunk
    /// (-1 = leaf); per chunk its page (-1 = not resident); and <paramref name="flags"/>, chunkCount want flags then one
    /// used flag a page (<paramref name="pageNodes"/> slots each), which the cull raises. Takes ownership; the pager keeps
    /// writing into them while the scene is up.
    /// </summary>
    public void SetLodPaged(MemoryBuffer1D<int, Stride1D.Dense> parentSlot, MemoryBuffer1D<float, Stride1D.Dense> bounds,
        MemoryBuffer1D<float, Stride1D.Dense> size, MemoryBuffer1D<int, Stride1D.Dense> childChunk,
        MemoryBuffer1D<int, Stride1D.Dense> chunkPage, MemoryBuffer1D<int, Stride1D.Dense> flags, int chunkCount, int pageNodes, int pages)
    {
        ClearLod();
        _lodParent = parentSlot; _lodBounds = bounds; _lodSize = size;
        _lodChildChunk = childChunk; _lodChunkPage = chunkPage; _lodWant = flags; _lodChunkCount = chunkCount;
        _lodPageNodes = pageNodes; _lodPages = pages;
        _lodPaged = true;
        ResetSortState();
    }

    void ClearLod()
    {
        _lodParent?.Dispose(); _lodParent = null;
        _lodBounds?.Dispose(); _lodBounds = null;
        _lodSize?.Dispose(); _lodSize = null;
        _lodChildChunk?.Dispose(); _lodChildChunk = null;
        _lodChunkPage?.Dispose(); _lodChunkPage = null;
        _lodWant?.Dispose(); _lodWant = null;
        _lodChunkCount = 0;
        _lodPaged = false;
        _lodWantRead = null;
        _lodLeafCount = 0;
        _lodCountRead = null;
        LodDrawn = -1;
    }

    // WGSL radix sort (8 bits a pass, one submission): 16-bit keys = 2 passes, 32-bit = 4. The
    // ILGPU.Algorithms sort it replaces ran 2 bits a pass, ~100 dispatches (MEASURED 10x slower in the trainer).
    private GpuRadixSort? _radixSort;

    /// <summary>
    /// When true, uses 16-bit depth sort (4 GPU passes instead of 8).
    /// Precision is sufficient for Gaussian splatting alpha blending.
    /// Set true for Standard/Fast presets, false for High.
    /// </summary>
    /// <remarks>
    /// Default OFF: 16-bit keys quantize depth at 500 steps/unit and clamp at 65534, so everything past 131 units
    /// shares one key and blends in index order - Truck's background reaches ~200. With the WGSL sort 32-bit keys
    /// are 4 passes of a ~1 ms sort.
    /// </remarks>
    public bool Use16BitSort { get; set; } = false;

    /// <summary>
    /// Screen-space LOD cull: splats whose largest 1-sigma radius projects below this many pixels are not
    /// drawn. 0 draws everything. The trainer draws every splat, so any cull here is a difference between
    /// what was optimised and what is shown.
    /// </summary>
    public float LodCullPixels { get; set; } = 0.3f;

    /// <summary>
    /// Diagnostic: skip the radix sort entirely and render in cull-kernel output order.
    /// If holes disappear with this enabled, the sort is the problem.
    /// </summary>
    private bool _skipSort;
    public bool SkipSort
    {
        get => _skipSort;
        set { _skipSort = value; if (!value) _skipSortLogged = false; }
    }
    private bool _skipSortLogged;
    private bool _sortValidated;

    // Camera tracking
    // _prevFrameCameraPos/Fwd: updated every Sort() call → accurate per-frame velocity for _smoothedVelocity
    private Vector3 _prevFrameCameraPos;
    private Vector3 _prevFrameCameraFwd;

    // The view-projection the current cull/sort was computed for. Velocity (position + forward)
    // alone missed every change that is not a camera MOVE - a new field of view, new intrinsics, a
    // resized canvas - and the frustum cull from before the change stayed in force: everything outside
    // the old, narrower frustum rendered black until the camera moved. MEASURED 2026-09-24 on Truck:
    // parking at training view 0 (same pose as the previous shot, photo intrinsics) scored 8.4 dB in
    // the viewer against the trainer's 24.55 dB for the same view. A resize, fullscreen or entering VR
    // hits the same path.
    private Matrix4x4 _lastSortedMvp = new(float.NaN, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);


    // Async sort tracking — prevents GPU queue backpressure
    // _syncTask: non-null while GPU sort is in flight; polled via IsCompleted (non-blocking)
    // _lastSortTicks: Stopwatch timestamp of last sort submission (50ms min between sorts)
    private Task? _syncTask;
    private long _lastSortTicks;
    private bool _sortPending;
    private float _smoothedVelocity;
    private const float VelocitySmoothing = 0.3f;

    public int SplatCount => _splatCount;
    public float SmoothedVelocity => _smoothedVelocity;

    /// <summary>Expose packed data buffer for stochastic pack-at-upload.</summary>
    public MemoryBuffer1D<float, Stride1D.Dense>? PackedDataBuf => _packedDataBuf;

    /// <summary>The source rows as SplatFormat.CompactWords u32s a splat (GpuGaussianRenderer.RowCompact), or null; while
    /// set, <see cref="PackedDataBuf"/> is null.</summary>
    public MemoryBuffer1D<uint, Stride1D.Dense>? CompactRows => _compactRows;
    public bool RowsCompact => _compactRows != null;

    /// <summary>The buffer the pack pass reads the rows from, compact or f32.</summary>
    public SpawnDev.SpawnJS.JSObjects.GPUBuffer? RowsGpuBuffer => _compactRows?.GetGPUBuffer() ?? _packedDataBuf?.GetGPUBuffer();

    /// <summary>Take compact rows in place of the f32 rows (freed; GPU work already submitted on them still runs).</summary>
    public void SwapToCompactRows(MemoryBuffer1D<uint, Stride1D.Dense> rows)
    {
        _packedDataBuf?.Dispose(); _packedDataBuf = null;
        _compactRows = rows;
    }

    /// <summary>Take f32 rows in place of the compact rows (freed).</summary>
    public void SwapToF32Rows(MemoryBuffer1D<float, Stride1D.Dense> rows)
    {
        _compactRows?.Dispose(); _compactRows = null;
        _packedDataBuf = rows;
    }
    /// <summary>Expose index buffer for stochastic pack-at-upload (filled with identity 0..N-1).</summary>
    public MemoryBuffer1D<int, Stride1D.Dense>? IndicesBuf => _indicesBuf;

    // Identity fill kernel (for stochastic mode: fill index buffer with 0..N-1)
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>>? _identityFillKernel;

    public GpuSplatSorter(GpuService gpu) => _gpu = gpu;

    // ═══════════════════════════════════════════════════════════
    //  CullParams — all kernel scalars packed into one struct.
    //  ILGPU decomposes struct fields into the _scalar_params
    //  storage binding, keeping ArrayView binding count low.
    // ═══════════════════════════════════════════════════════════

    public struct CullParams
    {
        public float CamPosX, CamPosY, CamPosZ;
        public float CamFwdX, CamFwdY, CamFwdZ;
        // 6 frustum planes in world space: a*x + b*y + c*z + d >= 0 for inside points
        public float P0x, P0y, P0z, P0d; // Left
        public float P1x, P1y, P1z, P1d; // Right
        public float P2x, P2y, P2z, P2d; // Bottom
        public float P3x, P3y, P3z, P3d; // Top
        public float P4x, P4y, P4z, P4d; // Near
        public float P5x, P5y, P5z, P5d; // Far
        public int SplatCount;
        // Depth quantization: 10000f / int.MaxValue for 32-bit, 500f / 65534 for 16-bit
        public float DistScale;
        public int DistMax;
        // Screen-space LOD culling: reject splats whose projected pixel size < MinScreenSize
        public float FocalLength;   // max(focalX, focalY) in pixels
        public float MinScreenSize; // minimum projected pixel radius (e.g. 0.3)
        // LOD tree cut (CullAndDistanceLodKernel): leaves are rows 0..LodLeafCount-1, the cut threshold in pixels.
        public int LodLeafCount;
        public float LodTau;
        // Paged LOD: slots a page, and where the page-used flags start in the want buffer (after the chunks' flags).
        public int LodPageNodes, LodChunkCount;
    }

    // ═══════════════════════════════════════════════════════════
    //  GPU Kernels
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// GPU kernel: frustum-cull splats and assign int32 depth keys.
    /// Writes to ALL N slots (indexed by splat index, no compaction):
    ///   Visible: outDistances[i] = DistMax - quantized depth (≥ 0), outIndices[i] = i
    ///   Culled:  outDistances[i] = -1 (0xFFFFFFFF), outIndices[i] = -1
    /// After the ascending sort: visible splats back to front, culled last.
    /// The pack shader checks outIndices[i] &lt; 0 to skip culled slots.
    /// Includes screen-space LOD culling: sub-pixel splats are treated as culled.
    /// </summary>
    private static void CullAndDistanceKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> packedData,
        ArrayView1D<int, Stride1D.Dense> outDistances,
        ArrayView1D<int, Stride1D.Dense> outIndices,
        CullParams p)
    {
        int i = index;
        if (i >= p.SplatCount) return;

        int o = i * FloatsPerSplat;
        int key = CullKey(packedData[o], packedData[o + 1], packedData[o + 2], packedData[o + 9],
            packedData[o + 6], packedData[o + 7], packedData[o + 8], p);
        outDistances[i] = key;
        outIndices[i] = key < 0 ? -1 : i;
    }

    /// <summary>
    /// <see cref="CullAndDistanceKernel"/> over compact rows (SplatFormat.CompactWords u32s a splat,
    /// GpuGaussianRenderer.RowCompact): positions are f32 bits, opacity and scales f16 halves. Read as u32, never through a
    /// float view: a word whose high half is 0 is an f32 subnormal, which a GPU may flush to zero on the way.
    /// </summary>
    private static void CullAndDistanceCompactKernel(
        Index1D index,
        ArrayView1D<uint, Stride1D.Dense> rows,
        ArrayView1D<int, Stride1D.Dense> outDistances,
        ArrayView1D<int, Stride1D.Dense> outIndices,
        CullParams p)
    {
        int i = index;
        if (i >= p.SplatCount) return;

        int o = i * SplatFormat.CompactWords;
        uint w5 = rows[o + 5];
        int key = CullKey(Interop.IntAsFloat(rows[o]), Interop.IntAsFloat(rows[o + 1]), Interop.IntAsFloat(rows[o + 2]),
            HalfToFloat(rows[o + 4] >> 16), HalfToFloat(w5 & 0xFFFFu), HalfToFloat(w5 >> 16), HalfToFloat(rows[o + 6] & 0xFFFFu), p);
        outDistances[i] = key;
        outIndices[i] = key < 0 ? -1 : i;
    }

    /// <summary>IEEE half bits (low 16) to float; the f16 max for inf / NaN (compact rows hold finite values).</summary>
    static float HalfToFloat(uint h)
    {
        uint e = (h >> 10) & 0x1Fu;
        uint m = h & 0x3FFu;
        float v = e == 0 ? m * 5.9604645e-8f : e == 31 ? 65504f : Interop.IntAsFloat(((e + 112u) << 23) | (m << 13));
        return (h & 0x8000u) != 0 ? -v : v;
    }

    /// <summary>
    /// The flat cull's sort key for one splat, or -1 when culled. Returns the key instead of writing it: no view
    /// parameters on a helper (WGSL restricts storage pointers as function arguments).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int CullKey(float x, float y, float z, float opacity, float s0, float s1, float s2, CullParams p)
    {
        // Frustum cull with per-splat radius margin + zero-opacity rejection.
        // Splats are anisotropic and oriented, so the bounding radius is the LARGEST axis --
        // reading sx alone would cull an edge-on disk whose long axis is still on screen.
        float sMax = s0 > s1 ? s0 : s1;
        if (s2 > sMax) sMax = s2;
        float splatScale = sMax;
        float margin = splatScale * 3f;
        bool visible = opacity > 0f
            && x * p.P0x + y * p.P0y + z * p.P0z + p.P0d >= -margin  // Left
            && x * p.P1x + y * p.P1y + z * p.P1z + p.P1d >= -margin  // Right
            && x * p.P2x + y * p.P2y + z * p.P2z + p.P2d >= -margin  // Bottom
            && x * p.P3x + y * p.P3y + z * p.P3z + p.P3d >= -margin  // Top
            && x * p.P4x + y * p.P4y + z * p.P4z + p.P4d >= -margin  // Near
            && x * p.P5x + y * p.P5y + z * p.P5z + p.P5d >= -margin; // Far

        if (visible)
        {
            float dx = x - p.CamPosX;
            float dy = y - p.CamPosY;
            float dz = z - p.CamPosZ;
            float dist = dx * p.CamFwdX + dy * p.CamFwdY + dz * p.CamFwdZ;

            // Screen-space LOD cull: reject sub-pixel splats.
            // Projected size ≈ splatScale * focalLength / distance.
            if (dist > 0f && splatScale * p.FocalLength / dist >= p.MinScreenSize)
            {
                // Sort key: ASCENDING = back to front, so far splats get small keys.
                int qDist = (int)(dist * p.DistScale);
                return p.DistMax - (qDist > p.DistMax ? p.DistMax : qDist);
            }
        }

        // Sentinel: -1 = 0xFFFFFFFF sorts LAST ascending, and its low 16 bits (0xFFFF) are above every
        // visible 16-bit key (<= 65534). Pack shader skips idx < 0 -> no wasted vertex/fragment work.
        return -1;
    }

    /// <summary>
    /// <see cref="CullAndDistanceKernel"/> over an LOD tree's nodes (Plans/lod-streaming.md, LodTree): node i is drawn
    /// only when it is in the cut - small enough on screen (or a leaf) while its parent is not (or it is a root) - with
    /// the view metric LOD size x focal / distance to the subtree's bounding sphere, which never grows from parent to
    /// child, so exactly one node on every root-to-leaf path is drawn. The sub-pixel cull is off: the cut replaces it.
    /// </summary>
    private static void CullAndDistanceLodKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> packedData,
        ArrayView1D<int, Stride1D.Dense> outDistances,
        ArrayView1D<int, Stride1D.Dense> outIndices,
        ArrayView1D<int, Stride1D.Dense> lodParent,
        ArrayView1D<float, Stride1D.Dense> lodBounds,
        ArrayView1D<float, Stride1D.Dense> lodSize,
        ArrayView1D<int, Stride1D.Dense> drawnCount,
        CullParams p)
    {
        int i = index;
        if (i >= p.SplatCount) return;
        bool smallEnough = i < p.LodLeafCount || LodPixelSize(i, lodBounds, lodSize, p) <= p.LodTau;
        int parent = lodParent[i];
        bool parentTooBig = parent < 0 || LodPixelSize(parent, lodBounds, lodSize, p) > p.LodTau;
        if (!(smallEnough && parentTooBig)) return;   // not in the cut: no entry (the prefix was filled with sentinels)
        int o = i * FloatsPerSplat;
        float x = packedData[o], y = packedData[o + 1], z = packedData[o + 2];
        float s0 = packedData[o + 6], s1 = packedData[o + 7], s2 = packedData[o + 8];
        float sMax = s0 > s1 ? s0 : s1;
        if (s2 > sMax) sMax = s2;
        float margin = sMax * 3f;
        bool visible = packedData[o + 9] > 0f
            && x * p.P0x + y * p.P0y + z * p.P0z + p.P0d >= -margin
            && x * p.P1x + y * p.P1y + z * p.P1z + p.P1d >= -margin
            && x * p.P2x + y * p.P2y + z * p.P2z + p.P2d >= -margin
            && x * p.P3x + y * p.P3y + z * p.P3z + p.P3d >= -margin
            && x * p.P4x + y * p.P4y + z * p.P4z + p.P4d >= -margin
            && x * p.P5x + y * p.P5y + z * p.P5z + p.P5d >= -margin;
        float dist = (x - p.CamPosX) * p.CamFwdX + (y - p.CamPosY) * p.CamFwdY + (z - p.CamPosZ) * p.CamFwdZ;
        if (visible && dist > 0f)
        {
            // Compacted: the cut fills the front of the arrays, so the sort only needs a prefix (SortCountFor).
            int qDist = (int)(dist * p.DistScale);
            int slot = Atomic.Add(ref drawnCount[0], 1);
            outDistances[slot] = p.DistMax - (qDist > p.DistMax ? p.DistMax : qDist);
            outIndices[slot] = i;
        }
    }

    /// <summary>
    /// <see cref="CullAndDistanceLodKernel"/> over a paged pool (LodLayout.InCutPaged): slot i is drawn when it holds a
    /// node (parent slot != -2), its parent is too big (or it is a root), and it is small enough (leaves: size 0) or its
    /// children's chunk is not resident - then it stands in for them and, when it is on screen, raises that chunk's
    /// want flag (detail behind the camera is not streamed until the camera turns to it).
    /// </summary>
    private static void CullAndDistanceLodPagedKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> packedData,
        ArrayView1D<int, Stride1D.Dense> outDistances,
        ArrayView1D<int, Stride1D.Dense> outIndices,
        ArrayView1D<int, Stride1D.Dense> parentSlot,
        ArrayView1D<float, Stride1D.Dense> lodBounds,
        ArrayView1D<float, Stride1D.Dense> lodSize,
        ArrayView1D<int, Stride1D.Dense> drawnCount,
        ArrayView1D<int, Stride1D.Dense> childChunk,
        ArrayView1D<int, Stride1D.Dense> chunkPage,
        ArrayView1D<int, Stride1D.Dense> want,
        CullParams p)
    {
        int i = index;
        if (i >= p.SplatCount) return;
        int parent = parentSlot[i];
        float parentPx = parent >= 0 ? LodPixelSize(parent, lodBounds, lodSize, p) : 1e6f;
        bool take = parent != -2 && parentPx > p.LodTau;
        int wantChunk = -1;
        float selfPx = 0f;
        if (take)
        {
            selfPx = LodPixelSize(i, lodBounds, lodSize, p);
            if (selfPx > p.LodTau)
            {
                int cc = childChunk[i];
                if (cc >= 0 && chunkPage[cc] >= 0) take = false;   // its children are resident: they draw
                else wantChunk = cc;
            }
        }
        if (!take) return;   // no entry (the prefix was filled with sentinels)
        int o = i * FloatsPerSplat;
        float x = packedData[o], y = packedData[o + 1], z = packedData[o + 2];
        float s0 = packedData[o + 6], s1 = packedData[o + 7], s2 = packedData[o + 8];
        float sMax = s0 > s1 ? s0 : s1;
        if (s2 > sMax) sMax = s2;
        float margin = sMax * 3f;
        bool visible = packedData[o + 9] > 0f
            && x * p.P0x + y * p.P0y + z * p.P0z + p.P0d >= -margin
            && x * p.P1x + y * p.P1y + z * p.P1z + p.P1d >= -margin
            && x * p.P2x + y * p.P2y + z * p.P2z + p.P2d >= -margin
            && x * p.P3x + y * p.P3y + z * p.P3z + p.P3d >= -margin
            && x * p.P4x + y * p.P4y + z * p.P4z + p.P4d >= -margin
            && x * p.P5x + y * p.P5y + z * p.P5z + p.P5d >= -margin;
        float dist = (x - p.CamPosX) * p.CamFwdX + (y - p.CamPosY) * p.CamFwdY + (z - p.CamPosZ) * p.CamFwdZ;
        if (visible && dist > 0f)
        {
            int qDist = (int)(dist * p.DistScale);
            int slot = Atomic.Add(ref drawnCount[0], 1);
            outDistances[slot] = p.DistMax - (qDist > p.DistMax ? p.DistMax : qDist);
            outIndices[slot] = i;
            // Priorities in 1/16 px: a wanted chunk by the size of the node standing in for it, a page by its drawn
            // nodes' largest parent - the stand-in that would show if it were evicted (GpuLodPager weighs the two).
            if (wantChunk >= 0) Atomic.Max(ref want[wantChunk], 1 + (int)XMath.Min(selfPx * 16f, 1e8f));
            Atomic.Max(ref want[p.LodChunkCount + i / p.LodPageNodes], 1 + (int)XMath.Min(parentPx * 16f, 1e8f));
        }
    }

    /// <summary>LodTree.PixelSize on the GPU: LOD size x focal / max(distance to the bounding sphere, 0.1).</summary>
    static float LodPixelSize(int i, ArrayView1D<float, Stride1D.Dense> bounds, ArrayView1D<float, Stride1D.Dense> size, CullParams p)
    {
        float dx = bounds[i * 4] - p.CamPosX, dy = bounds[i * 4 + 1] - p.CamPosY, dz = bounds[i * 4 + 2] - p.CamPosZ;
        float d = XMath.Sqrt(dx * dx + dy * dy + dz * dz) - bounds[i * 4 + 3];
        return size[i] * p.FocalLength / XMath.Max(d, 0.1f);
    }

    // ═══════════════════════════════════════════════════════════
    //  Frustum Plane Extraction — Gribb-Hartmann method
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Extracts 6 normalized world-space frustum planes from the MVP matrix.
    /// Uses row-vector convention (C# System.Numerics): clip = worldPos * MVP.
    /// Plane equation: a*x + b*y + c*z + d >= 0 for points inside the frustum.
    /// WebGPU clip-space Z=[0,1]: near=row3, far=row4-row3, others use row4±rowN.
    /// </summary>
    internal static CullParams BuildCullParams(Matrix4x4 mvp, Vector3 camPos, Vector3 camFwd, int splatCount,
        float distScale = 10000f, int distMax = int.MaxValue,
        float focalLength = 1000f, float minScreenSize = 0.3f)
    {
        // GpuMatrix4x4.FromMatrix4x4 transposes .NET's row-major (v*M) to GPU column-major (M*v).
        // GPU row i = .NET column i, giving clip = gm * worldPos (column-vector convention).
        // Gribb-Hartmann uses the ROWS of this GPU matrix:
        //   gm.row0 → clip.x,  gm.row1 → clip.y,  gm.row2 → clip.z,  gm.row3 → clip.w
        var gm = GpuMatrix4x4.FromMatrix4x4(mvp);

        // Read GPU rows (each row encodes one clip-space component)
        float r0x = gm.R00, r0y = gm.R01, r0z = gm.R02, r0w = gm.R03; // clip.x axis
        float r1x = gm.R10, r1y = gm.R11, r1z = gm.R12, r1w = gm.R13; // clip.y axis
        float r2x = gm.R20, r2y = gm.R21, r2z = gm.R22, r2w = gm.R23; // clip.z axis
        float r3x = gm.R30, r3y = gm.R31, r3z = gm.R32, r3w = gm.R33; // clip.w axis

        var p = new CullParams
        {
            CamPosX = camPos.X, CamPosY = camPos.Y, CamPosZ = camPos.Z,
            CamFwdX = camFwd.X, CamFwdY = camFwd.Y, CamFwdZ = camFwd.Z,
            SplatCount = splatCount,
            DistScale = distScale,
            DistMax = distMax,
            FocalLength = focalLength,
            MinScreenSize = minScreenSize,
        };

        static void SetPlane(ref float px, ref float py, ref float pz, ref float pd,
            float ax, float ay, float az, float aw)
        {
            float len = MathF.Sqrt(ax * ax + ay * ay + az * az);
            if (len > 1e-8f) { ax /= len; ay /= len; az /= len; aw /= len; }
            px = ax; py = ay; pz = az; pd = aw;
        }

        // Gribb-Hartmann planes (column-vector convention, WebGPU Z=[0,1])
        // plane test: a*x + b*y + c*z + d >= 0 for points inside the frustum
        SetPlane(ref p.P0x, ref p.P0y, ref p.P0z, ref p.P0d, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w); // Left   (clip.x + clip.w >= 0)
        SetPlane(ref p.P1x, ref p.P1y, ref p.P1z, ref p.P1d, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w); // Right  (-clip.x + clip.w >= 0)
        SetPlane(ref p.P2x, ref p.P2y, ref p.P2z, ref p.P2d, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w); // Bottom (clip.y + clip.w >= 0)
        SetPlane(ref p.P3x, ref p.P3y, ref p.P3z, ref p.P3d, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w); // Top    (-clip.y + clip.w >= 0)
        SetPlane(ref p.P4x, ref p.P4y, ref p.P4z, ref p.P4d, r2x,        r2y,        r2z,        r2w);        // Near   (clip.z >= 0)
        SetPlane(ref p.P5x, ref p.P5y, ref p.P5z, ref p.P5d, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w); // Far    (clip.w - clip.z >= 0)
        return p;
    }

    // ═══════════════════════════════════════════════════════════
    //  Upload
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Upload packed splat data from a GPU-resident buffer (transfer ownership, no CPU copy).
    /// </summary>
    public async Task UploadFromGpuBufferAsync(MemoryBuffer1D<float, Stride1D.Dense> packedBuf, int splatCount)
    {
        DisposeBuffers();

        _splatCount = splatCount;
        if (_splatCount == 0) return;

        var accelerator = _gpu.WebGPUAccelerator;

        _packedDataBuf = packedBuf;
        _indicesBuf = accelerator.Allocate1D<int>(_splatCount);
        _distanceBuf = accelerator.Allocate1D<int>(_splatCount);

        EnsureRadixSort(accelerator, _splatCount);

        await accelerator.SynchronizeAsync();

        _lastSortVisibleCount = splatCount;
        ResetSortState();
        Console.WriteLine($"[GpuSorter] GPU-resident upload: {_splatCount:N0} splats (ownership transferred, zero copies)");
    }

    /// <summary>Upload scene data from CPU to GPU buffers.</summary>
    public async Task UploadAsync(GaussianScene scene)
    {
        DisposeBuffers();

        _splatCount = scene.Count;
        if (_splatCount == 0) return;

        var accelerator = _gpu.WebGPUAccelerator;

        var packedData = new float[_splatCount * FloatsPerSplat];
        for (int i = 0; i < _splatCount; i++)
        {
            ref var g = ref scene.Gaussians[i];
            var color = g.BaseColor;
            var scale = g.Scale;
            int o = i * FloatsPerSplat;
            packedData[o + 0] = g.Position.X;
            packedData[o + 1] = g.Position.Y;
            packedData[o + 2] = g.Position.Z;
            packedData[o + 3] = Math.Clamp(color.X, 0f, 1f);
            packedData[o + 4] = Math.Clamp(color.Y, 0f, 1f);
            packedData[o + 5] = Math.Clamp(color.Z, 0f, 1f);
            packedData[o + 6] = scale.X;
            packedData[o + 7] = scale.Y;
            packedData[o + 8] = scale.Z;
            packedData[o + 9] = g.Opacity;
            // Gaussian3D.Rotation normalizes and orders (x, y, z, w); PLY stores rot_0 as w.
            var q = g.Rotation;
            packedData[o + 10] = q.X;
            packedData[o + 11] = q.Y;
            packedData[o + 12] = q.Z;
            packedData[o + 13] = q.W;
        }

        _packedDataBuf = accelerator.Allocate1D(packedData);
        _indicesBuf = accelerator.Allocate1D<int>(_splatCount);
        _distanceBuf = accelerator.Allocate1D<int>(_splatCount);

        EnsureRadixSort(accelerator, _splatCount);

        await accelerator.SynchronizeAsync();

        _lastSortVisibleCount = _splatCount;
        ResetSortState();
        Console.WriteLine($"[GpuSorter] Uploaded {_splatCount:N0} splats");
    }

    /// <summary>Sort again at the next chance even if the camera has not moved: the splats changed (an edit),
    /// so the current order's packed vertices are stale. An in-flight sort is left to finish.</summary>
    public void RequestResort()
    {
        _sortPending = true;
        _lastSortedMvp.M11 = float.NaN;
    }

    private void ResetSortState()
    {
        _prevFrameCameraPos = new Vector3(float.NaN);
        _prevFrameCameraFwd = new Vector3(float.NaN);
        _syncTask = null;    // Abandon any in-flight sort (buffers being disposed)
        _lastSortTicks = 0;  // Allow immediate first sort (now - 0 >> 50ms)
        _sortPending = true;
        _lastSortedMvp.M11 = float.NaN;
        _smoothedVelocity = 0f;
    }

    /// <summary>
    /// Update camera velocity tracking without running cull/sort.
    /// Used in stochastic render mode where sort is not needed.
    /// </summary>
    public void UpdateVelocity(Vector3 camPos, Vector3 camFwd)
    {
        float currentVelocity = 0f;
        if (!float.IsNaN(_prevFrameCameraPos.X))
        {
            currentVelocity = Vector3.DistanceSquared(camPos, _prevFrameCameraPos)
                            + Vector3.DistanceSquared(camFwd, _prevFrameCameraFwd);
        }
        _prevFrameCameraPos = camPos;
        _prevFrameCameraFwd = camFwd;
        _smoothedVelocity = _smoothedVelocity * (1f - VelocitySmoothing) + currentVelocity * VelocitySmoothing;
    }

    /// <summary>GPU kernel: fill index buffer with identity [0, 1, 2, ..., N-1].</summary>
    private static void IdentityFillKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        output[index] = index;
    }

    /// <summary>Fill _indicesBuf with identity indices for stochastic pack-at-upload.</summary>
    public async Task FillIdentityIndicesAsync()
    {
        if (_indicesBuf == null || _splatCount == 0) return;
        var accelerator = _gpu.WebGPUAccelerator;
        _identityFillKernel ??= accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView1D<int, Stride1D.Dense>>(IdentityFillKernel);
        _identityFillKernel(_splatCount, _indicesBuf.View);
        await accelerator.SynchronizeAsync();
    }

    // ═══════════════════════════════════════════════════════════
    //  Sort
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Frustum-cull and radix-sort splats by camera depth. Fully synchronous — no GPU readback.
    /// Returns (packedDataBuf, sortedIndicesBuf, sortRan, visibleCount).
    /// sortRan=true means the vertex buffer must be repacked this frame.
    /// sortRan=false means the caller can skip pack (vertex buffer is still valid from last sort).
    /// visibleCount = _splatCount (all slots, culled sentinels are discarded by pack/vert shaders).
    /// Culled splats get sentinel keys (-1 / idx=-1) and sort LAST.
    /// </summary>
    public (MemoryBuffer1D<float, Stride1D.Dense>?, MemoryBuffer1D<int, Stride1D.Dense>?, bool sortRan, int visibleCount)
        Sort(CameraParams camera, Matrix4x4 mvp)
    {
        if (_splatCount == 0 || (_packedDataBuf == null && _compactRows == null) || _indicesBuf == null)
            return (_packedDataBuf, _indicesBuf, false, _lastSortVisibleCount);

        var camPos = camera.Position;
        var camFwd = camera.Forward;

        // Per-frame velocity: measured against previous frame for accurate _smoothedVelocity.
        float currentVelocity = 0f;
        if (!float.IsNaN(_prevFrameCameraPos.X))
        {
            float posDelta = Vector3.DistanceSquared(camPos, _prevFrameCameraPos);
            float fwdDelta = Vector3.DistanceSquared(camFwd, _prevFrameCameraFwd);
            currentVelocity = posDelta + fwdDelta;
        }
        _prevFrameCameraPos = camPos;
        _prevFrameCameraFwd = camFwd;

        UpdateLodBudget();

        // ── In-flight GPU sort check ──
        // Only one sort is submitted at a time. While the GPU is sorting, we render with
        // the stale vertex buffer — no queue backpressure, no blocking CPU wait.
        bool sortJustDone = false;
        if (_syncTask != null)
        {
            if (!_syncTask.IsCompleted)
            {
                // Sort still running — update velocity for adaptive-res, return stale results.
                _smoothedVelocity = _smoothedVelocity * (1f - VelocitySmoothing) + currentVelocity * VelocitySmoothing;
                return (_packedDataBuf, _indicesBuf, false, _lastSortVisibleCount);
            }
            // Sort completed this frame — signal caller to repack with new indices.
            // Do NOT start a new sort this same frame: the pack pass (submitted after Sort()
            // returns) and a new sort (which would write _indicesBuf) would conflict in the queue.
            _syncTask = null;
            sortJustDone = true;
        }

        _smoothedVelocity = _smoothedVelocity * (1f - VelocitySmoothing) + currentVelocity * VelocitySmoothing;

        if (SortInvalidation.NeedsResort(currentVelocity, _lastSortedMvp, mvp))
            _sortPending = true;

        // On the frame sort just completed: return sortRan=true so pack runs, skip new sort.
        if (sortJustDone)
            return (_packedDataBuf, _indicesBuf, true, _lastSortVisibleCount);

        // ── Rate gate: 50ms minimum between sort submissions ──
        // Prevents thrashing on fast GPUs. On slow GPUs, _syncTask completion is the natural limiter.
        long now = Stopwatch.GetTimestamp();
        if (!_sortPending || (now - _lastSortTicks) < Stopwatch.Frequency / 20)
            return (_packedDataBuf, _indicesBuf, false, _lastSortVisibleCount);

        _sortPending = false;
        _lastSortTicks = now;
        _lastSortedMvp = mvp;

        var accelerator = _gpu.WebGPUAccelerator;

        _cullDistanceKernel ??= accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>,
            CullParams>(CullAndDistanceKernel);

        // ── Step 1: Frustum cull + depth quantize (all N slots, sentinels for culled splats) ──
        float distScale = Use16BitSort ? 500f : 10000f;
        int distMax = Use16BitSort ? 65534 : int.MaxValue;
        float focalLength = MathF.Max(camera.FocalX, camera.FocalY);
        var cullParams = BuildCullParams(mvp, camPos, camFwd, _splatCount, distScale, distMax,
            LodFocalOverride > 0f && _lodParent != null ? LodFocalOverride : focalLength,
            LodCullPixels);
        if (_lodParent != null)
        {
            cullParams.LodLeafCount = _lodLeafCount;
            cullParams.LodTau = LodTau;
            _cullDistanceLodKernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                CullParams>(CullAndDistanceLodKernel);
            _lodDrawnCount ??= accelerator.Allocate1D<int>(1);
            _lodDrawnCount.MemSetToZero();
            // The LOD culls write the cut COMPACTED to the front; the sort covers only a prefix sized from the last
            // count, which must hold sentinels where no entry lands (stale entries would sort into the cut).
            _lodSortCount = SortCountFor(LodDrawn, _splatCount);
            _fillInt ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, int, int>(LodPageKernels.FillKernel);
            _fillInt(_lodSortCount, _distanceBuf!.View, 0, -1);
            _fillInt(_lodSortCount, _indicesBuf.View, 0, -1);
            if (_lodPaged)
            {
                _cullDistanceLodPagedKernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                    CullParams>(CullAndDistanceLodPagedKernel);
                cullParams.LodPageNodes = _lodPageNodes;
                cullParams.LodChunkCount = _lodChunkCount;
                _lodWant!.View.SubView(0, _lodChunkCount + _lodPages).MemSetToZero();
                _cullDistanceLodPagedKernel(_splatCount, _packedDataBuf!.View, _distanceBuf!.View, _indicesBuf.View,
                    _lodParent.View, _lodBounds!.View, _lodSize!.View, _lodDrawnCount.View, _lodChildChunk!.View,
                    _lodChunkPage!.View, _lodWant.View, cullParams);
            }
            else
            _cullDistanceLodKernel(_splatCount, _packedDataBuf!.View, _distanceBuf!.View, _indicesBuf.View,
                _lodParent.View, _lodBounds!.View, _lodSize!.View, _lodDrawnCount.View, cullParams);
        }
        else if (_compactRows != null)
        {
            _cullDistanceCompactKernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<uint, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, CullParams>(CullAndDistanceCompactKernel);
            _cullDistanceCompactKernel(_splatCount, _compactRows.View, _distanceBuf!.View, _indicesBuf.View, cullParams);
        }
        else
        _cullDistanceKernel(
            _splatCount,
            _packedDataBuf!.View,
            _distanceBuf!.View,
            _indicesBuf.View,
            cullParams);

        // ── Step 2: Radix sort ALL N pairs ──
        // High: 32-bit keys (4 passes). Standard/Fast: 16-bit keys (2 passes).
        // Keys ascend back to front; the -1 sentinels (culled) sort last.
        if (SkipSort)
        {
            // Diagnostic: skip sort, render in cull-kernel output order (unsorted).
            // If holes disappear, the sort is the problem. If holes persist, it's elsewhere.
            if (!_skipSortLogged)
            {
                Console.WriteLine($"[GpuSorter] DIAGNOSTIC: Sort SKIPPED — rendering {_splatCount:N0} splats unsorted");
                _skipSortLogged = true;
            }
        }
        else
        {
            // The cull kernel is in ILGPU's pending encoder and the sort is a raw submission: submit the
            // cull first or the sort runs on last frame's keys (see RemapGpuFencedAsync for that bug).
            accelerator.FlushPendingCommands();
            _radixSort!.Sort(_distanceBuf.GetGPUBuffer()!, _indicesBuf.GetGPUBuffer()!,
                _lodParent != null ? _lodSortCount : _splatCount, Use16BitSort ? 16 : 32);
        }

        // ── Diagnostic: one-time async readback to validate sort output ──
        if (!_sortValidated && !SkipSort)
        {
            _sortValidated = true;
            _ = ValidateSortOutputAsync();
        }

        // Non-blocking async wait — RAF loop continues at full rate while GPU sorts.
        // _syncTask.IsCompleted is polled each frame; sortRan=true fires on completion frame.
        _syncTask = accelerator.DefaultStream.SynchronizeAsync();
        // CPU transfer: one int - how many nodes the LOD cut drew - read when the GPU gets to it, never awaited here.
        if (_lodParent != null && _lodDrawnCount != null && _lodCountRead == null)
            _lodCountRead = _lodDrawnCount.CopyToHostAsync<int>(0, 1);
        // CPU transfer: one int a chunk - which chunks the paged cut wants loaded.
        if (_lodPaged && _lodWant != null && _lodWantRead == null)
            _lodWantRead = _lodWant.CopyToHostAsync<int>(0, _lodChunkCount + _lodPages);

        _lastSortVisibleCount = _splatCount;
        return (_packedDataBuf, _indicesBuf, false, _splatCount);
    }

    /// <summary>
    /// One-time async readback diagnostic: copies sort output from GPU and checks for
    /// duplicate indices, missing indices, out-of-range values, and sort-order violations.
    /// Fire-and-forget from Sort() — results printed to console.
    /// </summary>
    private async Task ValidateSortOutputAsync()
    {
        try
        {
            var accelerator = _gpu.WebGPUAccelerator;
            await accelerator.SynchronizeAsync();

            var indices = await _indicesBuf!.CopyToHostAsync<int>(0, _splatCount);
            var distances = await _distanceBuf!.CopyToHostAsync<int>(0, _splatCount);

            // Check 1: count unique vs duplicate indices
            var seen = new HashSet<int>(indices.Length);
            int dupes = 0, outOfRange = 0, negatives = 0;
            foreach (var idx in indices)
            {
                if (idx < -1 || idx >= _splatCount) outOfRange++;
                else if (idx == -1) negatives++;
                else if (!seen.Add(idx)) dupes++;
            }
            int missing = _splatCount - negatives - seen.Count;
            Console.WriteLine($"[SortValidation] N={_splatCount:N0}, unique={seen.Count:N0}, " +
                $"dupes={dupes:N0}, missing={missing:N0}, outOfRange={outOfRange:N0}, culled(idx=-1)={negatives:N0}");

            // Check 2: first 20 and last 20 distances — should be descending
            var sb = new System.Text.StringBuilder("[SortValidation] First 20 distances: ");
            for (int i = 0; i < Math.Min(20, _splatCount); i++) sb.Append($"{distances[i]} ");
            Console.WriteLine(sb.ToString());
            sb.Clear();
            sb.Append("[SortValidation] Last 20 distances: ");
            for (int i = Math.Max(0, _splatCount - 20); i < _splatCount; i++) sb.Append($"{distances[i]} ");
            Console.WriteLine(sb.ToString());

            // Check 3: count sort-order violations. Keys ascend (back to front) on the sorted bits.
            uint mask = Use16BitSort ? 0xFFFFu : 0xFFFFFFFFu;
            int violations = 0;
            for (int i = 1; i < _splatCount && violations < 100; i++)
                if (((uint)distances[i] & mask) < ((uint)distances[i - 1] & mask)) violations++;
            Console.WriteLine($"[SortValidation] Sort-order violations (asc): {violations}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[SortValidation] Error: {ex.Message}");
        }
    }

    private void DisposeBuffers()
    {
        _packedDataBuf?.Dispose(); _packedDataBuf = null;
        _compactRows?.Dispose(); _compactRows = null;
        _distanceBuf?.Dispose(); _distanceBuf = null;
        _indicesBuf?.Dispose(); _indicesBuf = null;
        _radixSort?.Dispose(); _radixSort = null;
        _lastSortVisibleCount = 0;
        ClearLod();
    }

    public void Dispose()
    {
        DisposeBuffers();
        _lodDrawnCount?.Dispose(); _lodDrawnCount = null;
    }

    void EnsureRadixSort(WebGPUAccelerator accelerator, int count)
    {
        var native = accelerator.NativeAccelerator;
        _radixSort ??= new GpuRadixSort(native.NativeDevice!, native.Queue!, accelerator);
        _radixSort.EnsureCapacity(count);
    }
}
