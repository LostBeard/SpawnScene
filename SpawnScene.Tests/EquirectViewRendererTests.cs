using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using NUnit.Framework;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// EquirectViewRenderer (the GPU pass of the 360 import) against EquirectProjection.RenderView (the CPU reference, itself tested
/// against COLMAP's convention). White noise and odd sizes on purpose: a smooth panorama hides a seam that clamps instead of wrapping,
/// and even sizes never put a sample next to the seam (EquirectProjectionTests).
/// Run: <c>dotnet test SpawnScene.Tests -c Release --filter EquirectViewRenderer</c>
/// </summary>
public class EquirectViewRendererTests
{
    [Test]
    public void EveryRing10View_MatchesTheCpuReference()
    {
        const int W = 721, H = 361, Size = 49;
        const double Fov = 90;
        var rng = new Random(3);
        var packed = new int[W * H];
        var rgb = new float[W * H * 3];
        for (int p = 0; p < W * H; p++)
        {
            int r = rng.Next(256), g = rng.Next(256), b = rng.Next(256);
            packed[p] = r | (g << 8) | (b << 16) | (255 << 24);
            rgb[p * 3] = r; rgb[p * 3 + 1] = g; rgb[p * 3 + 2] = b;
        }

        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var accel = context.CreateCPUAccelerator(0);
        using var pano = accel.Allocate1D(packed);
        using var view = accel.Allocate1D<int>(Size * Size);
        var renderer = new EquirectViewRenderer(accel);

        foreach (var v in EquirectProjection.Ring10)
        {
            var rot = EquirectProjection.ViewRotation(v.HeadingDeg, v.PitchDeg);
            var cpu = EquirectProjection.RenderView(rgb, W, H, rot, Size, Fov);
            renderer.Render(pano.View, W, H, rot, Size, Fov, view.View);
            accel.Synchronize();
            var gpu = view.GetAsArray1D();
            int worst = 0, over1 = 0;
            for (int p = 0; p < Size * Size; p++)
                for (int c = 0; c < 3; c++)
                {
                    int g = (gpu[p] >> (8 * c)) & 0xFF;
                    int d = Math.Abs(g - (int)Math.Round(cpu[p * 3 + c]));
                    worst = Math.Max(worst, d);
                    if (d > 1) over1++;
                }
            TestContext.Out.WriteLine($"{v.Name}: worst |diff| {worst}, {over1} channel(s) off by more than 1");
            // f32 on the device vs f64 on the host: a sample a hair either side of a pixel boundary can blend differently on white
            // noise, so allow a handful of channels beyond 1 level, never a systematic shift.
            Assert.That(over1, Is.LessThanOrEqualTo(Size * Size * 3 / 500), $"{v.Name}: too many channels differ from the CPU reference");
            Assert.That(worst, Is.LessThanOrEqualTo(24), $"{v.Name}: a channel is far off the CPU reference");
            Assert.That((gpu[Size * Size / 2] >> 24) & 0xFF, Is.EqualTo(255), "alpha");
        }
    }
}
