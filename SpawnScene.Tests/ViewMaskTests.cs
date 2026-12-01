using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using NUnit.Framework;
using SpawnDev.ILGPU;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// ViewMask (Plans/operator-masking.md): the host sampler the masked unpack shader is checked against, and the ILGPU kernel that folds
/// a SAM logit plane into a view's bytes (run here on the CPU accelerator). Expectations from first principles: a constant mask samples
/// to itself at any view size; a view the mask's own size samples each byte exactly at its pixel centre; a half-masked view is 1 on
/// one side and 0 on the other; logits fold as max(old, round(255 sigmoid)) and never touch another view.
/// Run: <c>dotnet test SpawnScene.Tests -c Release --filter ViewMask</c>
/// </summary>
public class ViewMaskTests
{
    const int S = ViewMask.Size;

    [Test]
    public void AConstantMaskSamplesToItselfAtAnyViewSize()
    {
        var m = Enumerable.Repeat((byte)200, S * S).ToArray();
        foreach (var (w, h) in new[] { (960, 960), (100, 37), (1600, 1600) })
            for (int y = 0; y < h; y += Math.Max(1, h / 13))
                for (int x = 0; x < w; x += Math.Max(1, w / 13))
                    Assert.That(ViewMask.Sample(m, x, y, w, h), Is.EqualTo(200f / 255f).Within(1e-6f));
    }

    [Test]
    public void AViewOfTheMaskSizeReadsEachByteAtItsCentre()
    {
        var rng = new Random(7);
        var m = new byte[S * S];
        rng.NextBytes(m);
        for (int n = 0; n < 2000; n++)
        {
            int x = rng.Next(S), y = rng.Next(S);
            Assert.That(ViewMask.Sample(m, x, y, S, S), Is.EqualTo(m[y * S + x] / 255f).Within(1e-6f), $"({x},{y})");
        }
    }

    [Test]
    public void AHalfMaskIsOneOnItsSideAndZeroOnTheOther()
    {
        var m = new byte[S * S];
        for (int y = 0; y < S; y++) for (int x = 0; x < S / 2; x++) m[y * S + x] = 255;
        const int w = 960;
        Assert.That(ViewMask.Sample(m, 10, 500, w, w), Is.EqualTo(1f));
        Assert.That(ViewMask.Sample(m, w - 10, 500, w, w), Is.EqualTo(0f));
        float mid = ViewMask.Sample(m, w / 2, 500, w, w);
        Assert.That(mid, Is.GreaterThan(0f).And.LessThan(1f), "the edge is bilinear");
    }

    [Test]
    public void LogitsFoldAsTheMaxOfProbabilitiesIntoTheirOwnViewOnly()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        var rng = new Random(3);
        float[] L() => Enumerable.Range(0, S * S).Select(_ => (float)(rng.NextDouble() * 16 - 8)).ToArray();
        var l1 = L(); var l2 = L();
        using var store = a.Allocate1D<uint>(3L * ViewMask.WordsPerView);
        store.MemSetToZero();
        using var g1 = a.Allocate1D(l1);
        using var g2 = a.Allocate1D(l2);
        ViewMask.AddLogits(a, g1.View, store.View, 1);
        ViewMask.AddLogits(a, g2.View, store.View, 1);
        a.Synchronize();
        var words = store.GetAsArray1D();
        var bytes = new byte[words.Length * 4];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);
        int bad = 0;
        for (int i = 0; i < S * S; i++)
        {
            int want = Math.Max(ViewMask.ToByte(l1[i]), ViewMask.ToByte(l2[i]));
            if (Math.Abs(bytes[ViewMask.PixelsPerView + i] - want) > 1) bad++;   // exp may differ by an ulp between the kernel and the host
        }
        Assert.That(bad, Is.EqualTo(0), "view 1 = max of the two probability maps");
        Assert.That(bytes.Take(ViewMask.PixelsPerView).All(b => b == 0), "view 0 untouched");
        Assert.That(bytes.Skip(2 * ViewMask.PixelsPerView).All(b => b == 0), "view 2 untouched");
    }
}
