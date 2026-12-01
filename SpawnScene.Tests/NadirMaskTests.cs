using NUnit.Framework;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// NadirMask (&amp;nadirmask=D, the host oracle of the masked unpack shader). Expectations come from plain pinhole geometry, not from the
/// matrix the production code builds: a down view's centre looks straight down, its corner of a 90-degree view is atan(sqrt 2) = 54.7
/// degrees off it; a horizon view's row y looks atan((y + 0.5 - cy) / f) below the horizon; and the cap does not depend on heading.
/// Run: <c>dotnet test SpawnScene.Tests -c Release --filter NadirMask</c>
/// </summary>
public class NadirMaskTests
{
    const int Size = 960;

    static CameraParams View(double heading, double pitch) => new()
    {
        Width = Size, Height = Size,
        FocalX = (float)EquirectProjection.FocalForFov(Size, 90), FocalY = (float)EquirectProjection.FocalForFov(Size, 90),
        CenterX = Size / 2f, CenterY = Size / 2f,
        RigViewFromPano = EquirectProjection.ViewRotation(heading, pitch),
    };

    static float W(CameraParams cam, int x, int y, float cap)
    {
        var (lo, hi) = NadirMask.Cosines(cap);
        return NadirMask.Weight(NadirMask.PanoFromPixel(cam)!, x, y, lo, hi);
    }

    [Test]
    public void DownViewCentreIsMaskedAndItsCornerIsNot()
    {
        var down = View(0, -90);
        Assert.That(W(down, Size / 2, Size / 2, 30f), Is.EqualTo(0f), "straight down");
        Assert.That(W(down, 0, 0, 30f), Is.EqualTo(1f), "the corner is 54.7 deg off straight down");
        Assert.That(W(down, 0, 0, 60f), Is.EqualTo(0f), "...and inside a 60 deg cap");
    }

    [Test]
    public void HorizonViewRowsFollowTheirAngleBelowTheHorizon()
    {
        var cam = View(0, 0);
        double f = cam.FocalY;
        foreach (float cap in new[] { 20f, 40f, 60f })
            for (int y = Size / 2; y < Size; y += 7)
            {
                double below = Math.Atan((y + 0.5 - cam.CenterY) / f) * 180 / Math.PI;   // centre column: no sideways component
                double offDown = 90 - below;
                float w = W(cam, Size / 2, y, cap);
                if (offDown < cap - NadirMask.FeatherDeg - 1e-3) Assert.That(w, Is.EqualTo(0f).Within(1e-5), $"cap {cap}, row {y}: {offDown:F3} deg off down");
                else if (offDown > cap + NadirMask.FeatherDeg + 1e-3) Assert.That(w, Is.EqualTo(1f).Within(1e-5), $"cap {cap}, row {y}: {offDown:F3} deg off down");
                else Assert.That(w, Is.InRange(0f, 1f));
            }
    }

    [Test]
    public void TheCapDoesNotDependOnHeading()
    {
        for (int k = 1; k < 8; k++)
            for (int y = 0; y < Size; y += 61)
                for (int x = 0; x < Size; x += 61)
                    Assert.That(W(View(45 * k, -30), x, y, 45f), Is.EqualTo(W(View(0, -30), x, y, 45f)).Within(1e-5), $"heading {45 * k}, ({x},{y})");
    }

    [Test]
    public void TheEdgeIsSoftAndHalfAtTheCap()
    {
        // Centre column of the horizon view: find the row exactly 'cap' degrees off down and check the weight there is 1/2.
        var cam = View(0, 0);
        float cap = 50f;
        double below = 90 - cap;
        double y = cam.CenterY + Math.Tan(below * Math.PI / 180) * cam.FocalY - 0.5;
        // the nearest pixel row's own angle, and the smoothstep's value there
        int yi = (int)Math.Round(y);
        double offDown = 90 - Math.Atan((yi + 0.5 - cam.CenterY) / cam.FocalY) * 180 / Math.PI;
        Assert.That(Math.Abs(offDown - cap), Is.LessThan(0.1), "a row within 0.1 deg of the cap");
        Assert.That(W(cam, Size / 2, yi, cap), Is.EqualTo(0.5f).Within(0.1f));
    }

    [Test]
    public void AnOrdinaryPhotoHasNoMatrix()
    {
        var cam = View(0, 0);
        cam.RigViewFromPano = null;
        Assert.That(NadirMask.PanoFromPixel(cam), Is.Null);
    }
}
