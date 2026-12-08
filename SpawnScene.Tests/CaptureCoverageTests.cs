using System.Numerics;
using NUnit.Framework;
using SpawnScene.Models;

namespace SpawnScene.Tests;

/// <summary>CaptureCoverage: photos' horizontal headings in 8 sectors relative to the first photo, clockwise from above
/// (+Y up), and the card's wording.</summary>
public class CaptureCoverageTests
{
    static CameraParams Facing(float degreesClockwise, float pitch = 0f)
    {
        // First photo looks down -Z; clockwise from above (+Y up) turns -Z toward +X.
        float a = degreesClockwise * MathF.PI / 180f;
        var f = Vector3.Normalize(new Vector3(MathF.Sin(a), pitch, -MathF.Cos(a)));
        return new CameraParams { Width = 100, Height = 100, FocalX = 100, FocalY = 100, CenterX = 50, CenterY = 50, Position = Vector3.Zero, Forward = f, Up = Vector3.UnitY };
    }

    [Test]
    public void SectorsRunClockwiseFromTheFirstPhoto()
    {
        var c = CaptureCoverage.FacingCounts(new[] { Facing(0), Facing(90), Facing(95), Facing(180), Facing(-90), Facing(20, 0.3f) })!;
        Assert.That(c, Is.EqualTo(new[] { 2, 0, 2, 0, 1, 0, 1, 0 }));   // ahead x2 (0, 20), right x2, back, left
        Assert.That(CaptureCoverage.Describe(c), Is.EqualTo("Few photos in every direction - take more all round"));
    }

    [Test]
    public void ThinDirectionsAreNamedNotOnlyEmptyOnes()
    {
        // hamamni-baths-like (2026-12-08): many photos ahead and ahead-left, one or two to the right, none behind.
        int[] c = { 10, 1, 2, 1, 0, 0, 3, 10 };
        Assert.That(CaptureCoverage.Describe(c),
            Is.EqualTo("Few or no photos face ahead-right, right, back-right, back, back-left of the first photo - take some there"));
        // Exactly at the bar: 3 everywhere reads as covered; one sector at 2 is named.
        Assert.That(CaptureCoverage.Describe(new[] { 3, 3, 3, 3, 3, 3, 3, 3 }), Is.EqualTo("Photos face every direction"));
        Assert.That(CaptureCoverage.Describe(new[] { 3, 3, 3, 3, 2, 3, 3, 3 }),
            Is.EqualTo("Few or no photos face back of the first photo - take some there"));
    }

    [Test]
    public void CardShortLineAndCompassCells()
    {
        Assert.That(CaptureCoverage.Short(new[] { 10, 1, 2, 1, 0, 0, 3, 10 }), Is.EqualTo("Gaps in 5 of 8 directions"));
        Assert.That(CaptureCoverage.Short(new[] { 4, 4, 4, 4, 4, 4, 4, 4 }), Is.EqualTo("Photos face every direction"));
        Assert.That(CaptureCoverage.Short(new[] { 2, 2, 2, 2, 2, 2, 2, 2 }), Is.EqualTo("Few photos in every direction"));
        Assert.That(CaptureCoverage.Short(new[] { 9, 1, 0, 0, 0, 0, 0, 1 }), Is.Null, "front-facing: no line");
        // Every line fits the card's ~35 characters.
        foreach (var c in new[] { new[] { 10, 1, 2, 1, 0, 0, 3, 10 }, new[] { 4, 4, 4, 4, 4, 4, 4, 4 }, new[] { 2, 2, 2, 2, 2, 2, 2, 2 } })
            Assert.That(CaptureCoverage.Short(c)!.Length, Is.LessThanOrEqualTo(35));
        // The 8 sectors take the 8 outer cells of the compass, clockwise from top centre (ahead), right of it = ahead-right.
        var cells = Enumerable.Range(0, 8).Select(CaptureCoverage.CompassCell).ToList();
        Assert.That(cells.Distinct().Count(), Is.EqualTo(8));
        Assert.That(cells, Does.Not.Contain((1, 1)));
        Assert.That(cells[0], Is.EqualTo((1, 0)));
        Assert.That(cells[2], Is.EqualTo((2, 1)), "right is to the right");
        Assert.That(cells[4], Is.EqualTo((1, 2)), "back is at the bottom");
    }

    [Test]
    public void AllRoundAndFrontOnlyCaptures()
    {
        var round = Enumerable.Range(0, 32).Select(k => Facing(k * 11.25f)).ToList();   // 4 a sector
        Assert.That(CaptureCoverage.Describe(CaptureCoverage.FacingCounts(round)!), Is.EqualTo("Photos face every direction"));
        var thinRound = Enumerable.Range(0, 16).Select(k => Facing(k * 22.5f)).ToList();   // 2 a sector: all thin
        Assert.That(CaptureCoverage.Describe(CaptureCoverage.FacingCounts(thinRound)!), Is.EqualTo("Few photos in every direction - take more all round"));
        var front = new[] { Facing(0), Facing(10), Facing(-15), Facing(30) };
        Assert.That(CaptureCoverage.Describe(CaptureCoverage.FacingCounts(front)!), Is.Null, "a front-facing capture's gaps are not news");
        Assert.That(CaptureCoverage.FacingCounts(new[] { Facing(0) }), Is.Null);
    }
}
