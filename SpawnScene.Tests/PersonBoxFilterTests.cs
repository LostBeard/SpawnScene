using NUnit.Framework;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// PersonBoxFilter against the boxes measured on real captures (D-FINE-S, bar 0.3, 384 px Ring10 views; 2026-12-01): every Moscow
/// operator box is kept, every Bigsur sea-rock / foam false box is dropped. Areas are the measured fractions of the view.
/// Run: <c>dotnet test SpawnScene.Tests -c Release --filter PersonBoxFilter</c>
/// </summary>
public class PersonBoxFilterTests
{
    const int V = 384;

    static bool KeepFraction(double fraction)
    {
        float side = (float)Math.Sqrt(fraction) * V;   // a square box of that area
        return PersonBoxFilter.Keep(side, side, V, V);
    }

    [TestCase(0.0875, TestName = "Moscow h000 partial hat (8.75%) kept")]
    [TestCase(0.0814, TestName = "Moscow h045 partial hat (8.14%) kept")]
    [TestCase(0.1161, TestName = "Moscow h045 hat + shoulder (11.61%) kept")]
    [TestCase(0.2972, TestName = "Moscow down view, the operator from above (29.72%) kept")]
    public void TheOperatorIsKept(double fraction) => Assert.That(KeepFraction(fraction), Is.True);

    [TestCase(0.0150, TestName = "Bigsur h180 sea rock, score 0.72 (1.50%) dropped")]
    [TestCase(0.0035, TestName = "Bigsur h180 foam (0.35%) dropped")]
    [TestCase(0.0007, TestName = "Bigsur h180 speck (0.07%) dropped")]
    [TestCase(0.0018, TestName = "Bigsur h180 rock (0.18%) dropped")]
    [TestCase(0.0023, TestName = "Bigsur h225 rock (0.23%) dropped")]
    public void FalseBoxesOnSceneryAreDropped(double fraction) => Assert.That(KeepFraction(fraction), Is.False);

    [Test]
    public void AnEmptyViewKeepsNothing() => Assert.That(PersonBoxFilter.Keep(10, 10, 0, 0), Is.False);
}
