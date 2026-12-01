namespace SpawnScene.Services;

/// <summary>
/// Which D-FINE person boxes PersonMasks hands to SAM. The operator of a 360 camera is LARGE in the views that see him; COCO person
/// boxes on distant scenery are small. Measured 2026-12-01 (offline, D-FINE-S at bar 0.3, Ring10 views): Moscow360Metro's operator
/// 8.1-11.6% of a view (his partial hat at a view's edge) and 29.7% (his body in the down view); Bigsur360Stills (no person at all)
/// gave false boxes on sea rocks / foam of 0.07-1.5% at scores up to 0.72. So a box must cover <see cref="MinAreaFraction"/> of the
/// view: 3% sits ~2.7x above the largest false box and ~2.7x below the smallest operator box. A distant passer-by (small) is not
/// masked - the target is the operator, who is in every frame and trains in as a ghost.
/// </summary>
public static class PersonBoxFilter
{
    /// <summary>Minimum box area as a fraction of the view (<c>&amp;personminarea=X</c>).</summary>
    public static float MinAreaFraction { get; set; } = 0.03f;

    /// <summary>Whether a person box of <paramref name="boxW"/> x <paramref name="boxH"/> pixels in a <paramref name="viewW"/> x
    /// <paramref name="viewH"/> view is big enough to prompt SAM.</summary>
    public static bool Keep(float boxW, float boxH, int viewW, int viewH) =>
        viewW > 0 && viewH > 0 && boxW * boxH >= MinAreaFraction * viewW * viewH;
}
