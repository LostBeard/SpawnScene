namespace SpawnScene.Services;

/// <summary>
/// The feature extractor or matcher FAULTED (an exception from the model, the GPU or our own code), as opposed to running and
/// finding no matches. Thrown by <see cref="ImageImportService.ImportFromImagesAsync"/>.
///
/// The multi-view pipeline has deliberate fallbacks for photos that do not match (overlap: an even spread; SfM: DAv3
/// extrinsics). Those fallbacks must NOT catch this: on 2026-11-27 an ML upgrade made the RaCo-ALIKED extractor throw on every
/// photo (GridSample padding_mode 'border' unsupported), the import swallowed it as "0 pairs matched", and Generate quietly
/// placed 9 of hamamni-baths' 59 photos (57 before) and saved the scene as if the photos were the problem. A fault fails the
/// generate with its own message instead. Catch sites: <c>catch (Exception ex) when (ex is not FeatureMatchingException)</c>.
/// </summary>
public sealed class FeatureMatchingException : Exception
{
    public FeatureMatchingException(string message, Exception inner) : base(message, inner) { }
}
