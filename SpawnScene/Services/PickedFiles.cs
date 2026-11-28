using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using File = SpawnDev.SpawnJS.JSObjects.File;

namespace SpawnScene.Services;

/// <summary>
/// The browser's own File for something the user picked, found by name in any file input on the page (SpawnJS DOM calls, no
/// script). A picked photo or video is used as that File - stored, decoded or played by the browser - and never read into .NET:
/// Blazor's IBrowserFile stream would copy it into the managed heap (AGENTS.md Rule 4).
/// </summary>
public static class PickedFiles
{
    /// <summary>The picked File named <paramref name="name"/> (the caller disposes it), or null.</summary>
    public static File? Find(SpawnJSRuntime js, string name)
    {
        using var document = js.Get<Document>("document");
        using var inputs = document.QuerySelectorAll<HTMLInputElement>("input[type=file]");
        for (int i = 0; i < inputs.Length; i++)
        {
            using var input = inputs[i];
            using var files = input.Files;
            if (files == null) continue;
            for (int k = 0; k < files.Length; k++)
            {
                var f = files[k];
                if (f.Name == name) return f;
                f.Dispose();
            }
        }
        return null;
    }
}
