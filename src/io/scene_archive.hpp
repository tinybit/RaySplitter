#pragma once

#include "core/result.hpp"
#include "scene/scene.hpp"

#include <filesystem>

namespace rs::io {

/// Atomically saves `scene` into a self-contained `.raysplitter` ZIP archive containing:
/// - `scene.glb`: standard glTF 2.0 binary (meshes, embedded textures, PBR materials, lights,
///   camera, groups, and analytic primitive proxies)
/// - `environment.hdr` (or `.png`/`.jpg`): optional embedded environment map
/// - `studio.json`: compact RaySplitter studio metadata (RenderSettings, exact analytic primitive
///   overrides, camera look-at target, visibility, and physical light emitter extensions)
[[nodiscard]] core::Result<void> saveSceneArchiveToFile(const scene::Scene& scene,
                                                        const std::filesystem::path& path);

/// Loads a self-contained `.raysplitter` ZIP archive losslessly back into a `scene::Scene` with
/// zero external file dependencies.
[[nodiscard]] core::Result<scene::Scene>
loadSceneArchiveFromFile(const std::filesystem::path& path);

/// Returns true if `path` has the `.raysplitter` extension (case-insensitive).
[[nodiscard]] bool hasRaySplitterArchiveExtension(const std::filesystem::path& path);

/// Unified project saver dispatching `.raysplitter` archives vs legacy `.scene.json` by extension.
[[nodiscard]] core::Result<void> saveProjectToFile(const scene::Scene& scene,
                                                   const std::filesystem::path& path);

/// Unified project loader dispatching `.raysplitter` archives vs legacy `.scene.json` by extension.
[[nodiscard]] core::Result<scene::Scene> loadProjectFromFile(const std::filesystem::path& path);

} // namespace rs::io
