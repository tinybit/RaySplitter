#pragma once

#include "core/result.hpp"
#include "scene/scene.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace rs::io {

inline constexpr int kSceneSchemaVersion = 1;

/// Serializes a Scene into formatted JSON text.
[[nodiscard]] core::Result<std::string> serializeSceneToJson(const scene::Scene& scene);

/// Deserializes and validates a Scene from JSON text.
[[nodiscard]] core::Result<scene::Scene> deserializeSceneFromJson(std::string_view jsonText);

/// Atomically saves a Scene to disk (writes temp file in same directory, then renames).
[[nodiscard]] core::Result<void> saveSceneToFile(const scene::Scene& scene,
                                                 const std::filesystem::path& path);

/// Loads and validates a Scene from disk.
[[nodiscard]] core::Result<scene::Scene> loadSceneFromFile(const std::filesystem::path& path);

} // namespace rs::io
