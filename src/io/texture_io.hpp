#pragma once

#include "core/result.hpp"
#include "scene/texture.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace rs::io {

/// Loads a 2D image from disk (PNG, JPG, TGA, BMP, PSD, GIF, or Radiance .hdr) into a Texture.
/// If `colorSpace == HdrFloat` (or the file is a Radiance .hdr), decodes float32 linear RGB;
/// otherwise decodes 8-bit RGBA8.
[[nodiscard]] core::Result<scene::Texture>
loadTextureFromFile(const std::filesystem::path& path,
                    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb);

/// Loads an equirectangular environment map from disk, automatically choosing `HdrFloat` for
/// Radiance `.hdr` images and `Srgb` for LDR images (PNG/JPG).
[[nodiscard]] core::Result<scene::Texture>
loadEnvironmentMapFromFile(const std::filesystem::path& path);

/// Decodes a texture from an in-memory image buffer (e.g. embedded `.glb` or base64 glTF URI).
[[nodiscard]] core::Result<scene::Texture>
loadTextureFromMemory(std::span<const uint8_t> bytes, scene::TextureColorSpace colorSpace,
                      std::string name = {});

} // namespace rs::io
