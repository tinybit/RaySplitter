#pragma once

#include "core/result.hpp"
#include "scene/framebuffer.hpp"

#include <cstdint>
#include <filesystem>
#include <span>

namespace rs::io {

/// Atomically writes a raw top-down RGBA8 image buffer to a PNG file on disk.
/// Uses UTF-8 safe std::filesystem::path streaming + sibling .tmp rename across all OSes.
[[nodiscard]] core::Result<void> saveRgba8ToPng(uint32_t width, uint32_t height,
                                                std::span<const uint8_t> rgba8,
                                                const std::filesystem::path& path);

/// Thread-safely snapshots a Framebuffer's RGBA8 image and atomically writes it to a PNG file.
[[nodiscard]] core::Result<void> saveFramebufferToPng(const scene::Framebuffer& framebuffer,
                                                      const std::filesystem::path& path);

} // namespace rs::io
