#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace rs::gfx {

struct TextureDimensions {
    uint32_t width = 0;
    uint32_t height = 0;
};

/// Computes aspect-preserving target dimensions clamped to `maxDim` on both axes.
/// Returns `{width, height}` unchanged when both dimensions already fit within `maxDim`.
[[nodiscard]] TextureDimensions computeClampedTextureSize(uint32_t width, uint32_t height,
                                                          uint32_t maxDim) noexcept;

/// Area-weighted box downsampler for previewing oversized (e.g. 8K/16K) CPU framebuffers or
/// textures on GPUs with smaller maximum 2D texture limits while leaving native buffers untouched.
[[nodiscard]] std::vector<uint8_t> downsampleRgba8Area(std::span<const uint8_t> src, uint32_t srcW,
                                                       uint32_t srcH, uint32_t dstW, uint32_t dstH);

} // namespace rs::gfx
