#include "scene/texture.hpp"

#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace rs::scene {

namespace {

constexpr float kInv255 = 1.0f / 255.0f;

[[nodiscard]] std::array<float, 256> buildSrgbToLinearLut() noexcept {
    std::array<float, 256> lut{};
    for (size_t i = 0; i < 256; ++i) {
        const double c = static_cast<double>(i) / 255.0;
        const double linear = (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
        lut[i] = static_cast<float>(linear);
    }
    return lut;
}

[[nodiscard]] const std::array<float, 256>& srgbToLinearLut() noexcept {
    static const std::array<float, 256> kLut = buildSrgbToLinearLut();
    return kLut;
}

[[nodiscard]] inline float wrapUnit(float x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    float wrapped = x - std::floor(x);
    if (wrapped >= 1.0f || wrapped < 0.0f) {
        wrapped = 0.0f;
    }
    return wrapped;
}

[[nodiscard]] inline uint32_t wrapIndex(int64_t idx, uint32_t dim) noexcept {
    const int64_t d = static_cast<int64_t>(dim);
    int64_t r = idx % d;
    if (r < 0) {
        r += d;
    }
    return static_cast<uint32_t>(r);
}

[[nodiscard]] inline glm::vec4 fetchTexel(const Texture& tex, uint32_t x, uint32_t y) noexcept {
    const size_t pixelIdx =
        static_cast<size_t>(y) * static_cast<size_t>(tex.width) + static_cast<size_t>(x);
    if (tex.colorSpace == TextureColorSpace::HdrFloat) {
        const size_t base = pixelIdx * 3u;
        return glm::vec4{tex.rgbFloat[base + 0u], tex.rgbFloat[base + 1u], tex.rgbFloat[base + 2u],
                         1.0f};
    }

    const size_t base = pixelIdx * 4u;
    const float alpha = static_cast<float>(tex.rgba8[base + 3u]) * kInv255;
    if (tex.colorSpace == TextureColorSpace::Srgb) {
        const auto& lut = srgbToLinearLut();
        return glm::vec4{lut[tex.rgba8[base + 0u]], lut[tex.rgba8[base + 1u]],
                         lut[tex.rgba8[base + 2u]], alpha};
    }

    return glm::vec4{static_cast<float>(tex.rgba8[base + 0u]) * kInv255,
                     static_cast<float>(tex.rgba8[base + 1u]) * kInv255,
                     static_cast<float>(tex.rgba8[base + 2u]) * kInv255, alpha};
}

} // namespace

bool Texture::valid() const noexcept {
    if (width == 0u || height == 0u) {
        return false;
    }
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    const size_t channels = isHdr() ? 3u : 4u;
    if (w > std::numeric_limits<size_t>::max() / h) {
        return false;
    }
    const size_t pixelCount = w * h;
    if (pixelCount > std::numeric_limits<size_t>::max() / channels) {
        return false;
    }
    const size_t required = pixelCount * channels;
    return isHdr() ? (rgbFloat.size() >= required) : (rgba8.size() >= required);
}

glm::vec4 Texture::sampleBilinear(glm::vec2 uv) const noexcept {
    if (!valid()) {
        return glm::vec4{0.0f, 0.0f, 0.0f, 1.0f};
    }

    const float u = wrapUnit(uv.x);
    const float v = wrapUnit(uv.y);

    const float fx = u * static_cast<float>(width) - 0.5f;
    const float fy = v * static_cast<float>(height) - 0.5f;

    const int64_t ix0 = static_cast<int64_t>(std::floor(fx));
    const int64_t iy0 = static_cast<int64_t>(std::floor(fy));
    const float tx = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(iy0), 0.0f, 1.0f);

    const uint32_t ux0 = wrapIndex(ix0, width);
    const uint32_t ux1 = wrapIndex(ix0 + 1, width);
    const uint32_t uy0 = wrapIndex(iy0, height);
    const uint32_t uy1 = wrapIndex(iy0 + 1, height);

    const glm::vec4 c00 = fetchTexel(*this, ux0, uy0);
    const glm::vec4 c10 = fetchTexel(*this, ux1, uy0);
    const glm::vec4 c01 = fetchTexel(*this, ux0, uy1);
    const glm::vec4 c11 = fetchTexel(*this, ux1, uy1);

    const glm::vec4 top = c00 + (c10 - c00) * tx;
    const glm::vec4 bottom = c01 + (c11 - c01) * tx;
    return top + (bottom - top) * ty;
}

glm::vec3 Texture::sampleEnvironment(const glm::vec3& worldDir, float rotationDeg) const noexcept {
    if (!valid()) {
        return glm::vec3{0.0f};
    }

    const float lenSq = glm::dot(worldDir, worldDir);
    glm::vec3 d{0.0f, 1.0f, 0.0f};
    if (lenSq > 1e-20f && std::isfinite(lenSq)) {
        d = worldDir / std::sqrt(lenSq);
    }
    if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z)) {
        d = glm::vec3{0.0f, 1.0f, 0.0f};
    }

    constexpr float kInvTwoPi = 1.0f / core::kTwoPi;
    constexpr float kInvPi = 1.0f / core::kPi;
    const float rotOffset = std::isfinite(rotationDeg) ? (rotationDeg / 360.0f) : 0.0f;

    const float u = wrapUnit(std::atan2(d.z, d.x) * kInvTwoPi + 0.5f + rotOffset);
    const float v = std::clamp(std::acos(std::clamp(d.y, -1.0f, 1.0f)) * kInvPi, 0.0f, 1.0f);

    const float fx = u * static_cast<float>(width) - 0.5f;
    const float fy = v * static_cast<float>(height) - 0.5f;

    // Horizontal wrap (seamless 360-degree azimuth) and vertical clamp (zero pole bleed).
    const int64_t ix0 = static_cast<int64_t>(std::floor(fx));
    const int64_t iy0 = static_cast<int64_t>(std::floor(fy));
    const float tx = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(iy0), 0.0f, 1.0f);

    const uint32_t ux0 = wrapIndex(ix0, width);
    const uint32_t ux1 = wrapIndex(ix0 + 1, width);
    const int64_t maxY = static_cast<int64_t>(height) - 1;
    const uint32_t uy0 = static_cast<uint32_t>(std::clamp<int64_t>(iy0, 0, maxY));
    const uint32_t uy1 = static_cast<uint32_t>(std::clamp<int64_t>(iy0 + 1, 0, maxY));

    const glm::vec3 c00 = glm::vec3{fetchTexel(*this, ux0, uy0)};
    const glm::vec3 c10 = glm::vec3{fetchTexel(*this, ux1, uy0)};
    const glm::vec3 c01 = glm::vec3{fetchTexel(*this, ux0, uy1)};
    const glm::vec3 c11 = glm::vec3{fetchTexel(*this, ux1, uy1)};

    const glm::vec3 top = c00 + (c10 - c00) * tx;
    const glm::vec3 bottom = c01 + (c11 - c01) * tx;
    return top + (bottom - top) * ty;
}

Texture Texture::makeCheckerboard(uint32_t width, uint32_t height, uint32_t cellSize) {
    Texture tex;
    tex.name = "Checkerboard";
    tex.colorSpace = TextureColorSpace::Srgb;
    if (width == 0u || height == 0u) {
        return tex;
    }

    // Guard width * height * 4 against integer overflow before allocating.
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    if (w > std::numeric_limits<size_t>::max() / h) {
        return tex;
    }
    const size_t pixelCount = w * h;
    if (pixelCount > std::numeric_limits<size_t>::max() / 4u) {
        return tex;
    }

    const uint32_t step = std::max(1u, cellSize);
    tex.width = width;
    tex.height = height;
    tex.rgba8.resize(pixelCount * 4u);

    constexpr std::array<uint8_t, 4> kLight{232u, 232u, 232u, 255u};
    constexpr std::array<uint8_t, 4> kDark{42u, 44u, 48u, 255u};

    for (uint32_t y = 0u; y < height; ++y) {
        const uint32_t cy = y / step;
        for (uint32_t x = 0u; x < width; ++x) {
            const bool isLight = (((x / step) + cy) & 1u) == 0u;
            const auto& color = isLight ? kLight : kDark;
            const size_t base =
                (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            tex.rgba8[base + 0u] = color[0];
            tex.rgba8[base + 1u] = color[1];
            tex.rgba8[base + 2u] = color[2];
            tex.rgba8[base + 3u] = color[3];
        }
    }
    return tex;
}

} // namespace rs::scene
