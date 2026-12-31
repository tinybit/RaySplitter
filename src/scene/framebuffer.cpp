#include "scene/framebuffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mutex>

namespace rs::scene {

namespace {

/// Guards against NaN, Inf, and negative radiance before tone mapping / sRGB encoding.
[[nodiscard]] float sanitizeNonNegative(float value) noexcept {
    if (!std::isfinite(value) || value <= 0.0f) {
        return 0.0f;
    }
    return value;
}

[[nodiscard]] glm::vec3 sanitizeLinearRgb(const glm::vec3& rgb) noexcept {
    return glm::vec3{
        sanitizeNonNegative(rgb.r),
        sanitizeNonNegative(rgb.g),
        sanitizeNonNegative(rgb.b),
    };
}

/// Narkowicz (2015) ACES filmic tone-mapping approximation mapping HDR linear radiance to [0, 1].
[[nodiscard]] glm::vec3 acesFilmic(const glm::vec3& x) noexcept {
    constexpr float kA = 2.51f;
    constexpr float kB = 0.03f;
    constexpr float kC = 2.43f;
    constexpr float kD = 0.59f;
    constexpr float kE = 0.14f;

    // Cap huge finite radiance before squaring so numerator/denominator never overflow to Inf/Inf.
    const glm::vec3 safe = glm::min(x, glm::vec3{1e6f});
    const glm::vec3 numerator = safe * (kA * safe + kB);
    const glm::vec3 denominator = safe * (kC * safe + kD) + kE;
    return glm::clamp(numerator / denominator, glm::vec3{0.0f}, glm::vec3{1.0f});
}

/// Standard IEC 61966-2-1 linear RGB to 8-bit sRGB transfer function with [0, 1] clamping.
[[nodiscard]] uint8_t linearToSrgb8(float linear) noexcept {
    if (!std::isfinite(linear) || linear <= 0.0f) {
        return 0;
    }
    if (linear >= 1.0f) {
        return 255;
    }
    const float srgb = (linear <= 0.0031308f) ? (12.92f * linear)
                                              : (1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(srgb * 255.0f), 0L, 255L));
}

[[nodiscard]] float sanitizeExposure(float exposure) noexcept {
    return (std::isfinite(exposure) && exposure > 0.0f) ? exposure : 0.0f;
}

void encodePixelToRgba8(uint8_t* dst, const glm::vec3& linearRgb, float safeExposure,
                        bool acesToneMap) noexcept {
    glm::vec3 mapped = sanitizeLinearRgb(linearRgb) * safeExposure;
    if (acesToneMap) {
        mapped = acesFilmic(mapped);
    }
    dst[0] = linearToSrgb8(mapped.r);
    dst[1] = linearToSrgb8(mapped.g);
    dst[2] = linearToSrgb8(mapped.b);
    dst[3] = 255;
}

} // namespace

Framebuffer::Framebuffer(uint32_t width, uint32_t height) {
    resize(width, height);
}

void Framebuffer::resize(uint32_t width, uint32_t height) {
    const uint64_t pixelCount64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixelCount64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / 4u) {
        throw std::bad_alloc();
    }
    const size_t pixelCount = static_cast<size_t>(pixelCount64);

    // Allocate into temporary buffers before taking m_mutex so OOM leaves existing state intact.
    std::vector<glm::vec3> newLinear(pixelCount, glm::vec3{0.0f});
    std::vector<uint8_t> newRgba8(pixelCount * 4u, 0);
    for (size_t i = 0; i < pixelCount; ++i) {
        newRgba8[i * 4u + 3u] = 255;
    }

    std::scoped_lock lock(m_mutex);
    m_width = width;
    m_height = height;
    m_linearRgb = std::move(newLinear);
    m_rgba8 = std::move(newRgba8);
    bumpRevision();
}

void Framebuffer::clear(const glm::vec3& linearColor) {
    std::scoped_lock lock(m_mutex);
    std::fill(m_linearRgb.begin(), m_linearRgb.end(), linearColor);

    const uint8_t r = linearToSrgb8(linearColor.r);
    const uint8_t g = linearToSrgb8(linearColor.g);
    const uint8_t b = linearToSrgb8(linearColor.b);
    const size_t pixelCount = m_linearRgb.size();
    for (size_t i = 0; i < pixelCount; ++i) {
        const size_t base = i * 4;
        m_rgba8[base + 0] = r;
        m_rgba8[base + 1] = g;
        m_rgba8[base + 2] = b;
        m_rgba8[base + 3] = 255;
    }
    bumpRevision();
}

void Framebuffer::setPixelLinear(uint32_t x, uint32_t y, const glm::vec3& linearRgb) {
    std::scoped_lock lock(m_mutex);
    if (x >= m_width || y >= m_height) {
        return;
    }
    const size_t idx =
        static_cast<size_t>(y) * static_cast<size_t>(m_width) + static_cast<size_t>(x);
    m_linearRgb[idx] = linearRgb;

    const size_t base = idx * 4;
    m_rgba8[base + 0] = linearToSrgb8(linearRgb.r);
    m_rgba8[base + 1] = linearToSrgb8(linearRgb.g);
    m_rgba8[base + 2] = linearToSrgb8(linearRgb.b);
    m_rgba8[base + 3] = 255;
}

void Framebuffer::writeTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                            std::span<const glm::vec3> linearTile, float exposure,
                            bool acesToneMap) {
    std::scoped_lock lock(m_mutex);
    if (tileWidth == 0 || tileHeight == 0 || m_width == 0 || m_height == 0 || x0 >= m_width ||
        y0 >= m_height || linearTile.empty()) {
        return;
    }

    const uint32_t copyWidth = std::min(tileWidth, m_width - x0);
    const uint32_t copyHeight = std::min(tileHeight, m_height - y0);
    const float safeExposure = sanitizeExposure(exposure);

    bool wroteAny = false;
    for (uint32_t ty = 0; ty < copyHeight; ++ty) {
        const size_t tileRowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileWidth);
        if (tileRowOffset >= linearTile.size()) {
            break;
        }
        const size_t maxCols =
            std::min(static_cast<size_t>(copyWidth), linearTile.size() - tileRowOffset);
        const size_t fbRowOffset =
            static_cast<size_t>(y0 + ty) * static_cast<size_t>(m_width) + static_cast<size_t>(x0);
        for (size_t tx = 0; tx < maxCols; ++tx) {
            const glm::vec3& linearRgb = linearTile[tileRowOffset + tx];
            const size_t fbIdx = fbRowOffset + tx;
            m_linearRgb[fbIdx] = linearRgb;
            encodePixelToRgba8(&m_rgba8[fbIdx * 4], linearRgb, safeExposure, acesToneMap);
            wroteAny = true;
        }
    }

    if (wroteAny) {
        bumpRevision();
    }
}

void Framebuffer::writeMaskedTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                                  std::span<const glm::vec3> linearTile,
                                  std::span<const uint8_t> writeMask, float exposure,
                                  bool acesToneMap) {
    std::scoped_lock lock(m_mutex);
    if (tileWidth == 0 || tileHeight == 0 || m_width == 0 || m_height == 0 || x0 >= m_width ||
        y0 >= m_height || linearTile.empty() || writeMask.empty()) {
        return;
    }

    const uint32_t copyWidth = std::min(tileWidth, m_width - x0);
    const uint32_t copyHeight = std::min(tileHeight, m_height - y0);
    const float safeExposure = sanitizeExposure(exposure);

    bool wroteAny = false;
    for (uint32_t ty = 0; ty < copyHeight; ++ty) {
        const size_t tileRowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileWidth);
        if (tileRowOffset >= linearTile.size() || tileRowOffset >= writeMask.size()) {
            break;
        }
        const size_t maxCols =
            std::min({static_cast<size_t>(copyWidth), linearTile.size() - tileRowOffset,
                      writeMask.size() - tileRowOffset});
        const size_t fbRowOffset =
            static_cast<size_t>(y0 + ty) * static_cast<size_t>(m_width) + static_cast<size_t>(x0);
        for (size_t tx = 0; tx < maxCols; ++tx) {
            if (writeMask[tileRowOffset + tx] == 0u) {
                continue;
            }
            const glm::vec3& linearRgb = linearTile[tileRowOffset + tx];
            const size_t fbIdx = fbRowOffset + tx;
            m_linearRgb[fbIdx] = linearRgb;
            encodePixelToRgba8(&m_rgba8[fbIdx * 4], linearRgb, safeExposure, acesToneMap);
            wroteAny = true;
        }
    }

    if (wroteAny) {
        bumpRevision();
    }
}

void Framebuffer::resolveToRgba8(float exposure, bool acesToneMap) {
    std::scoped_lock lock(m_mutex);
    const float safeExposure = sanitizeExposure(exposure);
    const size_t pixelCount = m_linearRgb.size();
    for (size_t i = 0; i < pixelCount; ++i) {
        encodePixelToRgba8(&m_rgba8[i * 4], m_linearRgb[i], safeExposure, acesToneMap);
    }
    bumpRevision();
}

bool Framebuffer::copyRgba8(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                            uint32_t& outHeight) const {
    std::scoped_lock lock(m_mutex);
    if (m_width == 0 || m_height == 0 || m_rgba8.empty()) {
        outWidth = 0;
        outHeight = 0;
        outRgba8.clear();
        return false;
    }
    outWidth = m_width;
    outHeight = m_height;
    outRgba8 = m_rgba8;
    return true;
}

std::optional<glm::vec3> Framebuffer::sampleLinearPixel(uint32_t x, uint32_t y) const {
    std::scoped_lock lock(m_mutex);
    if (x >= m_width || y >= m_height) {
        return std::nullopt;
    }
    const size_t idx =
        static_cast<size_t>(y) * static_cast<size_t>(m_width) + static_cast<size_t>(x);
    return m_linearRgb[idx];
}

} // namespace rs::scene
