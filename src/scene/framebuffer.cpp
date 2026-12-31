#include "scene/framebuffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <shared_mutex>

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

/// Fast, exact IEC 61966-2-1 linear-to-sRGB8 transfer using a sqrt-indexed 4096-entry L1 LUT.
/// Because x^(1/2.4) = (sqrt(x))^(1/1.2) is nearly linear in sqrt(x), linear interpolation error is
/// < 5e-7 (< 0.00013 of 1 sRGB LSB) while avoiding ~23M expensive std::powf() calls per 7.7MP
/// frame.
[[nodiscard]] uint8_t linearToSrgb8(float linear) noexcept {
    if (!std::isfinite(linear) || linear <= 0.0f) {
        return 0;
    }
    if (linear >= 1.0f) {
        return 255;
    }
    if (linear <= 0.0031308f) {
        return static_cast<uint8_t>(std::lround(12.92f * linear * 255.0f));
    }

    constexpr size_t kLutSize = 4096;
    static const auto kSrgbLut = []() {
        std::array<float, kLutSize + 1> table{};
        for (size_t i = 0; i <= kLutSize; ++i) {
            const double s = static_cast<double>(i) / static_cast<double>(kLutSize);
            const double x = s * s;
            const double srgb =
                (x <= 0.0031308) ? (12.92 * x) : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
            table[i] = static_cast<float>(std::clamp(srgb * 255.0, 0.0, 255.0));
        }
        return table;
    }();

    const float pos = std::sqrt(linear) * static_cast<float>(kLutSize);
    const size_t idx = std::min(static_cast<size_t>(pos), kLutSize - 1u);
    const float frac = pos - static_cast<float>(idx);
    const float val = kSrgbLut[idx] + frac * (kSrgbLut[idx + 1u] - kSrgbLut[idx]);
    return static_cast<uint8_t>(std::clamp(static_cast<int>(val + 0.5f), 0, 255));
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
    {
        std::scoped_lock lock(m_mutex);
        if (width == m_width && height == m_height) {
            return;
        }
    }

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

void Framebuffer::clear(const glm::vec3& linearColor, float exposure, bool acesToneMap) {
    std::scoped_lock lock(m_mutex);
    std::fill(m_linearRgb.begin(), m_linearRgb.end(), linearColor);

    uint8_t bgPixel[4]{0, 0, 0, 255};
    encodePixelToRgba8(bgPixel, linearColor, sanitizeExposure(exposure), acesToneMap);
    uint32_t packed = 0;
    std::memcpy(&packed, bgPixel, sizeof(packed));

    const size_t pixelCount = m_linearRgb.size();
    uint8_t* dst = m_rgba8.data();
    for (size_t i = 0; i < pixelCount; ++i) {
        std::memcpy(dst + i * 4u, &packed, sizeof(packed));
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
    if (tileWidth == 0 || tileHeight == 0 || linearTile.empty()) {
        return;
    }

    // Perform tone mapping and sRGB encoding in parallel on the calling worker thread BEFORE
    // acquiring m_mutex so workers never serialize on color conversion.
    const size_t encodeCount = std::min(linearTile.size(), static_cast<size_t>(tileWidth) *
                                                               static_cast<size_t>(tileHeight));
    const float safeExposure = sanitizeExposure(exposure);
    thread_local std::vector<uint8_t> encodedRgba;
    encodedRgba.resize(encodeCount * 4u);
    for (size_t i = 0; i < encodeCount; ++i) {
        encodePixelToRgba8(&encodedRgba[i * 4u], linearTile[i], safeExposure, acesToneMap);
    }

    // Workers write strictly disjoint tile rectangles, so shared_lock lets all worker threads
    // commit tiles concurrently while exclusive locks serialize resize/clear/copyRgba8 snapshots.
    std::shared_lock lock(m_mutex);
    if (m_width == 0 || m_height == 0 || x0 >= m_width || y0 >= m_height) {
        return;
    }

    const uint32_t copyWidth = std::min(tileWidth, m_width - x0);
    const uint32_t copyHeight = std::min(tileHeight, m_height - y0);

    bool wroteAny = false;
    for (uint32_t ty = 0; ty < copyHeight; ++ty) {
        const size_t tileRowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileWidth);
        if (tileRowOffset >= encodeCount) {
            break;
        }
        const size_t maxCols =
            std::min(static_cast<size_t>(copyWidth), encodeCount - tileRowOffset);
        const size_t fbRowOffset =
            static_cast<size_t>(y0 + ty) * static_cast<size_t>(m_width) + static_cast<size_t>(x0);
        std::memcpy(&m_linearRgb[fbRowOffset], &linearTile[tileRowOffset],
                    maxCols * sizeof(glm::vec3));
        std::memcpy(&m_rgba8[fbRowOffset * 4u], &encodedRgba[tileRowOffset * 4u], maxCols * 4u);
        wroteAny = true;
    }

    if (wroteAny) {
        bumpRevision();
    }
}

void Framebuffer::writeMaskedTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                                  std::span<const glm::vec3> linearTile,
                                  std::span<const uint8_t> writeMask, float exposure,
                                  bool acesToneMap) {
    if (tileWidth == 0 || tileHeight == 0 || linearTile.empty() || writeMask.empty()) {
        return;
    }

    const size_t encodeCount =
        std::min({linearTile.size(), writeMask.size(),
                  static_cast<size_t>(tileWidth) * static_cast<size_t>(tileHeight)});
    const float safeExposure = sanitizeExposure(exposure);
    thread_local std::vector<uint8_t> encodedRgba;
    encodedRgba.resize(encodeCount * 4u);
    for (size_t i = 0; i < encodeCount; ++i) {
        if (writeMask[i] != 0u) {
            encodePixelToRgba8(&encodedRgba[i * 4u], linearTile[i], safeExposure, acesToneMap);
        }
    }

    // Workers write strictly disjoint tile rectangles, so shared_lock lets all worker threads
    // commit tiles concurrently while exclusive locks serialize resize/clear/copyRgba8 snapshots.
    std::shared_lock lock(m_mutex);
    if (m_width == 0 || m_height == 0 || x0 >= m_width || y0 >= m_height) {
        return;
    }

    const uint32_t copyWidth = std::min(tileWidth, m_width - x0);
    const uint32_t copyHeight = std::min(tileHeight, m_height - y0);

    bool wroteAny = false;
    for (uint32_t ty = 0; ty < copyHeight; ++ty) {
        const size_t tileRowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileWidth);
        if (tileRowOffset >= encodeCount) {
            break;
        }
        const size_t maxCols =
            std::min(static_cast<size_t>(copyWidth), encodeCount - tileRowOffset);
        if (std::memchr(&writeMask[tileRowOffset], 1, maxCols) == nullptr) {
            continue;
        }
        const size_t fbRowOffset =
            static_cast<size_t>(y0 + ty) * static_cast<size_t>(m_width) + static_cast<size_t>(x0);
        for (size_t tx = 0; tx < maxCols; ++tx) {
            const size_t srcIdx = tileRowOffset + tx;
            if (writeMask[srcIdx] == 0u) {
                continue;
            }
            const size_t fbIdx = fbRowOffset + tx;
            m_linearRgb[fbIdx] = linearTile[srcIdx];
            std::memcpy(&m_rgba8[fbIdx * 4u], &encodedRgba[srcIdx * 4u], 4u);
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
