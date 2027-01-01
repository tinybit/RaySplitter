#include "scene/framebuffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>

namespace rs::scene {

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "Framebuffer packed dirty box must be lock-free");

namespace {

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

    const glm::vec3 safe = glm::min(x, glm::vec3{1e6f});
    const glm::vec3 numerator = safe * (kA * safe + kB);
    const glm::vec3 denominator = safe * (kC * safe + kD) + kE;
    return glm::clamp(numerator / denominator, glm::vec3{0.0f}, glm::vec3{1.0f});
}

/// Fast, exact IEC 61966-2-1 linear-to-sRGB8 transfer using a sqrt-indexed 4096-entry L1 LUT.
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
    const float srgb = kSrgbLut[idx] + frac * (kSrgbLut[idx + 1u] - kSrgbLut[idx]);
    return static_cast<uint8_t>(srgb + 0.5f);
}

[[nodiscard]] float sanitizeExposure(float exposure) noexcept {
    if (!std::isfinite(exposure) || exposure <= 0.0f) {
        return 1.0f;
    }
    return exposure;
}

void encodePixelToRgba8(uint8_t dst[4], const glm::vec3& linearRgb, float safeExposure,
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

[[nodiscard]] uint64_t packDirtyBox(uint16_t minX, uint16_t minY, uint16_t maxX,
                                    uint16_t maxY) noexcept {
    return static_cast<uint64_t>(minX) | (static_cast<uint64_t>(minY) << 16u) |
           (static_cast<uint64_t>(maxX) << 32u) | (static_cast<uint64_t>(maxY) << 48u);
}

} // namespace

Framebuffer::Framebuffer(uint32_t width, uint32_t height) {
    resize(width, height);
}

void Framebuffer::markDirtyRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) noexcept {
    if (x0 >= x1 || y0 >= y1) {
        return;
    }
    const uint16_t nx0 = static_cast<uint16_t>(std::min<uint32_t>(x0, 0xFFFFu));
    const uint16_t ny0 = static_cast<uint16_t>(std::min<uint32_t>(y0, 0xFFFFu));
    const uint16_t nx1 = static_cast<uint16_t>(std::min<uint32_t>(x1, 0xFFFFu));
    const uint16_t ny1 = static_cast<uint16_t>(std::min<uint32_t>(y1, 0xFFFFu));

    uint64_t cur = m_dirtyBox.load(std::memory_order_relaxed);
    for (;;) {
        const uint16_t curMinX = static_cast<uint16_t>(cur & 0xFFFFu);
        const uint16_t curMinY = static_cast<uint16_t>((cur >> 16u) & 0xFFFFu);
        const uint16_t curMaxX = static_cast<uint16_t>((cur >> 32u) & 0xFFFFu);
        const uint16_t curMaxY = static_cast<uint16_t>((cur >> 48u) & 0xFFFFu);

        const uint16_t mergedMinX = std::min(curMinX, nx0);
        const uint16_t mergedMinY = std::min(curMinY, ny0);
        const uint16_t mergedMaxX = std::max(curMaxX, nx1);
        const uint16_t mergedMaxY = std::max(curMaxY, ny1);
        const uint64_t desired = packDirtyBox(mergedMinX, mergedMinY, mergedMaxX, mergedMaxY);
        if (desired == cur) {
            return;
        }
        if (m_dirtyBox.compare_exchange_weak(cur, desired, std::memory_order_release,
                                             std::memory_order_relaxed)) {
            return;
        }
    }
}

void Framebuffer::markAllDirtyLocked() noexcept {
    if (m_width == 0u || m_height == 0u) {
        resetDirtyAtomic();
        return;
    }
    const uint16_t w = static_cast<uint16_t>(std::min<uint32_t>(m_width, 0xFFFFu));
    const uint16_t h = static_cast<uint16_t>(std::min<uint32_t>(m_height, 0xFFFFu));
    m_dirtyBox.store(packDirtyBox(0u, 0u, w, h), std::memory_order_release);
}

void Framebuffer::resetDirtyAtomic() noexcept {
    m_dirtyBox.store(kEmptyDirtyBox, std::memory_order_release);
}

void Framebuffer::resize(uint32_t width, uint32_t height) {
    resizeAndClear(width, height, glm::vec3{0.0f}, 1.0f, false);
}

void Framebuffer::clear(const glm::vec3& linearColor, float exposure, bool acesToneMap) {
    auto guard = m_gate.lockExclusive();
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
    m_auxAlbedo.clear();
    m_auxNormal.clear();
    m_hasAuxBuffers.store(false, std::memory_order_release);
    markAllDirtyLocked();
    bumpRevision();
}

void Framebuffer::resizeAndClear(uint32_t width, uint32_t height, const glm::vec3& linearColor,
                                 float exposure, bool acesToneMap) {
    uint8_t bgPixel[4]{0, 0, 0, 255};
    encodePixelToRgba8(bgPixel, linearColor, sanitizeExposure(exposure), acesToneMap);
    uint32_t packed = 0;
    std::memcpy(&packed, bgPixel, sizeof(packed));

    {
        auto guard = m_gate.lockExclusive();
        if (width == m_width && height == m_height) {
            std::fill(m_linearRgb.begin(), m_linearRgb.end(), linearColor);
            const size_t pixelCount = m_linearRgb.size();
            uint8_t* dst = m_rgba8.data();
            for (size_t i = 0; i < pixelCount; ++i) {
                std::memcpy(dst + i * 4u, &packed, sizeof(packed));
            }
            m_auxAlbedo.clear();
            m_auxNormal.clear();
            m_hasAuxBuffers.store(false, std::memory_order_release);
            markAllDirtyLocked();
            bumpRevision();
            return;
        }
    }

    const uint64_t pixelCount64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixelCount64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / 4u) {
        throw std::bad_alloc();
    }
    const size_t pixelCount = static_cast<size_t>(pixelCount64);

    // Single-pass allocate + fill outside lock so OOM leaves existing state intact.
    std::vector<glm::vec3> newLinear(pixelCount, linearColor);
    std::vector<uint8_t> newRgba8(pixelCount * 4u);
    uint8_t* dst = newRgba8.data();
    for (size_t i = 0; i < pixelCount; ++i) {
        std::memcpy(dst + i * 4u, &packed, sizeof(packed));
    }

    auto guard = m_gate.lockExclusive();
    m_width = width;
    m_height = height;
    m_linearRgb = std::move(newLinear);
    m_rgba8 = std::move(newRgba8);
    m_auxAlbedo.clear();
    m_auxAlbedo.shrink_to_fit();
    m_auxNormal.clear();
    m_auxNormal.shrink_to_fit();
    m_hasAuxBuffers.store(false, std::memory_order_release);
    markAllDirtyLocked();
    bumpRevision();
}

void Framebuffer::setPixelLinear(uint32_t x, uint32_t y, const glm::vec3& linearRgb) {
    auto guard = m_gate.lockExclusive();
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
    markDirtyRegion(x, y, x + 1u, y + 1u);
}

void Framebuffer::writeTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                            std::span<const glm::vec3> linearTile, float exposure,
                            bool acesToneMap) {
    if (tileWidth == 0 || tileHeight == 0 || linearTile.empty()) {
        return;
    }

    const size_t encodeCount = std::min(linearTile.size(), static_cast<size_t>(tileWidth) *
                                                               static_cast<size_t>(tileHeight));
    const float safeExposure = sanitizeExposure(exposure);
    thread_local std::vector<uint8_t> encodedRgba;
    encodedRgba.resize(encodeCount * 4u);
    for (size_t i = 0; i < encodeCount; ++i) {
        encodePixelToRgba8(&encodedRgba[i * 4u], linearTile[i], safeExposure, acesToneMap);
    }

    // Lock-free thread-local striped shared gate + full SIMD memcpy per row.
    auto guard = m_gate.lockShared();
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
        markDirtyRegion(x0, y0, x0 + copyWidth, y0 + copyHeight);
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

    auto guard = m_gate.lockShared();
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
        markDirtyRegion(x0, y0, x0 + copyWidth, y0 + copyHeight);
        bumpRevision();
    }
}

void Framebuffer::writePreResolvedStrip(uint32_t y0, uint32_t stripHeight,
                                        std::span<const glm::vec3> linearStrip,
                                        std::span<const uint8_t> rgba8Strip) {
    if (stripHeight == 0u) {
        return;
    }

    auto guard = m_gate.lockShared();
    if (m_width == 0u || m_height == 0u || y0 >= m_height) {
        return;
    }

    const uint32_t copyRows = std::min(stripHeight, m_height - y0);
    const size_t pixelCount = static_cast<size_t>(copyRows) * static_cast<size_t>(m_width);
    if (linearStrip.size() < pixelCount || rgba8Strip.size() < pixelCount * 4u) {
        return;
    }

    const size_t dstPixelOffset = static_cast<size_t>(y0) * static_cast<size_t>(m_width);
    std::memcpy(m_linearRgb.data() + dstPixelOffset, linearStrip.data(),
                pixelCount * sizeof(glm::vec3));
    std::memcpy(m_rgba8.data() + dstPixelOffset * 4u, rgba8Strip.data(), pixelCount * 4u);

    markDirtyRegion(0u, y0, m_width, y0 + copyRows);
    bumpRevision();
}

void Framebuffer::clearAuxBuffers() {
    auto guard = m_gate.lockExclusive();
    m_auxAlbedo.clear();
    m_auxNormal.clear();
    m_hasAuxBuffers.store(false, std::memory_order_release);
}

void Framebuffer::ensureAuxAllocated() {
    auto guard = m_gate.lockExclusive();
    if (m_width == 0u || m_height == 0u) {
        return;
    }
    const size_t pixelCount = static_cast<size_t>(m_width) * static_cast<size_t>(m_height);
    if (m_hasAuxBuffers.load(std::memory_order_relaxed) && m_auxAlbedo.size() == pixelCount &&
        m_auxNormal.size() == pixelCount) {
        return;
    }
    m_auxAlbedo.assign(pixelCount, glm::vec3{0.0f});
    m_auxNormal.assign(pixelCount, glm::vec3{0.0f});
    m_hasAuxBuffers.store(true, std::memory_order_release);
}

void Framebuffer::writeAuxTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                               std::span<const glm::vec3> albedoTile,
                               std::span<const glm::vec3> normalTile) {
    if (tileWidth == 0u || tileHeight == 0u || albedoTile.empty() || normalTile.empty()) {
        return;
    }

    const size_t tileCount =
        std::min({albedoTile.size(), normalTile.size(),
                  static_cast<size_t>(tileWidth) * static_cast<size_t>(tileHeight)});

    if (!m_hasAuxBuffers.load(std::memory_order_acquire)) {
        ensureAuxAllocated();
    }

    for (;;) {
        {
            auto guard = m_gate.lockShared();
            if (m_width == 0u || m_height == 0u || x0 >= m_width || y0 >= m_height) {
                return;
            }
            const size_t fbPixelCount =
                static_cast<size_t>(m_width) * static_cast<size_t>(m_height);
            if (m_hasAuxBuffers.load(std::memory_order_acquire) &&
                m_auxAlbedo.size() >= fbPixelCount && m_auxNormal.size() >= fbPixelCount) {
                const uint32_t copyWidth = std::min(tileWidth, m_width - x0);
                const uint32_t copyHeight = std::min(tileHeight, m_height - y0);

                for (uint32_t ty = 0u; ty < copyHeight; ++ty) {
                    const size_t tileRowOffset =
                        static_cast<size_t>(ty) * static_cast<size_t>(tileWidth);
                    if (tileRowOffset >= tileCount) {
                        break;
                    }
                    const size_t maxCols =
                        std::min(static_cast<size_t>(copyWidth), tileCount - tileRowOffset);
                    const size_t fbRowOffset =
                        static_cast<size_t>(y0 + ty) * static_cast<size_t>(m_width) +
                        static_cast<size_t>(x0);
                    std::memcpy(&m_auxAlbedo[fbRowOffset], &albedoTile[tileRowOffset],
                                maxCols * sizeof(glm::vec3));
                    std::memcpy(&m_auxNormal[fbRowOffset], &normalTile[tileRowOffset],
                                maxCols * sizeof(glm::vec3));
                }
                return;
            }
        }
        ensureAuxAllocated();
    }
}

void Framebuffer::writeAuxStrip(uint32_t y0, uint32_t stripHeight,
                                std::span<const glm::vec3> albedoStrip,
                                std::span<const glm::vec3> normalStrip) {
    if (stripHeight == 0u || albedoStrip.empty() || normalStrip.empty()) {
        return;
    }

    if (!m_hasAuxBuffers.load(std::memory_order_acquire)) {
        ensureAuxAllocated();
    }

    for (;;) {
        {
            auto guard = m_gate.lockShared();
            if (m_width == 0u || m_height == 0u || y0 >= m_height) {
                return;
            }
            const size_t fbPixelCount =
                static_cast<size_t>(m_width) * static_cast<size_t>(m_height);
            if (m_hasAuxBuffers.load(std::memory_order_acquire) &&
                m_auxAlbedo.size() >= fbPixelCount && m_auxNormal.size() >= fbPixelCount) {
                const uint32_t copyRows = std::min(stripHeight, m_height - y0);
                const size_t stripPixels =
                    static_cast<size_t>(copyRows) * static_cast<size_t>(m_width);
                if (albedoStrip.size() < stripPixels || normalStrip.size() < stripPixels) {
                    return;
                }

                const size_t dstPixelOffset =
                    static_cast<size_t>(y0) * static_cast<size_t>(m_width);
                std::memcpy(m_auxAlbedo.data() + dstPixelOffset, albedoStrip.data(),
                            stripPixels * sizeof(glm::vec3));
                std::memcpy(m_auxNormal.data() + dstPixelOffset, normalStrip.data(),
                            stripPixels * sizeof(glm::vec3));
                return;
            }
        }
        ensureAuxAllocated();
    }
}

void Framebuffer::resolveToRgba8(float exposure, bool acesToneMap) {
    auto guard = m_gate.lockExclusive();
    const float safeExposure = sanitizeExposure(exposure);
    const size_t pixelCount = m_linearRgb.size();
    for (size_t i = 0; i < pixelCount; ++i) {
        encodePixelToRgba8(&m_rgba8[i * 4], m_linearRgb[i], safeExposure, acesToneMap);
    }
    markAllDirtyLocked();
    bumpRevision();
}

void Framebuffer::applyEdgePreservingDenoise(float exposure, bool acesToneMap, uint32_t iterations,
                                             float strength) {
    auto guard = m_gate.lockExclusive();
    if (m_width == 0u || m_height == 0u || m_linearRgb.empty()) {
        return;
    }

    const size_t width = static_cast<size_t>(m_width);
    const size_t height = static_cast<size_t>(m_height);
    const size_t pixelCount = width * height;
    if (m_linearRgb.size() < pixelCount || m_rgba8.size() < pixelCount * 4u) {
        return;
    }

    const uint32_t passCount = std::clamp(iterations, 1u, 5u);
    constexpr std::array<float, 5> kB3Spline1D = {
        1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f,
    };

    const unsigned int hwThreads = std::thread::hardware_concurrency();
    const size_t workerCount = (pixelCount >= 32768u && hwThreads > 1u)
                                   ? std::min<size_t>({static_cast<size_t>(hwThreads), 16u, height})
                                   : 1u;

    auto runRowRange = [&](auto&& rowFn) {
        if (workerCount <= 1u) {
            rowFn(size_t{0}, height);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(workerCount - 1u);
        const size_t rowsPerWorker = (height + workerCount - 1u) / workerCount;
        for (size_t t = 1u; t < workerCount; ++t) {
            const size_t yBegin = t * rowsPerWorker;
            const size_t yEnd = std::min(height, yBegin + rowsPerWorker);
            if (yBegin >= yEnd) {
                break;
            }
            workers.emplace_back([&, yBegin, yEnd]() { rowFn(yBegin, yEnd); });
        }
        rowFn(size_t{0}, std::min(height, rowsPerWorker));
        for (auto& w : workers) {
            if (w.joinable()) {
                w.join();
            }
        }
    };

    auto luminanceOf = [](const glm::vec3& c) noexcept -> float {
        return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
    };

    std::vector<glm::vec3> raw(pixelCount);
    for (size_t i = 0; i < pixelCount; ++i) {
        raw[i] = sanitizeLinearRgb(m_linearRgb[i]);
    }

    const bool useGuides = m_hasAuxBuffers.load(std::memory_order_acquire) &&
                           m_auxAlbedo.size() >= pixelCount && m_auxNormal.size() >= pixelCount;

    std::vector<glm::vec3> guideAlbedo;
    std::vector<glm::vec3> guideNormal;
    std::vector<uint8_t> hasNormal;
    if (useGuides) {
        guideAlbedo.resize(pixelCount);
        guideNormal.resize(pixelCount);
        hasNormal.resize(pixelCount, 0u);
        runRowRange([&](size_t yBegin, size_t yEnd) {
            for (size_t y = yBegin; y < yEnd; ++y) {
                const size_t rowBase = y * width;
                for (size_t x = 0; x < width; ++x) {
                    const size_t idx = rowBase + x;
                    const glm::vec3 safeA = glm::clamp(sanitizeLinearRgb(m_auxAlbedo[idx]),
                                                       glm::vec3{0.0f}, glm::vec3{1.0f});
                    guideAlbedo[idx] =
                        glm::vec3{std::sqrt(safeA.r), std::sqrt(safeA.g), std::sqrt(safeA.b)};

                    const glm::vec3 n = m_auxNormal[idx];
                    const bool finiteN =
                        std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z);
                    const float lenSq = finiteN ? glm::dot(n, n) : 0.0f;
                    if (finiteN && std::isfinite(lenSq) && lenSq > 1e-6f) {
                        guideNormal[idx] = n * (1.0f / std::sqrt(lenSq));
                        hasNormal[idx] = 1u;
                    } else {
                        guideNormal[idx] = glm::vec3{0.0f};
                        hasNormal[idx] = 0u;
                    }
                }
            }
        });
    }

    // Step 1: 3x3 isolated firefly outlier despeckler.
    // A pure bilateral filter leaves isolated single-pixel Monte Carlo spikes untouched because
    // all 8 neighbors have huge color distance (weight ~ 0). Clamping pixels whose luminance
    // exceeds both the 2nd-brightest and median neighbor luminance suppresses 1-pixel fireflies
    // cleanly; when G-Buffer guides are available, restrict comparisons to same-surface neighbors
    // so 1-pixel silhouettes and crisp texture/geometry edges are never crushed.
    std::vector<glm::vec3> src(pixelCount);
    const int64_t maxX = static_cast<int64_t>(width) - 1;
    const int64_t maxY = static_cast<int64_t>(height) - 1;

    if (useGuides) {
        runRowRange([&](size_t yBegin, size_t yEnd) {
            std::array<float, 8> neighLums{};
            for (size_t y = yBegin; y < yEnd; ++y) {
                const int64_t iy = static_cast<int64_t>(y);
                const size_t rowBase = y * width;
                for (size_t x = 0; x < width; ++x) {
                    const int64_t ix = static_cast<int64_t>(x);
                    const size_t centerIdx = rowBase + x;
                    const glm::vec3 center = raw[centerIdx];
                    const float centerLum = luminanceOf(center);
                    const uint8_t centerHasN = hasNormal[centerIdx];
                    const glm::vec3 centerN = guideNormal[centerIdx];
                    const glm::vec3 centerA = guideAlbedo[centerIdx];

                    size_t k = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int64_t ny = iy + dy;
                        if (ny < 0 || ny > maxY) {
                            continue;
                        }
                        const size_t nRowBase = static_cast<size_t>(ny) * width;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) {
                                continue;
                            }
                            const int64_t nx = ix + dx;
                            if (nx < 0 || nx > maxX) {
                                continue;
                            }
                            const size_t nIdx = nRowBase + static_cast<size_t>(nx);
                            if (hasNormal[nIdx] != centerHasN) {
                                continue;
                            }
                            if (centerHasN != 0u) {
                                if (glm::dot(guideNormal[nIdx], centerN) <= 0.70f) {
                                    continue;
                                }
                                const glm::vec3 da = guideAlbedo[nIdx] - centerA;
                                if (glm::dot(da, da) >= 0.16f) {
                                    continue;
                                }
                            }
                            neighLums[k++] = luminanceOf(raw[nIdx]);
                        }
                    }

                    if (k < 3u) {
                        src[centerIdx] = center;
                        continue;
                    }
                    std::sort(neighLums.begin(),
                              neighLums.begin() + static_cast<std::ptrdiff_t>(k));
                    const float medianLum =
                        ((k & 1u) != 0u) ? neighLums[k / 2u]
                                         : 0.5f * (neighLums[k / 2u - 1u] + neighLums[k / 2u]);
                    const float secondMaxLum = neighLums[k - 2u];
                    const float spikeThreshold =
                        std::max(1.65f * secondMaxLum, 2.5f * medianLum) + 0.04f;
                    if (centerLum > spikeThreshold && centerLum > 1e-6f) {
                        const float targetLum = std::max(1.25f * secondMaxLum, 1.4f * medianLum);
                        src[centerIdx] = center * (targetLum / centerLum);
                    } else {
                        src[centerIdx] = center;
                    }
                }
            }
        });
    } else {
        runRowRange([&](size_t yBegin, size_t yEnd) {
            std::array<float, 8> neighLums{};
            for (size_t y = yBegin; y < yEnd; ++y) {
                const int64_t iy = static_cast<int64_t>(y);
                const size_t rowBase = y * width;
                for (size_t x = 0; x < width; ++x) {
                    const int64_t ix = static_cast<int64_t>(x);
                    const size_t centerIdx = rowBase + x;
                    const glm::vec3 center = raw[centerIdx];
                    const float centerLum = luminanceOf(center);

                    size_t k = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const size_t ny =
                            static_cast<size_t>(std::clamp<int64_t>(iy + dy, 0, maxY)) * width;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) {
                                continue;
                            }
                            const size_t nx =
                                static_cast<size_t>(std::clamp<int64_t>(ix + dx, 0, maxX));
                            neighLums[k++] = luminanceOf(raw[ny + nx]);
                        }
                    }
                    std::sort(neighLums.begin(), neighLums.end());
                    const float medianLum = 0.5f * (neighLums[3] + neighLums[4]);
                    const float secondMaxLum = neighLums[6];
                    const float spikeThreshold =
                        std::max(1.65f * secondMaxLum, 2.5f * medianLum) + 0.04f;
                    if (centerLum > spikeThreshold && centerLum > 1e-6f) {
                        const float targetLum = std::max(1.25f * secondMaxLum, 1.4f * medianLum);
                        src[centerIdx] = center * (targetLum / centerLum);
                    } else {
                        src[centerIdx] = center;
                    }
                }
            }
        });
    }

    // Step 2: Multithreaded 5x5 B3-spline A-Trous edge-preserving (joint-)bilateral filter using
    // perceptual sqrt-Reinhard color edge-stopping, plus world-normal & perceptual-albedo guides
    // when G-Buffer AOVs are populated.
    std::vector<glm::vec3> dst(pixelCount);
    std::vector<glm::vec3> mapped(pixelCount);

    const float safeStrength = std::isfinite(strength) ? std::clamp(strength, 0.25f, 3.0f) : 1.0f;
    float sigmaC = (useGuides ? 0.16f : 0.065f) * safeStrength;
    const float sigmaDecay = useGuides ? 0.78f : 0.85f;
    constexpr float kSigmaN = 0.14f;
    constexpr float kInvTwoSigmaNSq = 1.0f / (2.0f * kSigmaN * kSigmaN);
    constexpr float kSigmaA = 0.10f;
    constexpr float kInvTwoSigmaASq = 1.0f / (2.0f * kSigmaA * kSigmaA);

    for (uint32_t pass = 0u; pass < passCount; ++pass) {
        runRowRange([&](size_t yBegin, size_t yEnd) {
            for (size_t y = yBegin; y < yEnd; ++y) {
                const size_t rowBase = y * width;
                for (size_t x = 0; x < width; ++x) {
                    const glm::vec3& c = src[rowBase + x];
                    const glm::vec3 r = c / (glm::vec3{1.0f} + c);
                    mapped[rowBase + x] = glm::vec3{std::sqrt(r.r), std::sqrt(r.g), std::sqrt(r.b)};
                }
            }
        });

        const int64_t step = int64_t{1} << static_cast<int>(pass);
        const float invTwoSigmaCSq = 1.0f / (2.0f * sigmaC * sigmaC);

        if (useGuides) {
            runRowRange([&](size_t yBegin, size_t yEnd) {
                for (size_t y = yBegin; y < yEnd; ++y) {
                    const int64_t iy = static_cast<int64_t>(y);
                    std::array<size_t, 5> rowBases{};
                    for (int ky = -2; ky <= 2; ++ky) {
                        const int64_t ny =
                            std::clamp<int64_t>(iy + static_cast<int64_t>(ky) * step, 0, maxY);
                        rowBases[static_cast<size_t>(ky + 2)] = static_cast<size_t>(ny) * width;
                    }

                    const size_t centerRowBase = y * width;
                    for (size_t x = 0; x < width; ++x) {
                        const int64_t ix = static_cast<int64_t>(x);
                        const size_t centerIdx = centerRowBase + x;
                        const glm::vec3 centerMapped = mapped[centerIdx];
                        const uint8_t centerHasN = hasNormal[centerIdx];

                        glm::vec3 accum{0.0f};
                        float weightSum = 0.0f;

                        if (centerHasN != 0u) {
                            const glm::vec3 centerN = guideNormal[centerIdx];
                            const glm::vec3 centerA = guideAlbedo[centerIdx];
                            for (int ky = -2; ky <= 2; ++ky) {
                                const float wy = kB3Spline1D[static_cast<size_t>(ky + 2)];
                                const size_t rowBase = rowBases[static_cast<size_t>(ky + 2)];
                                for (int kx = -2; kx <= 2; ++kx) {
                                    const int64_t nx = std::clamp<int64_t>(
                                        ix + static_cast<int64_t>(kx) * step, 0, maxX);
                                    const size_t nIdx = rowBase + static_cast<size_t>(nx);
                                    if (hasNormal[nIdx] == 0u) {
                                        continue;
                                    }
                                    const glm::vec3 diff = mapped[nIdx] - centerMapped;
                                    const float colorDistSq = glm::dot(diff, diff);
                                    const float nDot = std::clamp(
                                        glm::dot(centerN, guideNormal[nIdx]), 0.0f, 1.0f);
                                    const float normalDist = 1.0f - nDot;
                                    const glm::vec3 aDiff = guideAlbedo[nIdx] - centerA;
                                    const float albedoDistSq = glm::dot(aDiff, aDiff);
                                    const float wSpatial =
                                        wy * kB3Spline1D[static_cast<size_t>(kx + 2)];
                                    const float exponent =
                                        -colorDistSq * invTwoSigmaCSq -
                                        (normalDist * normalDist) * kInvTwoSigmaNSq -
                                        albedoDistSq * kInvTwoSigmaASq;
                                    const float w = wSpatial * std::exp(exponent);
                                    accum += src[nIdx] * w;
                                    weightSum += w;
                                }
                            }
                        } else {
                            for (int ky = -2; ky <= 2; ++ky) {
                                const float wy = kB3Spline1D[static_cast<size_t>(ky + 2)];
                                const size_t rowBase = rowBases[static_cast<size_t>(ky + 2)];
                                for (int kx = -2; kx <= 2; ++kx) {
                                    const int64_t nx = std::clamp<int64_t>(
                                        ix + static_cast<int64_t>(kx) * step, 0, maxX);
                                    const size_t nIdx = rowBase + static_cast<size_t>(nx);
                                    if (hasNormal[nIdx] != 0u) {
                                        continue;
                                    }
                                    const glm::vec3 diff = mapped[nIdx] - centerMapped;
                                    const float colorDistSq = glm::dot(diff, diff);
                                    const float wSpatial =
                                        wy * kB3Spline1D[static_cast<size_t>(kx + 2)];
                                    const float w =
                                        wSpatial * std::exp(-colorDistSq * invTwoSigmaCSq);
                                    accum += src[nIdx] * w;
                                    weightSum += w;
                                }
                            }
                        }

                        dst[centerIdx] = (weightSum > 0.0f && std::isfinite(weightSum))
                                             ? sanitizeLinearRgb(accum / weightSum)
                                             : src[centerIdx];
                    }
                }
            });
        } else {
            runRowRange([&](size_t yBegin, size_t yEnd) {
                for (size_t y = yBegin; y < yEnd; ++y) {
                    const int64_t iy = static_cast<int64_t>(y);
                    std::array<size_t, 5> rowBases{};
                    for (int ky = -2; ky <= 2; ++ky) {
                        const int64_t ny =
                            std::clamp<int64_t>(iy + static_cast<int64_t>(ky) * step, 0, maxY);
                        rowBases[static_cast<size_t>(ky + 2)] = static_cast<size_t>(ny) * width;
                    }

                    const size_t centerRowBase = y * width;
                    for (size_t x = 0; x < width; ++x) {
                        const int64_t ix = static_cast<int64_t>(x);
                        const size_t centerIdx = centerRowBase + x;
                        const glm::vec3 centerMapped = mapped[centerIdx];

                        glm::vec3 accum{0.0f};
                        float weightSum = 0.0f;

                        for (int ky = -2; ky <= 2; ++ky) {
                            const float wy = kB3Spline1D[static_cast<size_t>(ky + 2)];
                            const size_t rowBase = rowBases[static_cast<size_t>(ky + 2)];
                            for (int kx = -2; kx <= 2; ++kx) {
                                const int64_t nx = std::clamp<int64_t>(
                                    ix + static_cast<int64_t>(kx) * step, 0, maxX);
                                const size_t nIdx = rowBase + static_cast<size_t>(nx);
                                const glm::vec3 diff = mapped[nIdx] - centerMapped;
                                const float colorDistSq = glm::dot(diff, diff);
                                const float wSpatial =
                                    wy * kB3Spline1D[static_cast<size_t>(kx + 2)];
                                const float w = wSpatial * std::exp(-colorDistSq * invTwoSigmaCSq);
                                accum += src[nIdx] * w;
                                weightSum += w;
                            }
                        }

                        dst[centerIdx] = (weightSum > 0.0f && std::isfinite(weightSum))
                                             ? sanitizeLinearRgb(accum / weightSum)
                                             : src[centerIdx];
                    }
                }
            });
        }

        std::swap(src, dst);
        sigmaC *= sigmaDecay;
    }

    m_linearRgb = std::move(src);
    const float safeExposure = sanitizeExposure(exposure);
    runRowRange([&](size_t yBegin, size_t yEnd) {
        for (size_t y = yBegin; y < yEnd; ++y) {
            const size_t rowBase = y * width;
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = rowBase + x;
                encodePixelToRgba8(&m_rgba8[idx * 4u], m_linearRgb[idx], safeExposure, acesToneMap);
            }
        }
    });
    markAllDirtyLocked();
    bumpRevision();
}

bool Framebuffer::copyRgba8(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                            uint32_t& outHeight) const {
    auto guard = m_gate.lockExclusive();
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

bool Framebuffer::copyDirtyRgba8(std::vector<uint8_t>& inOutRgba8, uint32_t& outWidth,
                                 uint32_t& outHeight, DirtyRect& outDirtyRect) {
    auto guard = m_gate.lockExclusive();
    if (m_width == 0 || m_height == 0 || m_rgba8.empty()) {
        outWidth = 0;
        outHeight = 0;
        outDirtyRect = {};
        inOutRgba8.clear();
        return false;
    }

    outWidth = m_width;
    outHeight = m_height;
    const size_t fullBytes = m_rgba8.size();
    const uint64_t claimed = m_dirtyBox.exchange(kEmptyDirtyBox, std::memory_order_acq_rel);

    if (inOutRgba8.size() != fullBytes) {
        inOutRgba8 = m_rgba8;
        outDirtyRect = DirtyRect{0u, 0u, m_width, m_height};
        return true;
    }

    const uint32_t minX = static_cast<uint32_t>(claimed & 0xFFFFu);
    const uint32_t minY = static_cast<uint32_t>((claimed >> 16u) & 0xFFFFu);
    const uint32_t maxX = std::min(static_cast<uint32_t>((claimed >> 32u) & 0xFFFFu), m_width);
    const uint32_t maxY = std::min(static_cast<uint32_t>((claimed >> 48u) & 0xFFFFu), m_height);

    if (minX >= maxX || minY >= maxY) {
        outDirtyRect = {};
        return true;
    }

    const uint32_t dirtyW = maxX - minX;
    const uint32_t dirtyH = maxY - minY;
    const size_t rowStrideBytes = static_cast<size_t>(m_width) * 4u;
    const size_t copyRowBytes = static_cast<size_t>(dirtyW) * 4u;
    const size_t xOffsetBytes = static_cast<size_t>(minX) * 4u;

    for (uint32_t y = minY; y < maxY; ++y) {
        const size_t byteOffset = static_cast<size_t>(y) * rowStrideBytes + xOffsetBytes;
        std::memcpy(inOutRgba8.data() + byteOffset, m_rgba8.data() + byteOffset, copyRowBytes);
    }

    outDirtyRect = DirtyRect{minX, minY, dirtyW, dirtyH};
    return true;
}

std::optional<glm::vec3> Framebuffer::sampleLinearPixel(uint32_t x, uint32_t y) const {
    auto guard = m_gate.lockExclusive();
    if (x >= m_width || y >= m_height) {
        return std::nullopt;
    }
    const size_t idx =
        static_cast<size_t>(y) * static_cast<size_t>(m_width) + static_cast<size_t>(x);
    return m_linearRgb[idx];
}

} // namespace rs::scene
