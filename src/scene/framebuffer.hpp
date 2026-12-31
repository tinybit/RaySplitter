#pragma once

#include <atomic>
#include <cstdint>
#include <glm/glm.hpp>
#include <optional>
#include <shared_mutex>
#include <span>
#include <vector>

namespace rs::scene {

struct DirtyRect {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    [[nodiscard]] bool valid() const noexcept { return width > 0u && height > 0u; }
};

/// Linear HDR accumulation buffer + tonemapped sRGB RGBA8 display buffer.
/// Shared contract between IRenderEngine (Epic 2+) and IViewportBackend::updateImageTexture.
/// Thread-safe for concurrent worker writeTile() calls and UI copyRgba8() / sampleLinearPixel().
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(uint32_t width, uint32_t height);

    void resize(uint32_t width, uint32_t height);
    void clear(const glm::vec3& linearColor = glm::vec3{0.0f}, float exposure = 1.0f,
               bool acesToneMap = false);

    /// Single-pass resize + clear avoiding double initialization of large buffers when resolution
    /// changes (reuses existing allocations when dimensions already match).
    void resizeAndClear(uint32_t width, uint32_t height,
                        const glm::vec3& linearColor = glm::vec3{0.0f}, float exposure = 1.0f,
                        bool acesToneMap = false);

    /// Writes a single linear RGB pixel and updates the corresponding sRGB RGBA8 texel.
    /// Intended for single-threaded callers; multithreaded engines should use writeTile().
    void setPixelLinear(uint32_t x, uint32_t y, const glm::vec3& linearRgb);

    /// Thread-safely commits a rendered rectangular tile (row-major, tileWidth * tileHeight),
    /// applying exposure, optional ACES filmic tone mapping, and IEC 61966-2-1 linear-to-sRGB
    /// encoding into RGBA8, then increments the revision counter.
    void writeTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                   std::span<const glm::vec3> linearTile, float exposure = 1.0f,
                   bool acesToneMap = false);

    /// Like writeTile(), but commits only pixels where `writeMask[i] != 0` (used by splatting
    /// render engines to update tile cores and already-rendered neighbor filter seams cleanly).
    void writeMaskedTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                         std::span<const glm::vec3> linearTile, std::span<const uint8_t> writeMask,
                         float exposure = 1.0f, bool acesToneMap = false);

    /// Commits a contiguous full-width horizontal strip that has already been tone-mapped and
    /// sRGB-encoded (e.g., directly from a GPU compute buffer) using two contiguous memcpy calls.
    void writePreResolvedStrip(uint32_t y0, uint32_t stripHeight,
                               std::span<const glm::vec3> linearStrip,
                               std::span<const uint8_t> rgba8Strip);

    /// Converts all linear RGB pixels into sRGB RGBA8 (with optional exposure & ACES tone mapping)
    /// and bumps the revision counter.
    void resolveToRgba8(float exposure = 1.0f, bool acesToneMap = false);

    /// Thread-safely copies the current RGBA8 buffer and dimensions for UI upload or PNG export.
    /// Returns false if the framebuffer is empty (width == 0 || height == 0).
    [[nodiscard]] bool copyRgba8(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                 uint32_t& outHeight) const;

    /// Thread-safely updates ONLY the accumulated dirty bounding box into `inOutRgba8` (falling
    /// back to a full copy if `inOutRgba8` dimensions do not match) and resets dirty bounds.
    /// Eliminates 31-531 MB full-frame copies under lock during 4K/8K/16K live progressive renders.
    [[nodiscard]] bool copyDirtyRgba8(std::vector<uint8_t>& inOutRgba8, uint32_t& outWidth,
                                      uint32_t& outHeight, DirtyRect& outDirtyRect);

    /// Thread-safely reads a single linear HDR pixel (used by RenderPanel pixel inspector).
    [[nodiscard]] std::optional<glm::vec3> sampleLinearPixel(uint32_t x, uint32_t y) const;

    void bumpRevision() noexcept { m_revision.fetch_add(1, std::memory_order_release); }

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] uint64_t revision() const noexcept {
        return m_revision.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::span<const glm::vec3> linearPixels() const noexcept { return m_linearRgb; }
    [[nodiscard]] std::span<const uint8_t> rgba8Pixels() const noexcept { return m_rgba8; }

private:
    void markDirtyRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) noexcept;
    void markAllDirtyLocked() noexcept;
    void resetDirtyLocked() noexcept;

    mutable std::shared_mutex m_mutex;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    std::vector<glm::vec3> m_linearRgb;
    std::vector<uint8_t> m_rgba8;
    std::atomic<uint64_t> m_revision{0};
    std::atomic<uint32_t> m_dirtyMinX{UINT32_MAX};
    std::atomic<uint32_t> m_dirtyMinY{UINT32_MAX};
    std::atomic<uint32_t> m_dirtyMaxX{0};
    std::atomic<uint32_t> m_dirtyMaxY{0};
};

} // namespace rs::scene
