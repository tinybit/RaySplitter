#pragma once

#include <atomic>
#include <cstdint>
#include <glm/glm.hpp>
#include <span>
#include <vector>

namespace rs::scene {

/// Linear HDR accumulation buffer + tonemapped sRGB RGBA8 display buffer.
/// Shared contract between IRenderEngine (Epic 2+) and IViewportBackend::updateImageTexture.
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(uint32_t width, uint32_t height);

    void resize(uint32_t width, uint32_t height);
    void clear(const glm::vec3& linearColor = glm::vec3{0.0f});

    /// Writes a single linear RGB pixel and updates the corresponding sRGB RGBA8 texel.
    void setPixelLinear(uint32_t x, uint32_t y, const glm::vec3& linearRgb);

    /// Converts all linear RGB pixels into sRGB RGBA8 and bumps the revision counter.
    void resolveToRgba8();

    void bumpRevision() noexcept { m_revision.fetch_add(1, std::memory_order_release); }

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] uint64_t revision() const noexcept {
        return m_revision.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::span<const glm::vec3> linearPixels() const noexcept { return m_linearRgb; }
    [[nodiscard]] std::span<const uint8_t> rgba8Pixels() const noexcept { return m_rgba8; }

private:
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    std::vector<glm::vec3> m_linearRgb;
    std::vector<uint8_t> m_rgba8;
    std::atomic<uint64_t> m_revision{0};
};

} // namespace rs::scene
