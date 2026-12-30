#include "scene/framebuffer.hpp"

#include <algorithm>
#include <cmath>

namespace rs::scene {

namespace {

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

} // namespace

Framebuffer::Framebuffer(uint32_t width, uint32_t height) {
    resize(width, height);
}

void Framebuffer::resize(uint32_t width, uint32_t height) {
    m_width = width;
    m_height = height;
    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    m_linearRgb.assign(pixelCount, glm::vec3{0.0f});
    m_rgba8.assign(pixelCount * 4, 0);
    for (size_t i = 0; i < pixelCount; ++i) {
        m_rgba8[i * 4 + 3] = 255;
    }
    bumpRevision();
}

void Framebuffer::clear(const glm::vec3& linearColor) {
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

void Framebuffer::resolveToRgba8() {
    const size_t pixelCount = m_linearRgb.size();
    for (size_t i = 0; i < pixelCount; ++i) {
        const glm::vec3& linear = m_linearRgb[i];
        const size_t base = i * 4;
        m_rgba8[base + 0] = linearToSrgb8(linear.r);
        m_rgba8[base + 1] = linearToSrgb8(linear.g);
        m_rgba8[base + 2] = linearToSrgb8(linear.b);
        m_rgba8[base + 3] = 255;
    }
    bumpRevision();
}

} // namespace rs::scene
