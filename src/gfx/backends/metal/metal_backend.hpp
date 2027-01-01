#pragma once

#include "gfx/viewport_backend.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace rs::gfx::metal {

/// Native Apple Metal implementation of IViewportBackend (macOS / Apple Silicon & Intel Macs).
/// Objective-C++ / Metal handles are strictly encapsulated behind an opaque Impl to keep all
/// public C++20 headers free of Objective-C types.
class MetalBackend final : public IViewportBackend {
public:
    MetalBackend();
    ~MetalBackend() override;

    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;

    [[nodiscard]] BackendType type() const noexcept override { return BackendType::Metal; }
    [[nodiscard]] const char* name() const noexcept override { return "Apple Metal"; }

    [[nodiscard]] SDL_WindowFlags requiredWindowFlags() const noexcept override;

    [[nodiscard]] core::Result<void> init(SDL_Window* window) override;
    void shutdown() override;

    void processEvent(const SDL_Event& event) override;
    void beginFrame() override;
    void endFrame() override;

    [[nodiscard]] ViewportTexture renderViewport(const scene::Scene& scene,
                                                 const ViewportRenderRequest& request) override;

    [[nodiscard]] ViewportTexture updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                     uint32_t height,
                                                     std::span<const uint8_t> rgba8) override;

    [[nodiscard]] ViewportTexture
    updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth, uint32_t fullHeight,
                             uint32_t dirtyX, uint32_t dirtyY, uint32_t dirtyW, uint32_t dirtyH,
                             std::span<const uint8_t> fullRgba8) override;

    void requestScreenshotCapture() override;
    void cancelScreenshotCapture() override;
    [[nodiscard]] bool consumeCapturedScreenshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                                 uint32_t& outHeight) override;

private:
    struct Impl;
    struct Hooks;
    std::unique_ptr<Impl> m_impl;
    bool m_ownsImGuiContext = false;
    bool m_screenshotRequested = false;
    bool m_hasCapturedScreenshot = false;
    uint32_t m_capturedWidth = 0;
    uint32_t m_capturedHeight = 0;
    std::vector<uint8_t> m_capturedRgba8;
};

} // namespace rs::gfx::metal
