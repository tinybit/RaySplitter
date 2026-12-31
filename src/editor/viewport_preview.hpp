#pragma once

#include "gfx/viewport_backend.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rs::editor {

struct ViewportPreviewStatus {
    gfx::ViewportTexture texture{};
    bool hasTexture = false;
    bool isRendering = false;
    bool isDraft = false;
    bool isPaused = false;
    bool hasError = false;
    float progress = 0.0f;
    double lastRenderMs = 0.0;
    std::string engineShortName;
    std::string lastError;
};

/// Asynchronous interactive ray-traced preview (IPR) controller for Render Camera viewport panes.
/// Uses a dedicated IViewportBackend image slot (slot 1, separate from RenderPanel's slot 0) and
/// automatically runs a fast interactive draft pass while dragging followed by a responsive refined
/// pass once settled. Pauses automatically while detached Render Output is actively rendering, and
/// circuit-breaks on engine failures so a failing pass can never spin in a retry loop.
class ViewportPreview {
public:
    ViewportPreview() = default;
    ~ViewportPreview();

    ViewportPreview(const ViewportPreview&) = delete;
    ViewportPreview& operator=(const ViewportPreview&) = delete;

    /// Harvests any finished render or progressive tile into the GPU texture without launching or
    /// cancelling renders (safe to call before pane drawing using current status).
    [[nodiscard]] ViewportPreviewStatus pollStatus(gfx::IViewportBackend& backend);

    /// Authoritative once-per-frame state machine advance using the exact current-frame viewport
    /// pixel dimensions. Never blocks the UI thread on worker cancellation.
    [[nodiscard]] ViewportPreviewStatus update(const scene::Scene& scene, uint64_t sceneVersion,
                                               std::string_view preferredEngineId,
                                               uint32_t framePixelWidth, uint32_t framePixelHeight,
                                               bool interacting, bool paused,
                                               gfx::IViewportBackend& backend);

    /// Called on frames when no viewport pane currently has Render Preview enabled.
    void deactivate() noexcept;

    /// Cancels any active preview render and joins worker threads cleanly (call before GPU
    /// teardown).
    void shutdown();

private:
    void ensureEngine(std::string_view preferredEngineId);
    void syncCompletedOrProgressiveTexture(gfx::IViewportBackend& backend);
    void launchRender(const scene::Scene& scene, uint64_t sceneVersion, uint32_t framePixelWidth,
                      uint32_t framePixelHeight, bool draft);
    void recordFailure(std::string reason, uint64_t sceneVersion, uint32_t targetW,
                       uint32_t targetH);
    [[nodiscard]] bool matchesRecordedFailure(uint64_t sceneVersion, uint32_t targetW,
                                              uint32_t targetH) const noexcept;
    void clearFailure() noexcept;
    [[nodiscard]] ViewportPreviewStatus buildStatus(bool paused) const;
    [[nodiscard]] bool isGpuEngine() const noexcept;
    [[nodiscard]] std::string shortEngineLabel() const;

    // Declare m_framebuffer BEFORE m_engine so reverse member destruction unconditionally joins
    // worker threads before destroying the framebuffer they write to.
    scene::Framebuffer m_framebuffer;
    std::unique_ptr<render::IRenderEngine> m_engine;
    std::string m_activeEngineId;

    // GPU upload staging buffer & last-good double-buffered display texture (zero flicker)
    std::vector<uint8_t> m_stagingRgba8;
    gfx::ViewportTexture m_displayTexture{};
    uint32_t m_textureWidth = 0;
    uint32_t m_textureHeight = 0;
    uint64_t m_uploadedRevision = 0;

    // In-flight & completed render tracking
    bool m_wasActiveLastFrame = false;
    bool m_inFlight = false;
    bool m_inFlightIsDraft = false;
    uint64_t m_inFlightSceneVersion = 0;
    uint32_t m_inFlightTargetW = 0;
    uint32_t m_inFlightTargetH = 0;

    bool m_hasCompletedPass = false;
    bool m_completedIsDraft = false;
    uint64_t m_completedSceneVersion = 0;
    uint32_t m_completedTargetW = 0;
    uint32_t m_completedTargetH = 0;
    double m_lastRenderMs = 0.0;

    // Circuit-breaker for failed renders so ViewportPreview NEVER retries a failing render in a
    // tight loop until sceneVersion, viewport size, or engine changes (or user re-enables preview).
    bool m_hasFailedPass = false;
    uint64_t m_failedSceneVersion = 0;
    uint32_t m_failedTargetW = 0;
    uint32_t m_failedTargetH = 0;
    std::string m_failedEngineId;
    std::string m_lastError;

    // Timing for progressive upload threshold and interaction/resize settle debounce
    std::chrono::steady_clock::time_point m_launchTime{};
    std::chrono::steady_clock::time_point m_lastUploadTime{};
    std::chrono::steady_clock::time_point m_lastInteractTime{};
    std::chrono::steady_clock::time_point m_lastSizeChangeTime{};
    uint32_t m_lastSeenTargetW = 0;
    uint32_t m_lastSeenTargetH = 0;
};

} // namespace rs::editor
