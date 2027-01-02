#pragma once

#include "gfx/viewport_backend.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rs::editor {

enum class PreviewQualityPreset {
    Fast,
    Balanced,
    High,
    Custom,
};

/// Detached compute budget & engine choice for interactive Viewport Live Preview (IPR).
/// Shares scene look settings (lighting, HDRI, exposure, ACES, DoF, fog) for WYSIWYG look-dev.
struct ViewportPreviewSettings {
    std::string engineId;
    uint32_t samplesPerPixel = 16u;
    uint32_t maxBounces = 5u;
    float resolutionScale = 0.75f; // [0.25, 1.00] fraction of viewport frame pixels
    bool enableDenoise = true;
    // std::nullopt inherits `scene.renderSettings().pathTracer.denoiserBackend`.
    std::optional<scene::DenoiserBackend> denoiserBackend{};

    void applyPreset(PreviewQualityPreset preset) noexcept {
        switch (preset) {
        case PreviewQualityPreset::Fast:
            samplesPerPixel = 8u;
            maxBounces = 4u;
            resolutionScale = 0.50f;
            enableDenoise = false;
            return;
        case PreviewQualityPreset::Balanced:
            samplesPerPixel = 16u;
            maxBounces = 5u;
            resolutionScale = 0.75f;
            enableDenoise = true;
            return;
        case PreviewQualityPreset::High:
            samplesPerPixel = 48u;
            maxBounces = 6u;
            resolutionScale = 1.00f;
            enableDenoise = true;
            return;
        case PreviewQualityPreset::Custom:
            return;
        }
    }

    [[nodiscard]] static ViewportPreviewSettings fromPreset(PreviewQualityPreset preset) {
        ViewportPreviewSettings s{};
        s.applyPreset(preset);
        return s;
    }

    [[nodiscard]] PreviewQualityPreset matchingPreset() const noexcept {
        const bool checkDenoise = engineId.starts_with("pathtracer_");
        auto matches = [&](uint32_t spp, uint32_t bounces, float resScale, bool denoise) noexcept {
            return samplesPerPixel == spp && maxBounces == bounces &&
                   (!checkDenoise || enableDenoise == denoise) &&
                   std::abs(resolutionScale - resScale) < 0.01f;
        };
        if (matches(8u, 4u, 0.50f, false)) {
            return PreviewQualityPreset::Fast;
        }
        if (matches(16u, 5u, 0.75f, true)) {
            return PreviewQualityPreset::Balanced;
        }
        if (matches(48u, 6u, 1.00f, true)) {
            return PreviewQualityPreset::High;
        }
        return PreviewQualityPreset::Custom;
    }

    [[nodiscard]] bool operator==(const ViewportPreviewSettings& other) const noexcept {
        return engineId == other.engineId && samplesPerPixel == other.samplesPerPixel &&
               maxBounces == other.maxBounces && enableDenoise == other.enableDenoise &&
               denoiserBackend == other.denoiserBackend &&
               std::abs(resolutionScale - other.resolutionScale) < 1e-4f;
    }
};

struct ViewportPreviewStatus {
    gfx::ViewportTexture texture{};
    bool hasTexture = false;
    bool isRendering = false;
    bool isDraft = false;
    bool isPaused = false;
    bool isUpToDate = false;
    bool hasError = false;
    float progress = 0.0f;
    double lastRenderMs = 0.0;
    uint64_t launchCount = 0;
    uint64_t cancelCount = 0;
    uint64_t completedCount = 0;
    uint64_t failedCount = 0;
    std::string engineShortName;
    std::string lastError;
};

/// Asynchronous interactive ray-traced preview (IPR) controller for Render Camera viewport panes.
/// Uses a dedicated IViewportBackend image slot (slot 1, separate from RenderPanel's slot 0) and
/// automatically runs a fast interactive draft pass while dragging followed by a responsive refined
/// pass governed strictly by `ViewportPreviewSettings`. Pauses automatically while detached Render
/// Output is actively rendering, and circuit-breaks on engine failures so a failing pass can never
/// spin in a retry loop.
class ViewportPreview {
public:
    ViewportPreview() = default;
    ~ViewportPreview();

    ViewportPreview(const ViewportPreview&) = delete;
    ViewportPreview& operator=(const ViewportPreview&) = delete;

    /// Harvests any finished render or progressive tile into the GPU texture without launching or
    /// cancelling renders (safe to call before pane drawing using current status).
    [[nodiscard]] ViewportPreviewStatus pollStatus(gfx::IViewportBackend& backend,
                                                   bool paused = false);

    /// Authoritative once-per-frame state machine advance using the exact current-frame viewport
    /// pixel dimensions and detached preview compute budget. Never blocks the UI thread.
    [[nodiscard]] ViewportPreviewStatus update(const scene::Scene& scene, uint64_t sceneVersion,
                                               std::string_view preferredEngineId,
                                               const ViewportPreviewSettings& previewSettings,
                                               uint32_t framePixelWidth, uint32_t framePixelHeight,
                                               bool interacting, bool paused,
                                               gfx::IViewportBackend& backend);

    /// Called on frames when no viewport pane currently has Render Preview enabled.
    void deactivate() noexcept;

    /// Drops any stale preview texture / completed pass state and cancels in-flight renders
    /// (called on document replacement such as New/Open/OpenModel so old frames never survive).
    void invalidateTexture() noexcept;

    /// Cancels any active preview render and synchronously joins worker threads so detached Final
    /// Render Output never contends on CPU/GPU resources with an in-flight preview.
    void cancelAndWait();

    /// Cancels any active preview render and joins worker threads cleanly (call before GPU
    /// teardown).
    void shutdown();

private:
    void ensureEngine(std::string_view preferredEngineId);
    void syncCompletedOrProgressiveTexture(gfx::IViewportBackend& backend);
    void launchRender(const scene::Scene& scene, uint64_t sceneVersion,
                      const ViewportPreviewSettings& previewSettings, uint32_t framePixelWidth,
                      uint32_t framePixelHeight, bool draft);
    void recordFailure(std::string reason, uint64_t sceneVersion,
                       const ViewportPreviewSettings& settings, uint32_t targetW, uint32_t targetH,
                       bool isDraft);
    [[nodiscard]] bool matchesRecordedFailure(uint64_t sceneVersion,
                                              const ViewportPreviewSettings& settings,
                                              uint32_t targetW, uint32_t targetH,
                                              bool isDraft) const noexcept;
    [[nodiscard]] bool isInFailureCooldown(const ViewportPreviewSettings& settings,
                                           bool isDraft) const noexcept;
    void clearFailure() noexcept;
    [[nodiscard]] ViewportPreviewStatus buildStatus(bool paused) const;
    [[nodiscard]] bool isGpuEngine() const noexcept;
    [[nodiscard]] std::string shortEngineLabelForId(std::string_view engineId) const;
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
    bool m_displayTextureIsPartial = false;

    // In-flight & completed render tracking
    bool m_wasActiveLastFrame = false;
    bool m_inFlight = false;
    bool m_inFlightIsDraft = false;
    uint64_t m_inFlightSceneVersion = 0;
    ViewportPreviewSettings m_inFlightSettings{};
    uint32_t m_inFlightTargetW = 0;
    uint32_t m_inFlightTargetH = 0;

    bool m_hasCompletedPass = false;
    bool m_completedIsDraft = false;
    uint64_t m_completedSceneVersion = 0;
    ViewportPreviewSettings m_completedSettings{};
    uint32_t m_completedTargetW = 0;
    uint32_t m_completedTargetH = 0;
    double m_lastRenderMs = 0.0;
    bool m_hasLastObservedSettings = false;
    ViewportPreviewSettings m_lastObservedSettings{};

    // Circuit-breaker for failed renders and failed engine creation so ViewportPreview NEVER
    // retries a failing render/engine in a tight loop until inputs change or cooldown elapses.
    bool m_hasFailedPass = false;
    bool m_failedIsDraft = false;
    uint64_t m_failedSceneVersion = 0;
    ViewportPreviewSettings m_failedSettings{};
    uint32_t m_failedTargetW = 0;
    uint32_t m_failedTargetH = 0;
    std::string m_failedEngineId;
    std::string m_failedEngineCreateId;
    std::string m_failedEngineCreateError;
    std::string m_lastError;
    uint32_t m_consecutiveFailures = 0;
    std::chrono::steady_clock::time_point m_lastFailureTime{};

    // Timing for progressive upload threshold and interaction/resize settle debounce
    std::chrono::steady_clock::time_point m_launchTime{};
    std::chrono::steady_clock::time_point m_lastUploadTime{};
    std::chrono::steady_clock::time_point m_lastInteractTime{};
    std::chrono::steady_clock::time_point m_lastSizeChangeTime{};
    uint32_t m_lastSeenTargetW = 0;
    uint32_t m_lastSeenTargetH = 0;

    // Monotonic IPR lifecycle counters for Lua `rs.ui.state()` & infinite-loop regression detection
    uint64_t m_launchCount = 0;
    uint64_t m_cancelCount = 0;
    uint64_t m_completedCount = 0;
    uint64_t m_failedCount = 0;
};

} // namespace rs::editor
