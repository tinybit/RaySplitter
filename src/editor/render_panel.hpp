#pragma once

#include "core/result.hpp"
#include "gfx/viewport_backend.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct SDL_Window;

namespace rs::editor {

/// Detached Render Output window with asynchronous multi-threaded ray tracing,
/// live tile-by-tile streaming texture updates, zoom/pan inspection, and PNG export.
class RenderPanel {
public:
    RenderPanel();
    ~RenderPanel();

    RenderPanel(const RenderPanel&) = delete;
    RenderPanel& operator=(const RenderPanel&) = delete;

    void open() noexcept {
        m_open = true;
        m_pendingRaiseFrames = 3;
    }
    void openSettingsWindow() noexcept {
        m_settingsWindowOpen = true;
        m_pendingSettingsRaiseFrames = 3;
    }
    [[nodiscard]] bool isOpen() const noexcept { return m_open; }
    [[nodiscard]] bool isSettingsWindowOpen() const noexcept { return m_settingsWindowOpen; }
    [[nodiscard]] bool isDetached() const noexcept { return m_detachedWindow; }
    void setDetached(bool detached) noexcept {
        m_detachedWindow = detached;
        if (detached) {
            m_open = true;
            m_pendingRaiseFrames = 3;
        } else {
            m_open = false;
            m_configuredWindowId = 0;
            m_pendingRaiseFrames = 0;
        }
    }
    [[nodiscard]] bool hasOpenWindow() const noexcept {
        return (m_detachedWindow && m_open) || m_settingsWindowOpen;
    }
    [[nodiscard]] bool isOutputOrSettingsFocused() const noexcept { return m_anyPanelFocused; }
    [[nodiscard]] SDL_Window* renderWindowHandle() const noexcept { return m_renderWindow; }
    [[nodiscard]] bool isRendering() const noexcept;
    [[nodiscard]] bool hasImage() const noexcept {
        return m_framebuffer.width() > 0 && m_framebuffer.height() > 0;
    }
    [[nodiscard]] bool hasExportableImage() const noexcept {
        return !isRendering() && hasImage() && m_hasValidRenderImage;
    }
    [[nodiscard]] render::RenderState lastRenderState() const noexcept {
        if (m_startFailed) {
            return render::RenderState::Failed;
        }
        return m_engine ? m_engine->progress().state : render::RenderState::Idle;
    }
    [[nodiscard]] const std::string& lastRenderError() const noexcept { return m_lastError; }
    [[nodiscard]] float currentZoom() const noexcept { return m_zoom; }
    [[nodiscard]] bool isFitToWindow() const noexcept { return m_fitToWindow; }
    [[nodiscard]] std::string_view selectedEngineId() const noexcept {
        if (m_selectedEngineIndex < m_engines.size()) {
            return m_engines[m_selectedEngineIndex].id;
        }
        return {};
    }
    void setSelectedEngineId(std::string_view engineId);

    /// Optional hook invoked right before launching a final render (e.g., to cancel & join Live
    /// Preview so two ray-tracing engines never contend on CPU/GPU resources).
    void setBeforeRenderCallback(std::function<void()> cb) { m_beforeRenderCb = std::move(cb); }

    /// Freezes a SceneSnapshot and launches an asynchronous CPU/GPU render (exception-safe).
    /// Set `openDetachedWindow = true` only when popping out a standalone OS window; the unified
    /// Render Studio displays final renders in-place inside the center viewport by default.
    void startRender(const scene::Scene& scene, bool openDetachedWindow = false);
    void cancelRender() noexcept;

    /// Cancels any active render and joins worker threads cleanly (called before app shutdown).
    void shutdown();

    /// Commits any pending coalesced Render Options undo snapshot into `undoStack`.
    void commitPendingEdit(const scene::Scene& currentScene, scene::UndoStack& undoStack);

    /// Discards any pending coalesced Render Options undo snapshot (called on New/Open/OpenModel).
    void resetPendingEdit() noexcept;

    /// Cancels any active render and clears prior scene's rendered image (called on New/Open).
    void clearImageForNewScene();

    /// Updates the detected physical pixel resolution of the host display (for the Native preset).
    void setNativeDisplaySize(uint32_t pixelWidth, uint32_t pixelHeight) noexcept {
        if (pixelWidth > 0 && pixelHeight > 0) {
            m_nativeDisplayWidth = pixelWidth;
            m_nativeDisplayHeight = pixelHeight;
        }
    }

    /// Copies the current completed render framebuffer into an 8-bit RGBA snapshot for async PNG
    /// export at dialog invocation time (C7-017).
    [[nodiscard]] bool captureRgba8Snapshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                            uint32_t& outHeight) const;

    /// Exports the current rendered framebuffer to PNG on disk.
    [[nodiscard]] core::Result<void> savePngToDisk(const std::filesystem::path& path) const;

    /// Native multi-touch trackpad pinch-to-zoom hooks for pixel-peeping the rendered image.
    void onPinchBegin() noexcept;
    void onPinchUpdate(float scale) noexcept;
    void onPinchEnd() noexcept;

    /// Displays an export confirmation or error notice right inside the Render Output viewer.
    void setExportFeedback(std::string message, bool isError);

    /// Draws the in-place 2D Final Render viewer inside the center "Viewports" dock window
    /// (Blender-style F12 -> Esc non-destructive flow).
    bool drawEmbeddedViewer(scene::Scene& scene, const scene::Selection& selection,
                            scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                            bool& outRequestSavePng, bool& outRequestBackToLive,
                            bool& outRequestPopOut);

    /// Draws the docked "Render Settings" panel on the right studio dock (tabbed cleanly beside
    /// Inspector while in Render Studio mode).
    bool drawDockedSettings(scene::Scene& scene, const scene::Selection& selection,
                            scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                            uint32_t targetDockId, bool focusThisFrame, bool& outRequestStartFinal,
                            bool* outRequestOpenHdri = nullptr);

    /// Draws optional popped-out detached Render Output window when `isDetached()` is enabled.
    bool draw(scene::Scene& scene, const scene::Selection& selection, scene::UndoStack& undoStack,
              gfx::IViewportBackend& backend, bool& outRequestSavePng,
              bool* outRequestOpenHdri = nullptr);

    [[nodiscard]] std::string statusSummary() const;

private:
    void ensureEngineSelected();
    void syncTextureIfNeeded(gfx::IViewportBackend& backend);
    void refreshValidRenderImage() noexcept;
    [[nodiscard]] glm::vec3 resolveFocusTarget(const scene::Scene& scene,
                                               const scene::Selection& selection) const noexcept;
    void drawEngineCombo(bool rendering);
    bool drawRenderSettingsContent(scene::Scene& scene, const scene::Selection& selection,
                                   scene::UndoStack& undoStack, bool includeEngineSelector,
                                   bool showHeaderTitle, bool* outRequestOpenHdri);
    bool drawSettingsWindow(scene::Scene& scene, const scene::Selection& selection,
                            scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                            bool* outRequestOpenHdri);
    bool drawViewerContent(scene::Scene& scene, const scene::Selection& selection,
                           scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                           bool embeddedInViewport, bool& outRequestSavePng,
                           bool& outRequestBackToLive, bool& outRequestPopOut,
                           bool& outRequestDockInPlace, bool* outRequestOpenHdri);
    void flushPendingUndo(const scene::Scene& currentScene, scene::UndoStack& undoStack);
    template <typename RestorePrevFn>
    void trackLazyOptionUndo(scene::Scene& scene, bool editedThisFrame, scene::UndoStack& undoStack,
                             const char* label, RestorePrevFn&& restorePrevFn);

    bool m_open = false;
    bool m_detachedWindow = false;
    int m_pendingRaiseFrames = 0;
    bool m_settingsWindowOpen = false;
    int m_pendingSettingsRaiseFrames = 0;
    bool m_showSettingsSidebar = false;
    float m_settingsSidebarWidth = 320.0f;
    uint32_t m_configuredWindowId = 0;
    uint32_t m_configuredSettingsWindowId = 0;
    bool m_anyPanelFocused = false;
    SDL_Window* m_renderWindow = nullptr;
    std::vector<render::RenderEngineInfo> m_engines;
    size_t m_selectedEngineIndex = 0;
    std::function<void()> m_beforeRenderCb;

    // Declare m_framebuffer BEFORE m_engine so reverse member destruction unconditionally joins
    // worker threads before destroying the framebuffer they write to.
    scene::Framebuffer m_framebuffer;
    std::unique_ptr<render::IRenderEngine> m_engine;

    std::vector<uint8_t> m_stagingRgba8;
    uint32_t m_textureWidth = 0;
    uint32_t m_textureHeight = 0;
    uint64_t m_uploadedRevision = 0;
    uint64_t m_failedUploadRevision = 0;
    gfx::ViewportTexture m_displayTexture{};
    bool m_hasValidRenderImage = false;
    bool m_startFailed = false;

    // Coalesced undo state for continuous Render Options widget drags (tagged by widget ID)
    std::optional<scene::Scene> m_pendingUndoSnapshot;
    std::string m_pendingUndoLabel;
    uint32_t m_pendingEditWidgetId = 0;

    // Viewer zoom/pan & multi-touch trackpad pinch state
    bool m_fitToWindow = true;
    float m_zoom = 1.0f;
    glm::vec2 m_panOffset{0.0f};
    bool m_pinchActive = false;
    float m_pendingPinchScale = 1.0f;
    std::string m_lastError;
    std::string m_exportMessage;
    bool m_exportMessageIsError = false;

    // Resolution UX & high-res preview upload throttling
    uint32_t m_nativeDisplayWidth = 3840;
    uint32_t m_nativeDisplayHeight = 2160;
    bool m_lockAspect = false;
    render::RenderConfig m_lastRenderConfig{};
    bool m_hasRenderConfig = false;
    std::chrono::steady_clock::time_point m_lastTextureUploadTime{};
};

} // namespace rs::editor
