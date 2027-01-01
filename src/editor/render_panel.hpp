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

namespace rs::editor {

/// Interactive live progressive Render Output panel backed by any rs::render::IRenderEngine.
/// Streams completed tiles to IViewportBackend::updateImageTexture at 60Hz, supports zoom/pan,
/// pixel RGB inspection, cancellation, and atomic PNG export.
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
    [[nodiscard]] bool hasOpenWindow() const noexcept { return m_open || m_settingsWindowOpen; }
    [[nodiscard]] bool isRendering() const noexcept;
    [[nodiscard]] bool hasImage() const noexcept {
        return m_framebuffer.width() > 0 && m_framebuffer.height() > 0;
    }
    [[nodiscard]] std::string_view selectedEngineId() const noexcept {
        if (m_selectedEngineIndex < m_engines.size()) {
            return m_engines[m_selectedEngineIndex].id;
        }
        return {};
    }

    /// Optional hook invoked right before launching a final render (e.g., to cancel & join Live
    /// Preview so two ray-tracing engines never contend on CPU/GPU resources).
    void setBeforeRenderCallback(std::function<void()> cb) { m_beforeRenderCb = std::move(cb); }

    /// Freezes a SceneSnapshot and launches an asynchronous CPU render.
    void startRender(const scene::Scene& scene);
    void cancelRender() noexcept;

    /// Cancels any active render and joins worker threads cleanly (called before app shutdown).
    void shutdown();

    /// Discards any pending coalesced Render Options undo snapshot (called on New/Open/Undo/Redo).
    void resetPendingEdit() noexcept;

    /// Updates the detected physical pixel resolution of the host display (for the Native preset).
    void setNativeDisplaySize(uint32_t pixelWidth, uint32_t pixelHeight) noexcept {
        if (pixelWidth > 0 && pixelHeight > 0) {
            m_nativeDisplayWidth = pixelWidth;
            m_nativeDisplayHeight = pixelHeight;
        }
    }

    /// Exports the current rendered framebuffer to PNG on disk.
    [[nodiscard]] core::Result<void> savePngToDisk(const std::filesystem::path& path) const;

    /// Displays an export confirmation or error notice right inside the Render Output window.
    void setExportFeedback(std::string message, bool isError);

    /// Draws the Render Output window when open.
    /// Sets `outRequestSavePng = true` when the user clicks "Save PNG...".
    /// Sets `*outRequestOpenHdri = true` when the user clicks Browse for an Environment Map.
    /// Returns true if scene render settings were mutated.
    bool draw(scene::Scene& scene, const scene::Selection& selection, scene::UndoStack& undoStack,
              gfx::IViewportBackend& backend, bool& outRequestSavePng,
              bool* outRequestOpenHdri = nullptr);

    [[nodiscard]] std::string statusSummary() const;

private:
    void ensureEngineSelected();
    void syncTextureIfNeeded(gfx::IViewportBackend& backend);
    [[nodiscard]] glm::vec3 resolveFocusTarget(const scene::Scene& scene,
                                               const scene::Selection& selection) const noexcept;
    void drawEngineCombo(bool rendering);
    bool drawRenderSettingsContent(scene::Scene& scene, const scene::Selection& selection,
                                   scene::UndoStack& undoStack, bool includeEngineSelector,
                                   bool showHeaderTitle, bool* outRequestOpenHdri);
    bool drawSettingsWindow(scene::Scene& scene, const scene::Selection& selection,
                            scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                            bool* outRequestOpenHdri);
    void flushPendingUndo(const scene::Scene& currentScene, scene::UndoStack& undoStack);
    template <typename RestorePrevFn>
    void trackLazyOptionUndo(scene::Scene& scene, bool editedThisFrame, scene::UndoStack& undoStack,
                             const char* label, RestorePrevFn&& restorePrevFn);

    bool m_open = false;
    int m_pendingRaiseFrames = 0;
    bool m_settingsWindowOpen = false;
    int m_pendingSettingsRaiseFrames = 0;
    bool m_showSettingsSidebar = false;
    float m_settingsSidebarWidth = 320.0f;
    uint32_t m_configuredWindowId = 0;
    uint32_t m_configuredSettingsWindowId = 0;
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
    gfx::ViewportTexture m_displayTexture{};

    // Coalesced undo state for continuous Render Options widget drags
    std::optional<scene::Scene> m_pendingUndoSnapshot;
    std::string m_pendingUndoLabel;

    // Viewer zoom/pan state
    bool m_fitToWindow = true;
    float m_zoom = 1.0f;
    glm::vec2 m_panOffset{0.0f};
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
