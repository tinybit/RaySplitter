#pragma once

#include "editor/transform_gizmo.hpp"
#include "editor/viewport_preview.hpp"
#include "gfx/viewport_backend.hpp"
#include "render/registry.hpp"
#include "scene/camera.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <glm/glm.hpp>
#include <optional>
#include <string_view>
#include <vector>

struct SDL_Window;

namespace rs::editor {

enum class ViewportViewMode {
    Perspective,
    RenderCamera,
    Top,
    Bottom,
    Front,
    Back,
    Right,
    Left,
};

struct ViewportPaneState {
    ViewportViewMode viewMode = ViewportViewMode::Top;
    bool isOrtho = true;
    gfx::GridPlane gridPlane = gfx::GridPlane::XZ;
    gfx::ShadingMode shadingMode = gfx::ShadingMode::Shaded;
    bool showGrid = true;
    bool lockToRenderCamera = false;
    bool showRenderPreview = false;
    scene::Camera camera{};

    // Orbit angles for perspective view mode (degrees)
    float orbitYawDeg = 35.0f;
    float orbitPitchDeg = 25.0f;
    float orbitDistance = 9.5f;
};

/// Optional studio action bar bridged between QuadViewport's Render Studio header and EditorApp.
struct ViewportRenderStudioBar {
    bool active = false;
    bool hasFinalRender = false;
    bool isFinalRendering = false;
    bool requestRenderFinal = false;
    bool requestViewFinal = false;
    std::string selectedEngineId;
    bool engineChanged = false;
};

/// Manages the 2x2 Quad Viewport (Top, Front, Right ortho + Perspective/Render Camera),
/// interactive navigation, CPU ray-picking, unified native TransformGizmo, maximize toggle,
/// and live in-viewport ray-traced Render Preview (IPR).
class QuadViewport {
public:
    QuadViewport();
    ~QuadViewport();

    QuadViewport(const QuadViewport&) = delete;
    QuadViewport& operator=(const QuadViewport&) = delete;

    void resetCameras();

    /// Frames the active selection (or combined visible scene bounds when empty) in the active
    /// pane or all 4 panes. Pass `undoStack` to allow framing locked Render Camera panes with
    /// Undo support; returns true if the scene's Render Camera was mutated.
    bool frameSelection(scene::Scene& scene, const scene::Selection& selection, bool allPanes,
                        scene::UndoStack* undoStack = nullptr);

    /// Cancels any active viewport preview worker threads cleanly (call before GPU teardown).
    void shutdown();

    /// Draws the central Quad Viewport panel (or single maximized viewport).
    /// Increments `sceneVersion` and returns true if the scene was mutated (e.g., via gizmo drag
    /// or locked Render Camera navigation). Set `pausePreview = true` while Render Output is
    /// actively rendering so two ray-tracing engines never contend on CPU/GPU.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              gfx::IViewportBackend& backend, uint64_t& sceneVersion,
              std::string_view preferredEngineId, bool pausePreview = false,
              ViewportRenderStudioBar* studioBar = nullptr);

    /// Enters unified Render Studio mode: saves prior Quad/Maximize/Pane state, maximizes a
    /// Render Camera pane, and enables Live Preview immediately.
    void enterRenderStudio() noexcept;

    /// Exits unified Render Studio mode: restores the exact prior Edit Quad/Maximize/Pane state.
    void exitRenderStudio() noexcept;

    [[nodiscard]] bool isInRenderStudio() const noexcept { return m_renderStudioActive; }

    [[nodiscard]] bool isPreviewRendering() const noexcept { return m_previewStatus.isRendering; }
    [[nodiscard]] const ViewportPreviewStatus& previewStatus() const noexcept {
        return m_previewStatus;
    }

    /// Stops and disables live viewport preview across all panes (e.g. on Escape).
    void stopAllPreviews() noexcept;

    /// Drops any stale preview texture and cancels in-flight preview passes (call on New/Open).
    void invalidatePreview() noexcept;

    /// Synchronously cancels and joins any in-flight preview worker before Final Render Output
    /// launches so CPU/GPU engines never contend.
    void pausePreviewForFinalRender();

    void setTool(GizmoTool tool) noexcept { m_gizmoSettings.tool = tool; }
    [[nodiscard]] GizmoTool tool() const noexcept { return m_gizmoSettings.tool; }

    void setSpace(GizmoSpace space) noexcept { m_gizmoSettings.space = space; }
    [[nodiscard]] GizmoSpace space() const noexcept { return m_gizmoSettings.space; }
    void toggleSpace() noexcept {
        m_gizmoSettings.space =
            (m_gizmoSettings.space == GizmoSpace::World) ? GizmoSpace::Local : GizmoSpace::World;
    }

    void setSnapEnabled(bool enabled) noexcept { m_gizmoSettings.snapEnabled = enabled; }
    [[nodiscard]] bool snapEnabled() const noexcept { return m_gizmoSettings.snapEnabled; }

    void toggleMaximizeActive() noexcept;
    [[nodiscard]] bool isMaximized() const noexcept { return m_maximizedSlot.has_value(); }
    [[nodiscard]] uint32_t activeSlot() const noexcept { return m_activeSlot; }

    void toggleAllGrids() noexcept;

    [[nodiscard]] bool isGizmoActive() const noexcept { return m_gizmo.isActive(); }
    [[nodiscard]] bool isFlyModeActive() const noexcept { return m_flySlot.has_value(); }
    [[nodiscard]] SDL_Window* flyModeWindow() const noexcept { return m_flyTargetWindow; }

    /// Exits FPS Fly Mode cleanly and commits a coalesced Undo entry if the Render Camera moved.
    void exitFlyMode(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Cancels an active gizmo drag and reverts `scene` to its pre-drag snapshot (e.g., Escape).
    /// Returns true if the scene was reverted.
    bool cancelActiveDragAndRevert(scene::Scene& scene);

    /// Commits any in-progress gizmo drag, Render Camera drag/pinch/wheel, or Fly Mode undo
    /// snapshot and clears all active viewport gesture state cleanly.
    void commitActiveInteractions(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Cancels any active gizmo, Fly Mode, or locked-camera drag and discards pending pre-drag
    /// snapshots. Must be called on document replacement (New/Open) or shutdown.
    void cancelActiveInteractions() noexcept;

    /// Native multi-touch trackpad pinch-to-zoom hooks (fed from SDL_EVENT_PINCH_*).
    void onPinchBegin() noexcept;
    void onPinchUpdate(float scale) noexcept;
    void onPinchEnd() noexcept;
    void clearPendingGestures() noexcept {
        m_pinchActive = false;
        m_pendingPinchScale = 1.0f;
    }

    /// Raw relative mouse/trackpad & scroll hooks while Fly Mode is active.
    void onFlyMouseMotion(float relX, float relY) noexcept;
    void onFlyScroll(float wheelY) noexcept;

private:
    void applyViewMode(ViewportPaneState& pane, ViewportViewMode mode, bool resetTarget) const;
    void syncPerspectiveOrbitCamera(ViewportPaneState& pane) const;
    void enterFlyMode(uint32_t slot, const scene::Scene& scene);
    bool updateFlyMode(scene::Scene& scene);
    [[nodiscard]] bool hasAnyActivePreviewPane() const noexcept;
    [[nodiscard]] bool isPreviewInteracting() const noexcept;
    void flushWheelUndoIfSettled(const scene::Scene& scene, scene::UndoStack& undoStack,
                                 bool forceCommit);
    bool drawSinglePane(uint32_t slot, float logicalWidth, float logicalHeight, scene::Scene& scene,
                        scene::Selection& selection, scene::UndoStack& undoStack,
                        gfx::IViewportBackend& backend, uint32_t& outPreviewFrameW,
                        uint32_t& outPreviewFrameH, ViewportRenderStudioBar* studioBar);
    bool handlePaneNavigation(uint32_t slot, ViewportPaneState& pane, scene::Scene& scene,
                              scene::UndoStack& undoStack, glm::vec2 imageMin, float logicalWidth,
                              float logicalHeight, glm::vec2 frameMin, glm::vec2 frameSize,
                              const scene::Camera& adjustedRenderCam, bool isHovered,
                              bool spacePanActive, bool navDragActive);

    std::array<ViewportPaneState, 4> m_panes;
    std::array<float, 4> m_paneAspects{1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t m_activeSlot = 3;
    std::optional<uint32_t> m_maximizedSlot;

    // Saved Edit-mode Quad layout restored seamlessly upon exiting Render Studio
    bool m_renderStudioActive = false;
    uint32_t m_studioSlot = 3;
    uint32_t m_savedEditActiveSlot = 3;
    std::optional<uint32_t> m_savedEditMaximizedSlot;
    ViewportViewMode m_savedStudioPaneMode = ViewportViewMode::Perspective;
    bool m_savedStudioPanePreview = false;

    GizmoSettings m_gizmoSettings{};
    TransformGizmo m_gizmo{};

    // Live in-viewport ray-traced Render Preview (IPR) shared across Render Camera panes
    std::vector<render::RenderEngineInfo> m_previewEngines;
    ViewportPreview m_viewportPreview{};
    ViewportPreviewSettings m_previewSettings{};
    ViewportPreviewStatus m_previewStatus{};

    // Left-drag marquee box selection state (distinguishes quick click pick vs box select)
    std::optional<uint32_t> m_marqueeArmedSlot;
    glm::vec2 m_marqueeStartScreen{0.0f};
    bool m_marqueeActive = false;

    // Space + Left-drag universal viewport pan state
    std::optional<uint32_t> m_spacePanSlot;
    bool m_spacePanStartedThisFrame = false;

    // Right / Middle / Alt+Left viewport navigation drag owner pane
    std::optional<uint32_t> m_navDragSlot;
    int m_navDragButton = -1;
    bool m_navDragStartedThisFrame = false;

    // Native trackpad multi-touch pinch-to-zoom state
    bool m_pinchActive = false;
    float m_pendingPinchScale = 1.0f;
    std::optional<scene::Scene> m_pinchUndoSnapshot;

    // Coalesced inertial trackpad / mouse-wheel zoom undo & Draft-mode state
    std::optional<scene::Scene> m_wheelUndoSnapshot;
    std::chrono::steady_clock::time_point m_lastWheelZoomTime{};

    // Undo coalescing for locked Render Camera navigation
    bool m_renderCamDragging = false;
    std::optional<scene::Scene> m_renderCamDragSnapshot;

    // Host SDL window tracking for multi-monitor undocked Viewports Fly Mode
    SDL_Window* m_viewportWindow = nullptr;
    SDL_Window* m_flyTargetWindow = nullptr;

    // First-person grounded WASD + trackpad/mouse free-look Fly Mode state
    std::optional<uint32_t> m_flySlot;
    float m_flyYawRad = 0.0f;
    float m_flyPitchRad = 0.0f;
    float m_flyFocusDist = 8.0f;
    float m_flySpeed = 5.5f;
    float m_flyPendingDeltaX = 0.0f;
    float m_flyPendingDeltaY = 0.0f;
    bool m_flySkipFirstMotionFrame = false;
    bool m_flyMovedThisFrame = false;
    glm::vec3 m_flyStartUp{0.0f, 1.0f, 0.0f};
    std::optional<scene::Scene> m_flyUndoSnapshot;
};

} // namespace rs::editor
