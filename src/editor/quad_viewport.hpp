#pragma once

#include "editor/transform_gizmo.hpp"
#include "gfx/viewport_backend.hpp"
#include "scene/camera.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <array>
#include <cstdint>
#include <optional>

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
    scene::Camera camera{};

    // Orbit angles for perspective view mode (degrees)
    float orbitYawDeg = 35.0f;
    float orbitPitchDeg = 25.0f;
    float orbitDistance = 9.5f;
};

/// Manages the 2x2 Quad Viewport (Top, Front, Right ortho + Perspective/Render Camera),
/// interactive navigation, CPU ray-picking, unified native TransformGizmo, and maximize toggle.
class QuadViewport {
public:
    QuadViewport();

    void resetCameras();
    void frameSelection(const scene::Scene& scene, const scene::Selection& selection,
                        bool allPanes);

    /// Draws the central Quad Viewport panel (or single maximized viewport).
    /// Returns true if the scene was mutated (e.g., via gizmo drag or camera view navigation).
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              gfx::IViewportBackend& backend);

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

    /// Cancels any active gizmo or locked-camera drag and discards pending pre-drag snapshots.
    /// Must be called on document replacement (New/Open), Undo/Redo, or destructive selection loss.
    void cancelActiveInteractions() noexcept;

    /// Native multi-touch trackpad pinch-to-zoom hooks (fed from SDL_EVENT_PINCH_*).
    void onPinchBegin() noexcept;
    void onPinchUpdate(float scale) noexcept;
    void onPinchEnd() noexcept;

private:
    void applyViewMode(ViewportPaneState& pane, ViewportViewMode mode, bool resetTarget) const;
    void syncPerspectiveOrbitCamera(ViewportPaneState& pane) const;
    bool drawSinglePane(uint32_t slot, float logicalWidth, float logicalHeight, scene::Scene& scene,
                        scene::Selection& selection, scene::UndoStack& undoStack,
                        gfx::IViewportBackend& backend);
    bool handlePaneNavigation(uint32_t slot, ViewportPaneState& pane, scene::Scene& scene,
                              scene::UndoStack& undoStack, glm::vec2 imageMin, float logicalWidth,
                              float logicalHeight, bool isHovered, bool leftPanActive);

    std::array<ViewportPaneState, 4> m_panes;
    uint32_t m_activeSlot = 3;
    std::optional<uint32_t> m_maximizedSlot;

    GizmoSettings m_gizmoSettings{};
    TransformGizmo m_gizmo{};

    // 1-finger Left-drag viewport panning state (distinguishes quick click pick vs pan drag)
    std::optional<uint32_t> m_leftPanArmedSlot;
    bool m_leftPanActive = false;

    // Native trackpad multi-touch pinch-to-zoom state
    bool m_pinchActive = false;
    float m_pendingPinchScale = 1.0f;
    std::optional<scene::Scene> m_pinchUndoSnapshot;

    // Undo coalescing for locked Render Camera navigation
    bool m_renderCamDragging = false;
    std::optional<scene::Scene> m_renderCamDragSnapshot;
};

} // namespace rs::editor
