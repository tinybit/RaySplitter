#pragma once

#include "gfx/viewport_backend.hpp"
#include "scene/camera.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace rs::editor {

enum class GizmoTool {
    Select,
    Translate,
    Rotate,
    Scale,
};

enum class GizmoSpace {
    World,
    Local,
};

struct ViewportPaneState {
    const char* label = "";
    bool isOrtho = true;
    gfx::GridPlane gridPlane = gfx::GridPlane::XZ;
    gfx::ShadingMode shadingMode = gfx::ShadingMode::Shaded;
    bool showGrid = true;
    bool lockToRenderCamera = false; // Valid on slot 3 (Perspective/Camera pane)
    scene::Camera camera{};

    // Orbit angles for perspective pane (degrees)
    float orbitYawDeg = 35.0f;
    float orbitPitchDeg = 25.0f;
    float orbitDistance = 9.0f;
};

/// Manages the 2x2 Quad Viewport (Top, Front, Right ortho + Perspective/Render Camera),
/// interactive navigation, CPU ray-picking, ImGuizmo manipulation, and maximize toggle.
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

    void setTool(GizmoTool tool) noexcept { m_tool = tool; }
    [[nodiscard]] GizmoTool tool() const noexcept { return m_tool; }

    void setSpace(GizmoSpace space) noexcept { m_space = space; }
    [[nodiscard]] GizmoSpace space() const noexcept { return m_space; }
    void toggleSpace() noexcept {
        m_space = (m_space == GizmoSpace::World) ? GizmoSpace::Local : GizmoSpace::World;
    }

    void setSnapEnabled(bool enabled) noexcept { m_snapEnabled = enabled; }
    [[nodiscard]] bool snapEnabled() const noexcept { return m_snapEnabled; }

    void toggleMaximizeActive() noexcept;
    [[nodiscard]] bool isMaximized() const noexcept { return m_maximizedSlot.has_value(); }
    [[nodiscard]] uint32_t activeSlot() const noexcept { return m_activeSlot; }

    void toggleAllGrids() noexcept;

    [[nodiscard]] bool isGizmoActive() const noexcept {
        return m_gizmoWasUsing || m_orthoRotDragging || m_scaleDragging;
    }

    /// Cancels any active ImGuizmo or locked-camera drag and discards pending pre-drag snapshots.
    /// Must be called on document replacement (New/Open), Undo/Redo, or destructive selection loss.
    void cancelActiveInteractions() noexcept;

    /// Native multi-touch trackpad pinch-to-zoom hooks (fed from SDL_EVENT_PINCH_*).
    void onPinchBegin() noexcept;
    void onPinchUpdate(float scale) noexcept;
    void onPinchEnd() noexcept;

private:
    void syncPerspectiveOrbitCamera(ViewportPaneState& pane) const;
    bool drawSinglePane(uint32_t slot, float logicalWidth, float logicalHeight, scene::Scene& scene,
                        scene::Selection& selection, scene::UndoStack& undoStack,
                        gfx::IViewportBackend& backend);
    bool handlePaneNavigation(uint32_t slot, ViewportPaneState& pane, scene::Scene& scene,
                              scene::UndoStack& undoStack, glm::vec2 imageMin, float logicalWidth,
                              float logicalHeight, bool isHovered, bool leftPanActive);
    bool drawGizmoForPane(uint32_t slot, const ViewportPaneState& pane,
                          const scene::Camera& activeCam, glm::vec2 imageMin, glm::vec2 imageSize,
                          scene::Scene& scene, const scene::Selection& selection,
                          scene::UndoStack& undoStack, bool allowInteraction,
                          bool& outGizmoHovered);
    bool drawOrthoRotationGizmo(uint32_t slot, const ViewportPaneState& pane,
                                const scene::Camera& activeCam, glm::vec2 imageMin,
                                glm::vec2 imageSize, scene::Scene& scene,
                                const scene::Selection& selection, scene::UndoStack& undoStack,
                                bool allowInteraction, bool& outGizmoHovered);
    bool drawScaleGizmo(uint32_t slot, const ViewportPaneState& pane,
                        const scene::Camera& activeCam, glm::vec2 imageMin, glm::vec2 imageSize,
                        scene::Scene& scene, const scene::Selection& selection,
                        scene::UndoStack& undoStack, bool allowInteraction, bool& outGizmoHovered);

    std::array<ViewportPaneState, 4> m_panes;
    uint32_t m_activeSlot = 3;
    std::optional<uint32_t> m_maximizedSlot;

    GizmoTool m_tool = GizmoTool::Translate;
    GizmoSpace m_space = GizmoSpace::World;
    bool m_snapEnabled = false;
    float m_translateSnap = 0.25f;
    float m_rotateSnapDeg = 15.0f;
    float m_scaleSnap = 0.1f;

    // 1-finger Left-drag viewport panning state (distinguishes quick click pick vs pan drag)
    std::optional<uint32_t> m_leftPanArmedSlot;
    bool m_leftPanActive = false;

    // Native trackpad multi-touch pinch-to-zoom state
    bool m_pinchActive = false;
    float m_pendingPinchScale = 1.0f;
    std::optional<scene::Scene> m_pinchUndoSnapshot;

    // Undo coalescing across continuous ImGuizmo drags and locked Render Camera navigation
    bool m_gizmoWasUsing = false;
    uint32_t m_gizmoOwnerSlot = 0;
    std::optional<scene::Scene> m_preDragSnapshot;

    // Native 2D in-plane orthographic rotation ring state (exact drawn == hit ring in
    // Top/Front/Right)
    bool m_orthoRotDragging = false;
    uint32_t m_orthoRotOwnerSlot = 0;
    glm::vec2 m_orthoRotCenterScreen{0.0f};
    float m_orthoRotStartMouseAngle = 0.0f;
    float m_orthoRotPrevMouseAngle = 0.0f;
    float m_orthoRotAccumRad = 0.0f;
    glm::quat m_orthoRotStartQuat{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 m_orthoRotStartEulerDeg{0.0f};
    glm::vec3 m_orthoRotStartCamForward{0.0f, 0.0f, -1.0f};
    float m_orthoRotCamDist = 5.0f;

    // Native fixed-size 3D/2D scale gizmo state (constant screen size, never stretches with object)
    bool m_scaleDragging = false;
    uint32_t m_scaleOwnerSlot = 0;
    int m_scaleDragAxis = -1; // 0=X, 1=Y, 2=Z, 3=Uniform XYZ
    glm::vec2 m_scaleDragStartMouse{0.0f};
    glm::vec2 m_scaleDragAxisDir2D{1.0f, 0.0f};
    float m_scaleDragAxisLenPx = 60.0f;
    glm::vec3 m_scaleDragStartScale{1.0f};

    bool m_renderCamDragging = false;
    std::optional<scene::Scene> m_renderCamDragSnapshot;
};

} // namespace rs::editor
