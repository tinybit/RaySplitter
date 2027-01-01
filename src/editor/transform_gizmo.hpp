#pragma once

#include "core/ids.hpp"
#include "core/math.hpp"
#include "gfx/viewport_backend.hpp"
#include "scene/camera.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <optional>
#include <string>
#include <vector>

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

struct GizmoPaneContext {
    uint32_t slot = 0;
    bool isOrtho = false;
    gfx::GridPlane gridPlane = gfx::GridPlane::XZ;
    bool lockToRenderCamera = false;
    scene::Camera camera{};
    glm::vec2 imageMin{0.0f};
    glm::vec2 imageSize{1.0f};
    bool allowInteraction = false;
};

struct GizmoSettings {
    GizmoTool tool = GizmoTool::Translate;
    GizmoSpace space = GizmoSpace::World;
    bool snapEnabled = false;
    float translateSnap = 0.25f;
    float rotateSnapDeg = 15.0f;
    float scaleSnap = 0.1f;
};

/// Unified native studio transform gizmo for Move, Rotate, and Scale across all 4 viewports.
/// Shares one crisp, sharp visual language (axis colors, translucent 2D plane squares, center
/// handle, warm orange active highlight, white-with-shadow readout) with pixel-exact hit testing,
/// constant screen-space sizing, smooth out-of-pane drags, and zero external ImGuizmo state.
class TransformGizmo {
public:
    /// Draws and updates the gizmo for one viewport pane.
    /// Returns true if the scene was mutated on this frame.
    bool drawForPane(const GizmoPaneContext& ctx, const GizmoSettings& settings,
                     scene::Scene& scene, const scene::Selection& selection,
                     scene::UndoStack& undoStack, bool& outHovered);

    /// Finalizes any active drag if the mouse button was released outside the owner pane or the
    /// owner pane was hidden / selection cleared. Call once at the end of QuadViewport::draw().
    void finishFrame(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Commits any in-progress drag into `undoStack` (if mutated) and ends the drag cleanly.
    /// Call before Undo/Redo/Delete/Duplicate/Group so pre-drag state is never silently dropped.
    void commitAndEnd(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Cancels an active drag and restores `scene` to the pre-drag snapshot (e.g., on Escape).
    /// Returns true if the scene was reverted.
    bool cancelAndRevert(scene::Scene& scene);

    /// Immediately cancels any active drag and discards its pending undo snapshot without touching
    /// the scene (for document replacement New/Open or shutdown).
    void cancel() noexcept;

    [[nodiscard]] bool isActive() const noexcept { return m_active; }
    [[nodiscard]] uint32_t ownerSlot() const noexcept { return m_ownerSlot; }

private:
    enum class HandleKind {
        None,
        AxisX,
        AxisY,
        AxisZ,
        PlaneYZ, // Normal = X
        PlaneXZ, // Normal = Y
        PlaneXY, // Normal = Z
        Center,  // Screen-plane move / Screen-axis roll / Uniform XYZ scale
    };

    struct StartObjectState {
        core::ObjectId id{};
        core::Transform transform{};
        glm::mat4 modelMatrix{1.0f};
    };

    void commitDragUndo(scene::Scene& scene, scene::UndoStack& undoStack);

    bool m_active = false;
    uint32_t m_ownerSlot = 0;
    GizmoTool m_dragTool = GizmoTool::Select;
    GizmoSpace m_dragSpace = GizmoSpace::World;
    HandleKind m_dragHandle = HandleKind::None;
    bool m_dragHasMoved = false;

    // Frozen target captured at drag start so external selection changes never corrupt drags.
    scene::SelectionKind m_dragTargetKind = scene::SelectionKind::None;
    uint64_t m_dragTargetId = 0;

    std::optional<scene::Scene> m_preDragSnapshot;
    std::vector<StartObjectState> m_startObjects;
    std::string m_dragUndoLabel;

    // Captured start state for drift-free cumulative drags
    glm::vec3 m_startPos{0.0f};
    glm::quat m_startQuat{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 m_startEulerDeg{0.0f};
    glm::vec3 m_startScale{1.0f};
    glm::vec3 m_startCamForward{0.0f, 0.0f, -1.0f};
    glm::vec3 m_startCamUp{0.0f, 1.0f, 0.0f};
    float m_startCamDist = 5.0f;

    // Per-tool drag geometry captured at click-down
    glm::vec3 m_dragAxes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    glm::vec3 m_dragPlaneNormal{0.0f, 1.0f, 0.0f};
    glm::vec3 m_dragPlaneHitStart{0.0f};
    bool m_dragPlaneValid = false;

    glm::vec2 m_dragCenterScreen{0.0f};
    glm::vec2 m_dragStartMouse{0.0f};
    glm::vec2 m_dragDir2D{1.0f, 0.0f};
    float m_dragLengthPx = 60.0f;

    // Rotation tracking (unwrapped continuous angle)
    glm::vec3 m_rotAxisWorld{0.0f, 1.0f, 0.0f};
    glm::vec3 m_rotStartVecWorld{1.0f, 0.0f, 0.0f};
    bool m_rotUse3DPlane = false;
    bool m_rotUseLinearTangent = false;
    glm::vec2 m_rotTangent2D{1.0f, 0.0f};
    float m_rotStartScreenAngle = 0.0f;
    float m_rotPrevAngle = 0.0f;
    float m_rotAccumRad = 0.0f;
};

} // namespace rs::editor
