#pragma once

#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <optional>
#include <string>

namespace rs::editor {

/// Right-docked context-sensitive Inspector panel for Objects, Materials, Lights, Render Camera,
/// and Render Settings, with drag-coalesced Undo/Redo support.
class InspectorPanel {
public:
    /// Draws the Inspector ImGui window. Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack);

    /// Discards any in-progress widget edit snapshot (called on New, Open, Undo, Redo).
    void resetPendingEdit(bool clearLastEntity = false) noexcept;

private:
    [[nodiscard]] glm::vec3 resolveCameraFocusTarget(const scene::Scene& scene) const noexcept;
    bool drawTransformEditor(core::Transform& transform, const scene::Scene& scene,
                             scene::UndoStack& undoStack, const char* undoLabel);
    bool drawObjectInspector(scene::Scene& scene, scene::SceneObject& obj,
                             scene::UndoStack& undoStack);
    bool drawLightInspector(scene::Scene& scene, scene::Light& light, scene::UndoStack& undoStack);
    bool drawCameraInspector(scene::Scene& scene, scene::UndoStack& undoStack);
    bool drawRenderSettingsSection(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Helper for ImGui widget edit-gesture coalescing (captures snapshot on activation, commits on
    /// deactivation).
    void trackWidgetUndo(const scene::Scene& sceneBeforeWidget, bool editedThisFrame,
                         scene::UndoStack& undoStack, const char* label);

    std::optional<scene::Scene> m_activeEditSnapshot;
    std::string m_activeEditLabel;
    scene::Selection m_lastDrawnSelection{};
    scene::Selection m_lastEntitySelection{};
};

} // namespace rs::editor
