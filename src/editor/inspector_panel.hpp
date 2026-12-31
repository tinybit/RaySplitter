#pragma once

#include "core/ids.hpp"
#include "editor/file_dialogs.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <optional>
#include <string>

namespace rs::editor {

struct TextureBrowseRequest {
    core::MaterialId materialId{};
    FileDialogAction slotAction = FileDialogAction::OpenTextureAlbedo;
};

/// Right-docked context-sensitive Inspector panel for Objects, Materials, Lights, and Render
/// Camera, with drag-coalesced Undo/Redo support.
class InspectorPanel {
public:
    /// Draws the Inspector ImGui window.
    /// Populates `*outTextureBrowse` if the user clicks Browse on a material texture slot.
    /// Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              std::optional<TextureBrowseRequest>* outTextureBrowse = nullptr);

    /// Discards any in-progress widget edit snapshot (called on New, Open, Undo, Redo).
    void resetPendingEdit(bool clearLastEntity = false) noexcept;

private:
    [[nodiscard]] glm::vec3 resolveCameraFocusTarget(const scene::Scene& scene) const noexcept;
    void flushPendingEdit(const scene::Scene& currentScene, scene::UndoStack& undoStack);
    bool drawTransformEditor(core::Transform& transform, scene::Scene& scene,
                             scene::UndoStack& undoStack, const char* undoLabel);
    bool drawObjectInspector(scene::Scene& scene, scene::SceneObject& obj,
                             scene::UndoStack& undoStack,
                             std::optional<TextureBrowseRequest>* outTextureBrowse);
    bool drawLightInspector(scene::Scene& scene, scene::Light& light, scene::UndoStack& undoStack);
    bool drawCameraInspector(scene::Scene& scene, scene::UndoStack& undoStack);

    /// Lazy edit-gesture coalescing helper: captures a Scene snapshot ONLY when a widget is
    /// activated or edited (zero per-frame Scene copies while idle).
    template <typename T>
    void trackLazyFieldUndo(scene::Scene& scene, T& field, const T& prevValue, bool editedThisFrame,
                            scene::UndoStack& undoStack, const char* label);

    std::optional<scene::Scene> m_activeEditSnapshot;
    std::string m_activeEditLabel;
    scene::Selection m_lastDrawnSelection{};
    scene::Selection m_lastEntitySelection{};
};

} // namespace rs::editor
