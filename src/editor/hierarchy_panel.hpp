#pragma once

#include "core/ids.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <optional>

namespace rs::editor {

/// Left-docked Scene Hierarchy panel: collapsible model groups, multi-selection, objects, lights,
/// render camera, and quick add/import/duplicate/delete actions.
class HierarchyPanel {
public:
    /// Draws the Scene Hierarchy ImGui window.
    /// Sets `*outRequestImportModel = true` if the user clicks the Import Model button.
    /// Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              bool* outRequestImportModel = nullptr);

private:
    std::optional<core::ObjectId> m_lastClickedObjectId;
};

} // namespace rs::editor
