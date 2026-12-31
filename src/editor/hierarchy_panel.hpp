#pragma once

#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

namespace rs::editor {

/// Left-docked Scene Hierarchy panel: objects, lights, render camera, quick add/duplicate/delete.
class HierarchyPanel {
public:
    /// Draws the Scene Hierarchy ImGui window.
    /// Sets `*outRequestImportModel = true` if the user clicks the Import Model button.
    /// Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              bool* outRequestImportModel = nullptr);
};

} // namespace rs::editor
