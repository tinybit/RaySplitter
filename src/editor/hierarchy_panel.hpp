#pragma once

#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

namespace rs::editor {

/// Left-docked Scene Hierarchy panel: objects, lights, render camera, quick add/duplicate/delete.
class HierarchyPanel {
public:
    /// Draws the Scene Hierarchy ImGui window. Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack);
};

} // namespace rs::editor
