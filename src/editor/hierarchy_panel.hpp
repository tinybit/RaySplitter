#pragma once

#include "core/ids.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace rs::editor {

/// Left-docked Scene Hierarchy panel: Photoshop/Blender-style eye visibility toggles, crisp vector
/// entity type icons, collapsible model groups, multi-selection, double-click inline renaming, and
/// quick add/import/duplicate/delete actions.
class HierarchyPanel {
public:
    /// Draws the Scene Hierarchy ImGui window.
    /// Sets `*outRequestImportModel = true` if the user clicks the Import Model button.
    /// Returns true if the scene was mutated.
    bool draw(scene::Scene& scene, scene::Selection& selection, scene::UndoStack& undoStack,
              bool* outRequestImportModel = nullptr);

private:
    enum class RenameTargetKind {
        None,
        Object,
        Light,
        RenderCamera,
        Group,
    };

    void beginRename(RenameTargetKind kind, uint64_t id, const std::string& currentName,
                     std::string groupKey = {});
    void cancelRename() noexcept;

    std::optional<core::ObjectId> m_lastClickedObjectId;

    // Inline double-click / F2 rename state
    RenameTargetKind m_renameKind = RenameTargetKind::None;
    uint64_t m_renameId = 0;
    std::string m_renameGroupKey;
    char m_renameBuf[128]{};
    bool m_renameFocusPending = false;
};

} // namespace rs::editor
