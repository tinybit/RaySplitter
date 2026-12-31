#include "editor/hierarchy_panel.hpp"

#include "scene/light.hpp"
#include "scene/primitive.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <imgui.h>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

void formatCompactCount(uint64_t count, char* buf, size_t bufSize) {
    if (count >= 1'000'000u) {
        std::snprintf(buf, bufSize, "%.1fM", static_cast<double>(count) / 1.0e6);
    } else if (count >= 1'000u) {
        std::snprintf(buf, bufSize, "%.1fk", static_cast<double>(count) / 1.0e3);
    } else {
        std::snprintf(buf, bufSize, "%llu", static_cast<unsigned long long>(count));
    }
}

[[nodiscard]] std::string makeUniqueGroupCopyName(const scene::Scene& scene,
                                                  const std::string& baseGroupName) {
    auto groupExists = [&](const std::string& candidate) {
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == candidate) {
                return true;
            }
        }
        return false;
    };

    std::string candidate = baseGroupName + " Copy";
    if (!groupExists(candidate)) {
        return candidate;
    }

    uint32_t suffix = 2u;
    while (groupExists(baseGroupName + " Copy " + std::to_string(suffix))) {
        ++suffix;
    }
    return baseGroupName + " Copy " + std::to_string(suffix);
}

bool duplicateObjectSet(scene::Scene& scene, const std::vector<core::ObjectId>& targetIds,
                        scene::Selection& selection, scene::UndoStack& undoStack,
                        std::optional<core::ObjectId>& lastClickedObjectId) {
    // Preserve scene order and deduplicate so duplicated assemblies keep exact part ordering.
    std::vector<core::ObjectId> orderedIds;
    orderedIds.reserve(targetIds.size());
    for (const auto& obj : scene.objects()) {
        if (std::find(targetIds.begin(), targetIds.end(), obj.id) != targetIds.end()) {
            orderedIds.push_back(obj.id);
        }
    }
    if (orderedIds.empty()) {
        return false;
    }

    // If duplicating every member of a single non-empty group, assign a new "<Group> Copy" group
    // name so the duplicate appears as its own collapsible group; otherwise preserve groupName.
    std::string copyGroupName;
    if (const scene::SceneObject* firstObj = scene.findObject(orderedIds.front());
        firstObj != nullptr && !firstObj->groupName.empty()) {
        const std::string& grp = firstObj->groupName;
        bool allSameGroup = true;
        for (const core::ObjectId oid : orderedIds) {
            const scene::SceneObject* o = scene.findObject(oid);
            if (o == nullptr || o->groupName != grp) {
                allSameGroup = false;
                break;
            }
        }
        if (allSameGroup) {
            size_t totalInGroup = 0;
            for (const auto& obj : scene.objects()) {
                if (obj.groupName == grp) {
                    ++totalInGroup;
                }
            }
            if (totalInGroup == orderedIds.size()) {
                copyGroupName = makeUniqueGroupCopyName(scene, grp);
            }
        }
    }

    scene::Scene before = scene;
    std::vector<core::ObjectId> newIds;
    newIds.reserve(orderedIds.size());
    for (const core::ObjectId oid : orderedIds) {
        const core::ObjectId newId = scene.duplicateObject(oid);
        if (newId.valid()) {
            if (!copyGroupName.empty()) {
                if (auto* dup = scene.findObject(newId)) {
                    dup->groupName = copyGroupName;
                }
            }
            newIds.push_back(newId);
        }
    }
    if (newIds.empty()) {
        return false;
    }

    const std::string undoLabel = (newIds.size() == 1u)
                                      ? "Duplicate Object"
                                      : ("Duplicate " + std::to_string(newIds.size()) + " Objects");
    undoStack.pushUndoState(std::move(before), undoLabel);
    selection.setObjects(newIds);
    lastClickedObjectId = newIds.back();
    return true;
}

bool deleteObjectSet(scene::Scene& scene, const std::vector<core::ObjectId>& targetIds,
                     scene::Selection& selection, scene::UndoStack& undoStack,
                     std::optional<core::ObjectId>& lastClickedObjectId) {
    if (targetIds.empty()) {
        return false;
    }

    scene::Scene before = scene;
    size_t removedCount = 0;
    for (const core::ObjectId oid : targetIds) {
        if (scene.removeObject(oid)) {
            ++removedCount;
        }
    }
    if (removedCount == 0u) {
        return false;
    }

    const std::string undoLabel = (removedCount == 1u)
                                      ? "Delete Object"
                                      : ("Delete " + std::to_string(removedCount) + " Objects");
    undoStack.pushUndoState(std::move(before), undoLabel);
    selection.pruneInvalid(scene);
    if (lastClickedObjectId.has_value() && scene.findObject(*lastClickedObjectId) == nullptr) {
        lastClickedObjectId.reset();
    }
    return true;
}

struct HierarchyEntry {
    bool isGroup = false;
    std::string groupName;
    std::vector<core::ObjectId> memberIds;
};

[[nodiscard]] core::Transform defaultTransformForPrimitive(scene::PrimitiveType type) noexcept {
    core::Transform t{};
    if (type == scene::PrimitiveType::Plane) {
        t.position = glm::vec3{0.0f, 0.0f, 0.0f};
        t.scale = glm::vec3{4.0f, 1.0f, 4.0f};
    } else {
        t.position = glm::vec3{0.0f, 0.5f, 0.0f};
        t.scale = glm::vec3{1.0f, 1.0f, 1.0f};
    }
    return t;
}

[[nodiscard]] core::Transform defaultTransformForLight(scene::LightType type) noexcept {
    core::Transform t{};
    if (type == scene::LightType::Directional) {
        t.position = glm::vec3{0.0f, 4.0f, 0.0f};
        t.rotationDeg = glm::vec3{-45.0f, 35.0f, 0.0f};
    } else {
        t.position = glm::vec3{0.0f, 3.0f, 0.0f};
    }
    return t;
}

enum class HierarchyIcon {
    Add,
    ImportModel,
    Duplicate,
    Delete,
};

bool drawHierarchyIconButton(const char* id, HierarchyIcon icon, const char* tooltip, bool enabled,
                             bool dangerHover = false) {
    constexpr ImVec2 kButtonSize(28.0f, 24.0f);
    if (dangerHover && enabled) {
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.68f, 0.18f, 0.20f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.56f, 0.14f, 0.16f, 1.0f));
    }

    const bool clicked = ImGui::Button(id, kButtonSize);
    const ImVec2 rMin = ImGui::GetItemRectMin();
    const ImVec2 rMax = ImGui::GetItemRectMax();
    const float cx = std::floor((rMin.x + rMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((rMin.y + rMax.y) * 0.5f) + 0.5f;

    ImVec4 colVec = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    if (!enabled) {
        colVec.w *= 0.42f;
    }
    const ImU32 col = ImGui::ColorConvertFloat4ToU32(colVec);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    switch (icon) {
    case HierarchyIcon::Add: {
        constexpr float kArm = 5.0f;
        dl->AddLine(ImVec2(cx - kArm, cy), ImVec2(cx + kArm, cy), col, 2.0f);
        dl->AddLine(ImVec2(cx, cy - kArm), ImVec2(cx, cy + kArm), col, 2.0f);
        break;
    }
    case HierarchyIcon::ImportModel: {
        // Crisp downward arrow into open tray
        dl->AddLine(ImVec2(cx, cy - 5.5f), ImVec2(cx, cy + 1.0f), col, 1.6f);
        dl->AddTriangleFilled(ImVec2(cx, cy + 2.5f), ImVec2(cx - 3.3f, cy - 1.2f),
                              ImVec2(cx + 3.3f, cy - 1.2f), col);
        const std::array<ImVec2, 4> tray = {{
            {cx - 5.5f, cy + 1.5f},
            {cx - 5.5f, cy + 5.2f},
            {cx + 5.5f, cy + 5.2f},
            {cx + 5.5f, cy + 1.5f},
        }};
        dl->AddPolyline(tray.data(), static_cast<int>(tray.size()), col, ImDrawFlags_None, 1.6f);
        break;
    }
    case HierarchyIcon::Duplicate: {
        // Back sheet (top-left L-shape) + front sheet (rounded rect)
        const ImVec2 bMin(cx - 5.5f, cy - 5.5f);
        const ImVec2 fMin(cx - 2.0f, cy - 2.0f);
        const ImVec2 fMax(cx + 5.5f, cy + 5.5f);
        dl->AddLine(ImVec2(bMin.x, bMin.y + 7.0f), bMin, col, 1.5f);
        dl->AddLine(bMin, ImVec2(bMin.x + 7.0f, bMin.y), col, 1.5f);
        dl->AddRect(fMin, fMax, col, 1.2f, 0, 1.5f);
        break;
    }
    case HierarchyIcon::Delete: {
        // Crisp minimal trash can: top handle + lid bar + bin body + 2 inner ribs
        dl->AddLine(ImVec2(cx - 2.0f, cy - 5.5f), ImVec2(cx + 2.0f, cy - 5.5f), col, 1.5f);
        dl->AddLine(ImVec2(cx - 5.0f, cy - 3.5f), ImVec2(cx + 5.0f, cy - 3.5f), col, 1.6f);
        dl->AddRect(ImVec2(cx - 3.8f, cy - 3.5f), ImVec2(cx + 3.8f, cy + 5.5f), col, 1.0f, 0, 1.4f);
        dl->AddLine(ImVec2(cx - 1.3f, cy - 1.2f), ImVec2(cx - 1.3f, cy + 3.4f), col, 1.2f);
        dl->AddLine(ImVec2(cx + 1.3f, cy - 1.2f), ImVec2(cx + 1.3f, cy + 3.4f), col, 1.2f);
        break;
    }
    }

    if (dangerHover && enabled) {
        ImGui::PopStyleColor(2);
    }

    if (tooltip != nullptr &&
        ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

} // namespace

bool HierarchyPanel::draw(scene::Scene& scene, scene::Selection& selection,
                          scene::UndoStack& undoStack, bool* outRequestImportModel) {
    if (outRequestImportModel != nullptr) {
        *outRequestImportModel = false;
    }

    // Display clean "Scene" tab label while preserving existing imgui.ini dock ID cleanly.
    if (!ImGui::Begin("Scene###Scene Hierarchy")) {
        ImGui::End();
        return false;
    }

    selection.pruneInvalid(scene);

    bool mutated = false;

    const ImGuiIO& io = ImGui::GetIO();
    const bool mac = io.ConfigMacOSXBehaviors;
    const bool primaryMod = mac ? io.KeySuper : io.KeyCtrl;

    const bool canModifySelection =
        (selection.kind == scene::SelectionKind::Object && selection.selectedObjectCount() > 0u) ||
        selection.kind == scene::SelectionKind::Light;

    // Top icon action bar: Add, Import Model, Duplicate, Delete
    if (drawHierarchyIconButton("##HierarchyAdd", HierarchyIcon::Add, "Add Primitive or Light",
                                true)) {
        ImGui::OpenPopup("HierarchyAddPopup");
    }

    if (ImGui::BeginPopup("HierarchyAddPopup")) {
        constexpr std::array<scene::PrimitiveType, 5> kPrimitives = {
            scene::PrimitiveType::Sphere,   scene::PrimitiveType::Box,
            scene::PrimitiveType::Cylinder, scene::PrimitiveType::Cone,
            scene::PrimitiveType::Plane,
        };

        ImGui::TextDisabled("Primitives");
        for (const auto prim : kPrimitives) {
            const std::string_view typeName = scene::primitiveTypeName(prim);
            if (ImGui::MenuItem(typeName.data())) {
                undoStack.pushUndoState(scene, "Add " + std::string(typeName));
                const core::ObjectId id =
                    scene.addObject(prim, {}, defaultTransformForPrimitive(prim));
                selection.setSingleObject(id);
                m_lastClickedObjectId = id;
                mutated = true;
            }
        }

        ImGui::Separator();
        ImGui::TextDisabled("Lights");
        if (ImGui::MenuItem("Point Light")) {
            undoStack.pushUndoState(scene, "Add Point Light");
            const core::LightId id = scene.addLight(
                scene::LightType::Point, {}, defaultTransformForLight(scene::LightType::Point));
            selection = scene::Selection{scene::SelectionKind::Light, id.value};
            m_lastClickedObjectId.reset();
            mutated = true;
        }
        if (ImGui::MenuItem("Directional Light")) {
            undoStack.pushUndoState(scene, "Add Directional Light");
            const core::LightId id =
                scene.addLight(scene::LightType::Directional, {},
                               defaultTransformForLight(scene::LightType::Directional));
            selection = scene::Selection{scene::SelectionKind::Light, id.value};
            m_lastClickedObjectId.reset();
            mutated = true;
        }

        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 5.0f);
    const bool canImport = (outRequestImportModel != nullptr);
    ImGui::BeginDisabled(!canImport);
    if (drawHierarchyIconButton("##HierarchyImportModel", HierarchyIcon::ImportModel,
                                mac ? "Import 3D Model (.obj, .gltf, .glb) [Cmd+I]"
                                    : "Import 3D Model (.obj, .gltf, .glb) [Ctrl+I]",
                                canImport)) {
        if (outRequestImportModel != nullptr) {
            *outRequestImportModel = true;
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 5.0f);
    ImGui::BeginDisabled(!canModifySelection);
    if (drawHierarchyIconButton("##HierarchyDuplicate", HierarchyIcon::Duplicate,
                                mac ? "Duplicate Selected (Cmd+D)" : "Duplicate Selected (Ctrl+D)",
                                canModifySelection)) {
        if (selection.kind == scene::SelectionKind::Object) {
            mutated |= duplicateObjectSet(scene, selection.selectedObjectIds(), selection,
                                          undoStack, m_lastClickedObjectId);
        } else if (selection.kind == scene::SelectionKind::Light) {
            scene::Scene before = scene;
            const core::LightId newId = scene.duplicateLight(core::LightId{selection.id});
            if (newId.valid()) {
                undoStack.pushUndoState(std::move(before), "Duplicate Light");
                selection = scene::Selection{scene::SelectionKind::Light, newId.value};
                mutated = true;
            }
        }
    }

    ImGui::SameLine(0.0f, 5.0f);
    if (drawHierarchyIconButton("##HierarchyDelete", HierarchyIcon::Delete,
                                "Delete Selected (Backspace / Del)", canModifySelection, true)) {
        if (selection.kind == scene::SelectionKind::Object) {
            mutated |= deleteObjectSet(scene, selection.selectedObjectIds(), selection, undoStack,
                                       m_lastClickedObjectId);
        } else if (selection.kind == scene::SelectionKind::Light) {
            scene::Scene before = scene;
            if (scene.removeLight(core::LightId{selection.id})) {
                undoStack.pushUndoState(std::move(before), "Delete Light");
                selection.clear();
                mutated = true;
            }
        }
    }
    ImGui::EndDisabled();

    ImGui::Separator();

    // Defer structural mutations requested from row/group context menus until after iteration.
    std::vector<core::ObjectId> pendingDuplicateObjs;
    std::vector<core::ObjectId> pendingDeleteObjs;
    std::optional<core::ObjectId> pendingRemoveFromGroupObj;
    std::optional<std::string> pendingUngroupName;
    std::optional<std::string> pendingDuplicateGroup;
    std::optional<std::string> pendingDeleteGroup;
    std::optional<core::LightId> pendingDuplicateLight;
    std::optional<core::LightId> pendingDeleteLight;

    if (ImGui::BeginChild("HierarchyScrollRegion", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None)) {
        // Render Camera section
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            const bool camSelected = (selection.kind == scene::SelectionKind::RenderCamera);
            if (ImGui::Selectable("Render Camera##RenderCamRow", camSelected)) {
                selection = scene::Selection{scene::SelectionKind::RenderCamera, 0};
                m_lastClickedObjectId.reset();
            }
        }

        // Objects section (with collapsible group folders preserving first-appearance scene order)
        char objHeader[64]{};
        std::snprintf(objHeader, sizeof(objHeader), "Objects (%zu)###ObjectsSection",
                      scene.objects().size());
        if (ImGui::CollapsingHeader(objHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            std::vector<HierarchyEntry> entries;
            entries.reserve(scene.objects().size());
            std::unordered_map<std::string, size_t> groupToEntryIdx;
            for (const auto& obj : scene.objects()) {
                if (obj.groupName.empty()) {
                    entries.push_back(HierarchyEntry{false, {}, {obj.id}});
                } else if (const auto it = groupToEntryIdx.find(obj.groupName);
                           it != groupToEntryIdx.end()) {
                    entries[it->second].memberIds.push_back(obj.id);
                } else {
                    groupToEntryIdx.emplace(obj.groupName, entries.size());
                    entries.push_back(HierarchyEntry{true, obj.groupName, {obj.id}});
                }
            }

            // Flattened visual order used for Shift+Click contiguous range selection.
            std::vector<core::ObjectId> visualObjectOrder;
            visualObjectOrder.reserve(scene.objects().size());
            for (const auto& entry : entries) {
                for (const core::ObjectId oid : entry.memberIds) {
                    visualObjectOrder.push_back(oid);
                }
            }

            auto drawObjectRow = [&](core::ObjectId oid) {
                scene::SceneObject* objPtr = scene.findObject(oid);
                if (objPtr == nullptr) {
                    return;
                }
                scene::SceneObject& obj = *objPtr;

                char rowIdBuf[64]{};
                std::snprintf(rowIdBuf, sizeof(rowIdBuf), "obj_%llu",
                              static_cast<unsigned long long>(obj.id.value));
                ImGui::PushID(rowIdBuf);

                bool visible = obj.visible;
                if (ImGui::Checkbox("##vis", &visible)) {
                    undoStack.pushUndoState(scene, visible ? "Show Object" : "Hide Object");
                    obj.visible = visible;
                    mutated = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Toggle Visibility");
                }

                ImGui::SameLine();
                const bool isSelected = selection.isObjectSelected(obj.id);

                char labelBuf[256]{};
                std::snprintf(labelBuf, sizeof(labelBuf), "%s  [%s]##obj_sel", obj.name.c_str(),
                              scene::primitiveTypeName(obj.primitive).data());

                if (!obj.visible) {
                    ImGui::PushStyleColor(ImGuiCol_Text,
                                          ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                }
                if (ImGui::Selectable(labelBuf, isSelected)) {
                    if (primaryMod) {
                        selection.toggleObject(obj.id);
                    } else if (io.KeyShift) {
                        std::optional<core::ObjectId> anchorId;
                        if (m_lastClickedObjectId.has_value() &&
                            scene.findObject(*m_lastClickedObjectId) != nullptr) {
                            anchorId = m_lastClickedObjectId;
                        } else if (selection.kind == scene::SelectionKind::Object &&
                                   scene.findObject(core::ObjectId{selection.id}) != nullptr) {
                            anchorId = core::ObjectId{selection.id};
                        }

                        if (anchorId.has_value()) {
                            const auto anchorIt = std::find(visualObjectOrder.begin(),
                                                            visualObjectOrder.end(), *anchorId);
                            const auto clickedIt = std::find(visualObjectOrder.begin(),
                                                             visualObjectOrder.end(), obj.id);
                            if (anchorIt != visualObjectOrder.end() &&
                                clickedIt != visualObjectOrder.end()) {
                                const size_t idxA = static_cast<size_t>(
                                    std::distance(visualObjectOrder.begin(), anchorIt));
                                const size_t idxB = static_cast<size_t>(
                                    std::distance(visualObjectOrder.begin(), clickedIt));
                                const size_t lo = std::min(idxA, idxB);
                                const size_t hi = std::max(idxA, idxB);
                                std::vector<core::ObjectId> rangeIds;
                                rangeIds.reserve(hi - lo + 1u);
                                for (size_t i = lo; i <= hi; ++i) {
                                    rangeIds.push_back(visualObjectOrder[i]);
                                }
                                selection.setObjects(rangeIds);
                            } else {
                                selection.setSingleObject(obj.id);
                            }
                        } else {
                            selection.setSingleObject(obj.id);
                        }
                    } else {
                        selection.setSingleObject(obj.id);
                    }
                    m_lastClickedObjectId = obj.id;
                }
                if (!obj.visible) {
                    ImGui::PopStyleColor();
                }

                if (obj.primitive == scene::PrimitiveType::Mesh &&
                    ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    if (const auto mesh = scene.findMesh(obj.meshId)) {
                        char triBuf[32]{};
                        char vertBuf[32]{};
                        formatCompactCount(mesh->triangleCount(), triBuf, sizeof(triBuf));
                        formatCompactCount(mesh->vertexCount(), vertBuf, sizeof(vertBuf));
                        ImGui::SetTooltip("Mesh: %s  (%s tris, %s verts)", mesh->name.c_str(),
                                          triBuf, vertBuf);
                    } else {
                        ImGui::SetTooltip("Mesh (missing geometry asset)");
                    }
                }

                if (ImGui::BeginPopupContextItem("ObjCtx")) {
                    if (!selection.isObjectSelected(obj.id)) {
                        selection.setSingleObject(obj.id);
                        m_lastClickedObjectId = obj.id;
                    }
                    if (selection.isMultiObject()) {
                        char dupLabel[64]{};
                        std::snprintf(dupLabel, sizeof(dupLabel), "Duplicate (%zu)",
                                      selection.selectedObjectCount());
                        if (ImGui::MenuItem(dupLabel)) {
                            pendingDuplicateObjs = selection.selectedObjectIds();
                        }
                        char delLabel[64]{};
                        std::snprintf(delLabel, sizeof(delLabel), "Delete (%zu)",
                                      selection.selectedObjectCount());
                        if (ImGui::MenuItem(delLabel)) {
                            pendingDeleteObjs = selection.selectedObjectIds();
                        }
                    } else {
                        if (ImGui::MenuItem("Duplicate")) {
                            pendingDuplicateObjs = {obj.id};
                        }
                        if (!obj.groupName.empty() && ImGui::MenuItem("Remove from Group")) {
                            pendingRemoveFromGroupObj = obj.id;
                        }
                        if (ImGui::MenuItem("Delete")) {
                            pendingDeleteObjs = {obj.id};
                        }
                    }
                    ImGui::EndPopup();
                }

                ImGui::PopID();
            };

            for (const auto& entry : entries) {
                if (!entry.isGroup) {
                    drawObjectRow(entry.memberIds.front());
                    continue;
                }

                bool groupVisible = false;
                bool allMembersSelected = !entry.memberIds.empty();
                uint64_t groupTris = 0;
                size_t groupMeshCount = 0;
                for (const core::ObjectId memberId : entry.memberIds) {
                    if (const auto* member = scene.findObject(memberId)) {
                        if (member->visible) {
                            groupVisible = true;
                        }
                        if (member->primitive == scene::PrimitiveType::Mesh) {
                            ++groupMeshCount;
                            if (const auto mesh = scene.findMesh(member->meshId)) {
                                groupTris += mesh->triangleCount();
                            }
                        }
                    }
                    if (!selection.isObjectSelected(memberId)) {
                        allMembersSelected = false;
                    }
                }

                ImGui::PushID("grp");
                ImGui::PushID(entry.groupName.c_str());

                bool vis = groupVisible;
                if (ImGui::Checkbox("##grp_vis", &vis)) {
                    undoStack.pushUndoState(scene, vis ? "Show Group" : "Hide Group");
                    for (const core::ObjectId memberId : entry.memberIds) {
                        if (auto* member = scene.findObject(memberId)) {
                            member->visible = vis;
                        }
                    }
                    mutated = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Toggle Group Visibility");
                }

                ImGui::SameLine();
                const ImGuiTreeNodeFlags treeFlags =
                    ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                    (allMembersSelected ? ImGuiTreeNodeFlags_Selected : 0);

                if (!groupVisible) {
                    ImGui::PushStyleColor(ImGuiCol_Text,
                                          ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                }
                const bool groupOpen =
                    ImGui::TreeNodeEx("##grp_node", treeFlags, "%s  (%zu)", entry.groupName.c_str(),
                                      entry.memberIds.size());
                if (!groupVisible) {
                    ImGui::PopStyleColor();
                }

                if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen()) {
                    if (primaryMod) {
                        if (allMembersSelected) {
                            for (const core::ObjectId memberId : entry.memberIds) {
                                selection.removeObject(memberId);
                            }
                        } else {
                            for (const core::ObjectId memberId : entry.memberIds) {
                                selection.addObject(memberId);
                            }
                        }
                    } else if (io.KeyShift) {
                        for (const core::ObjectId memberId : entry.memberIds) {
                            selection.addObject(memberId);
                        }
                    } else {
                        selection.setObjects(entry.memberIds);
                    }
                    if (!entry.memberIds.empty()) {
                        m_lastClickedObjectId = entry.memberIds.back();
                    }
                }

                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    if (groupMeshCount > 0u) {
                        char triBuf[32]{};
                        formatCompactCount(groupTris, triBuf, sizeof(triBuf));
                        ImGui::SetTooltip("Group: %s  (%zu %s, %s tris)\n"
                                          "Click row to select all, arrow to expand",
                                          entry.groupName.c_str(), entry.memberIds.size(),
                                          (entry.memberIds.size() == 1u) ? "object" : "objects",
                                          triBuf);
                    } else {
                        ImGui::SetTooltip("Group: %s  (%zu %s)\n"
                                          "Click row to select all, arrow to expand",
                                          entry.groupName.c_str(), entry.memberIds.size(),
                                          (entry.memberIds.size() == 1u) ? "object" : "objects");
                    }
                }

                if (ImGui::BeginPopupContextItem("GrpCtx")) {
                    if (ImGui::MenuItem("Select All in Group")) {
                        selection.setObjects(entry.memberIds);
                        if (!entry.memberIds.empty()) {
                            m_lastClickedObjectId = entry.memberIds.back();
                        }
                    }
                    if (ImGui::MenuItem("Ungroup")) {
                        pendingUngroupName = entry.groupName;
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Duplicate Group")) {
                        pendingDuplicateGroup = entry.groupName;
                    }
                    if (ImGui::MenuItem("Delete Group")) {
                        pendingDeleteGroup = entry.groupName;
                    }
                    ImGui::EndPopup();
                }

                if (groupOpen) {
                    for (const core::ObjectId memberId : entry.memberIds) {
                        drawObjectRow(memberId);
                    }
                    ImGui::TreePop();
                }

                ImGui::PopID();
                ImGui::PopID();
            }
        }

        // Lights section
        char lightHeader[64]{};
        std::snprintf(lightHeader, sizeof(lightHeader), "Lights (%zu)###LightsSection",
                      scene.lights().size());
        if (ImGui::CollapsingHeader(lightHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            for (auto& light : scene.lights()) {
                char rowIdBuf[64]{};
                std::snprintf(rowIdBuf, sizeof(rowIdBuf), "light_%llu",
                              static_cast<unsigned long long>(light.id.value));
                ImGui::PushID(rowIdBuf);

                bool enabled = light.enabled;
                if (ImGui::Checkbox("##enabled", &enabled)) {
                    undoStack.pushUndoState(scene, enabled ? "Enable Light" : "Disable Light");
                    light.enabled = enabled;
                    mutated = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Toggle Light Enabled");
                }

                ImGui::SameLine();
                const bool isSelected = (selection.kind == scene::SelectionKind::Light &&
                                         selection.id == light.id.value);

                char labelBuf[256]{};
                std::snprintf(labelBuf, sizeof(labelBuf), "%s  [%s]", light.name.c_str(),
                              scene::lightTypeName(light.type).data());

                if (!light.enabled) {
                    ImGui::PushStyleColor(ImGuiCol_Text,
                                          ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                }
                if (ImGui::Selectable(labelBuf, isSelected)) {
                    selection = scene::Selection{scene::SelectionKind::Light, light.id.value};
                    m_lastClickedObjectId.reset();
                }
                if (!light.enabled) {
                    ImGui::PopStyleColor();
                }

                if (ImGui::BeginPopupContextItem("LightCtx")) {
                    selection = scene::Selection{scene::SelectionKind::Light, light.id.value};
                    m_lastClickedObjectId.reset();
                    if (ImGui::MenuItem("Duplicate")) {
                        pendingDuplicateLight = light.id;
                    }
                    if (ImGui::MenuItem("Delete")) {
                        pendingDeleteLight = light.id;
                    }
                    ImGui::EndPopup();
                }

                ImGui::PopID();
            }
        }
    }
    ImGui::EndChild();

    // Apply deferred context-menu mutations safely outside vector iteration.
    if (!pendingDuplicateObjs.empty()) {
        mutated |= duplicateObjectSet(scene, pendingDuplicateObjs, selection, undoStack,
                                      m_lastClickedObjectId);
    }
    if (!pendingDeleteObjs.empty()) {
        mutated |=
            deleteObjectSet(scene, pendingDeleteObjs, selection, undoStack, m_lastClickedObjectId);
    }
    if (pendingRemoveFromGroupObj.has_value()) {
        if (auto* obj = scene.findObject(*pendingRemoveFromGroupObj);
            obj != nullptr && !obj->groupName.empty()) {
            undoStack.pushUndoState(scene, "Remove Object from Group");
            obj->groupName.clear();
            mutated = true;
        }
    }
    if (pendingUngroupName.has_value()) {
        bool anyInGroup = false;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == *pendingUngroupName) {
                anyInGroup = true;
                break;
            }
        }
        if (anyInGroup) {
            undoStack.pushUndoState(scene, "Ungroup " + *pendingUngroupName);
            for (auto& obj : scene.objects()) {
                if (obj.groupName == *pendingUngroupName) {
                    obj.groupName.clear();
                }
            }
            mutated = true;
        }
    }
    if (pendingDuplicateGroup.has_value()) {
        std::vector<core::ObjectId> groupIds;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == *pendingDuplicateGroup) {
                groupIds.push_back(obj.id);
            }
        }
        mutated |= duplicateObjectSet(scene, groupIds, selection, undoStack, m_lastClickedObjectId);
    }
    if (pendingDeleteGroup.has_value()) {
        std::vector<core::ObjectId> groupIds;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == *pendingDeleteGroup) {
                groupIds.push_back(obj.id);
            }
        }
        mutated |= deleteObjectSet(scene, groupIds, selection, undoStack, m_lastClickedObjectId);
    }
    if (pendingDuplicateLight.has_value()) {
        scene::Scene before = scene;
        const core::LightId newId = scene.duplicateLight(*pendingDuplicateLight);
        if (newId.valid()) {
            undoStack.pushUndoState(std::move(before), "Duplicate Light");
            selection = scene::Selection{scene::SelectionKind::Light, newId.value};
            mutated = true;
        }
    }
    if (pendingDeleteLight.has_value()) {
        scene::Scene before = scene;
        if (scene.removeLight(*pendingDeleteLight)) {
            undoStack.pushUndoState(std::move(before), "Delete Light");
            if (selection.kind == scene::SelectionKind::Light &&
                selection.id == pendingDeleteLight->value) {
                selection.clear();
            }
            mutated = true;
        }
    }

    ImGui::End();
    return mutated;
}

} // namespace rs::editor
