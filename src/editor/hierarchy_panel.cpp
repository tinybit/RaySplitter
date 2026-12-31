#include "editor/hierarchy_panel.hpp"

#include "scene/light.hpp"
#include "scene/primitive.hpp"
#include "scene/triangle_mesh.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <imgui.h>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

void formatCompactCount(uint32_t count, char* buf, size_t bufSize) {
    if (count >= 1'000'000u) {
        std::snprintf(buf, bufSize, "%.1fM", static_cast<double>(count) / 1.0e6);
    } else if (count >= 1'000u) {
        std::snprintf(buf, bufSize, "%.1fk", static_cast<double>(count) / 1.0e3);
    } else {
        std::snprintf(buf, bufSize, "%u", static_cast<unsigned>(count));
    }
}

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

    bool mutated = false;

    const bool canModifySelection = selection.kind == scene::SelectionKind::Object ||
                                    selection.kind == scene::SelectionKind::Light;

    // Top icon action bar: Add, Import Model, Duplicate, Delete
    const bool mac = ImGui::GetIO().ConfigMacOSXBehaviors;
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
                selection = scene::Selection{scene::SelectionKind::Object, id.value};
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
            mutated = true;
        }
        if (ImGui::MenuItem("Directional Light")) {
            undoStack.pushUndoState(scene, "Add Directional Light");
            const core::LightId id =
                scene.addLight(scene::LightType::Directional, {},
                               defaultTransformForLight(scene::LightType::Directional));
            selection = scene::Selection{scene::SelectionKind::Light, id.value};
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
            scene::Scene before = scene;
            const core::ObjectId newId = scene.duplicateObject(core::ObjectId{selection.id});
            if (newId.valid()) {
                undoStack.pushUndoState(std::move(before), "Duplicate Object");
                selection = scene::Selection{scene::SelectionKind::Object, newId.value};
                mutated = true;
            }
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
            scene::Scene before = scene;
            if (scene.removeObject(core::ObjectId{selection.id})) {
                undoStack.pushUndoState(std::move(before), "Delete Object");
                selection = {};
                mutated = true;
            }
        } else if (selection.kind == scene::SelectionKind::Light) {
            scene::Scene before = scene;
            if (scene.removeLight(core::LightId{selection.id})) {
                undoStack.pushUndoState(std::move(before), "Delete Light");
                selection = {};
                mutated = true;
            }
        }
    }
    ImGui::EndDisabled();

    ImGui::Separator();

    // Defer structural mutations requested from row context menus until after iteration.
    std::optional<core::ObjectId> pendingDuplicateObj;
    std::optional<core::ObjectId> pendingDeleteObj;
    std::optional<core::LightId> pendingDuplicateLight;
    std::optional<core::LightId> pendingDeleteLight;

    if (ImGui::BeginChild("HierarchyScrollRegion", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None)) {
        // Render Camera section
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            const bool camSelected = (selection.kind == scene::SelectionKind::RenderCamera);
            if (ImGui::Selectable("Render Camera##RenderCamRow", camSelected)) {
                selection = scene::Selection{scene::SelectionKind::RenderCamera, 0};
            }
        }

        // Objects section
        char objHeader[64]{};
        std::snprintf(objHeader, sizeof(objHeader), "Objects (%zu)###ObjectsSection",
                      scene.objects().size());
        if (ImGui::CollapsingHeader(objHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            for (auto& obj : scene.objects()) {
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
                const bool isSelected = (selection.kind == scene::SelectionKind::Object &&
                                         selection.id == obj.id.value);

                char labelBuf[256]{};
                std::snprintf(labelBuf, sizeof(labelBuf), "%s  [%s]", obj.name.c_str(),
                              scene::primitiveTypeName(obj.primitive).data());

                if (!obj.visible) {
                    ImGui::PushStyleColor(ImGuiCol_Text,
                                          ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                }
                if (ImGui::Selectable(labelBuf, isSelected)) {
                    selection = scene::Selection{scene::SelectionKind::Object, obj.id.value};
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
                    selection = scene::Selection{scene::SelectionKind::Object, obj.id.value};
                    if (ImGui::MenuItem("Duplicate")) {
                        pendingDuplicateObj = obj.id;
                    }
                    if (ImGui::MenuItem("Delete")) {
                        pendingDeleteObj = obj.id;
                    }
                    ImGui::EndPopup();
                }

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
                }
                if (!light.enabled) {
                    ImGui::PopStyleColor();
                }

                if (ImGui::BeginPopupContextItem("LightCtx")) {
                    selection = scene::Selection{scene::SelectionKind::Light, light.id.value};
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
    if (pendingDuplicateObj.has_value()) {
        scene::Scene before = scene;
        const core::ObjectId newId = scene.duplicateObject(*pendingDuplicateObj);
        if (newId.valid()) {
            undoStack.pushUndoState(std::move(before), "Duplicate Object");
            selection = scene::Selection{scene::SelectionKind::Object, newId.value};
            mutated = true;
        }
    }
    if (pendingDeleteObj.has_value()) {
        scene::Scene before = scene;
        if (scene.removeObject(*pendingDeleteObj)) {
            undoStack.pushUndoState(std::move(before), "Delete Object");
            if (selection.kind == scene::SelectionKind::Object &&
                selection.id == pendingDeleteObj->value) {
                selection = {};
            }
            mutated = true;
        }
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
                selection = {};
            }
            mutated = true;
        }
    }

    ImGui::End();
    return mutated;
}

} // namespace rs::editor
