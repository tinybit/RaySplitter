#include "editor/hierarchy_panel.hpp"

#include "scene/light.hpp"
#include "scene/primitive.hpp"

#include <array>
#include <cstdio>
#include <imgui.h>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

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

} // namespace

bool HierarchyPanel::draw(scene::Scene& scene, scene::Selection& selection,
                          scene::UndoStack& undoStack) {
    if (!ImGui::Begin("Scene Hierarchy")) {
        ImGui::End();
        return false;
    }

    bool mutated = false;

    const bool canModifySelection = selection.kind == scene::SelectionKind::Object ||
                                    selection.kind == scene::SelectionKind::Light;

    // Top action bar: + Add, Duplicate, Delete
    if (ImGui::Button("+ Add")) {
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

    ImGui::SameLine();
    ImGui::BeginDisabled(!canModifySelection);
    if (ImGui::Button("Duplicate")) {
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

    ImGui::SameLine();
    if (ImGui::Button("Delete")) {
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
