#include "editor/inspector_panel.hpp"

#include "core/math.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

struct MultiScaleSession {
    bool active = false;
    float factor = 1.0f;
    glm::vec3 pivot{0.0f};
};

MultiScaleSession g_multiScaleSession{};

[[nodiscard]] std::string utf8FilenameFromPath(std::string_view utf8Path) {
    if (utf8Path.empty()) {
        return {};
    }
    const std::filesystem::path p(
        std::u8string_view(reinterpret_cast<const char8_t*>(utf8Path.data()), utf8Path.size()));
    const std::u8string u8 = p.filename().u8string();
    if (u8.empty()) {
        return std::string(utf8Path);
    }
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] std::string formatUnsignedWithCommas(uint64_t value) {
    const std::string digits = std::to_string(value);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3u);
    const size_t len = digits.size();
    for (size_t i = 0; i < len; ++i) {
        if (i > 0 && ((len - i) % 3u) == 0u) {
            out.push_back(',');
        }
        out.push_back(digits[i]);
    }
    return out;
}

[[nodiscard]] std::string generateNextGroupName(const scene::Scene& scene) {
    auto groupExists = [&](const std::string& candidate) {
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == candidate) {
                return true;
            }
        }
        return false;
    };

    uint32_t idx = 1u;
    while (groupExists("Group " + std::to_string(idx))) {
        ++idx;
    }
    return "Group " + std::to_string(idx);
}

[[nodiscard]] const char* textureColorSpaceName(scene::TextureColorSpace colorSpace) noexcept {
    switch (colorSpace) {
    case scene::TextureColorSpace::Srgb:
        return "sRGB (8-bit)";
    case scene::TextureColorSpace::Linear:
        return "Linear (8-bit)";
    case scene::TextureColorSpace::HdrFloat:
        return "HDR Float32";
    }
    return "sRGB (8-bit)";
}

[[nodiscard]] std::string textureDisplayName(const scene::Texture& tex) {
    if (!tex.sourcePath.empty()) {
        return utf8FilenameFromPath(tex.sourcePath);
    }
    if (!tex.name.empty()) {
        return tex.name;
    }
    return "Texture #" + std::to_string(tex.id.value);
}

template <typename FlushFn>
bool drawMultiObjectInspector(scene::Scene& scene, const scene::Selection& selection,
                              scene::UndoStack& undoStack,
                              std::optional<scene::Scene>& activeEditSnapshot,
                              std::string& activeEditLabel, FlushFn&& flushPendingEdit) {
    bool mutated = false;

    if (g_multiScaleSession.active && !activeEditSnapshot.has_value()) {
        g_multiScaleSession = {};
    }

    const std::vector<core::ObjectId> selectedIds = selection.selectedObjectIds();
    std::vector<scene::SceneObject*> selectedObjs;
    selectedObjs.reserve(selectedIds.size());

    core::Aabb combinedBounds{};
    uint64_t totalTriangles = 0;
    size_t meshObjectCount = 0;
    size_t visibleCount = 0;
    size_t groupedCount = 0;

    for (const core::ObjectId oid : selectedIds) {
        if (auto* obj = scene.findObject(oid)) {
            selectedObjs.push_back(obj);
            const core::Aabb wb = scene::computeObjectWorldBounds(scene, *obj);
            if (wb.valid()) {
                combinedBounds.expand(wb);
            }
            if (obj->visible) {
                ++visibleCount;
            }
            if (!obj->groupName.empty()) {
                ++groupedCount;
            }
            if (obj->primitive == scene::PrimitiveType::Mesh) {
                ++meshObjectCount;
                if (const auto mesh = scene.findMesh(obj->meshId)) {
                    totalTriangles += mesh->triangleCount();
                }
            }
        }
    }

    if (selectedObjs.empty()) {
        return false;
    }

    const std::string countSuffix = std::to_string(selectedObjs.size()) + " Objects";

    // Header: selection count, combined world dimensions, and total mesh triangles.
    ImGui::Text("%zu Objects Selected", selectedObjs.size());
    if (combinedBounds.valid()) {
        const glm::vec3 ext = combinedBounds.extents();
        ImGui::TextDisabled("Bounds: %.2f x %.2f x %.2f m", ext.x, ext.y, ext.z);
    }
    if (meshObjectCount > 0u) {
        const std::string trisStr = formatUnsignedWithCommas(totalTriangles);
        ImGui::TextDisabled("Triangles: %s  (%zu %s)", trisStr.c_str(), meshObjectCount,
                            (meshObjectCount == 1u) ? "mesh" : "meshes");
    }
    ImGui::Separator();

    // Group Transform section
    if (ImGui::CollapsingHeader("Group Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Rigid Center Position translation
        {
            glm::vec3 center = combinedBounds.valid() ? combinedBounds.center() : glm::vec3{0.0f};
            const glm::vec3 prevCenter = center;
            const bool edited = ImGui::DragFloat3("Center Position", glm::value_ptr(center), 0.05f,
                                                  0.0f, 0.0f, "%.3f");
            const bool activated = ImGui::IsItemActivated();
            const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
            const bool deactivated = ImGui::IsItemDeactivated();

            const std::string moveLabel = "Move " + countSuffix;
            if (activated) {
                flushPendingEdit();
                activeEditSnapshot = scene;
                activeEditLabel = moveLabel;
            } else if (edited && !activeEditSnapshot.has_value()) {
                activeEditSnapshot = scene;
                activeEditLabel = moveLabel;
            }

            if (edited) {
                const glm::vec3 delta = center - prevCenter;
                if (glm::dot(delta, delta) > 0.0f) {
                    for (scene::SceneObject* obj : selectedObjs) {
                        obj->transform.position += delta;
                    }
                    if (combinedBounds.valid()) {
                        combinedBounds.min += delta;
                        combinedBounds.max += delta;
                    }
                    mutated = true;
                }
            }

            if (deactivatedAfterEdit) {
                if (activeEditSnapshot.has_value()) {
                    if (*activeEditSnapshot != scene) {
                        undoStack.pushUndoState(std::move(*activeEditSnapshot), activeEditLabel);
                    }
                    activeEditSnapshot.reset();
                    activeEditLabel.clear();
                }
            } else if (deactivated) {
                activeEditSnapshot.reset();
                activeEditLabel.clear();
            }
        }

        // Rigid Uniform Scale around combined world AABB center (live drag + quick multipliers)
        {
            const glm::vec3 currentPivot =
                combinedBounds.valid() ? combinedBounds.center() : glm::vec3{0.0f};
            float scaleFactor = g_multiScaleSession.active ? g_multiScaleSession.factor : 1.0f;

            const bool edited =
                ImGui::DragFloat("Scale Selected", &scaleFactor, 0.01f, 0.05f, 20.0f, "%.2fx");
            const bool activated = ImGui::IsItemActivated();
            const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
            const bool deactivated = ImGui::IsItemDeactivated();

            const std::string scaleLabel = "Scale " + countSuffix;
            if (activated) {
                flushPendingEdit();
                activeEditSnapshot = scene;
                activeEditLabel = scaleLabel;
                g_multiScaleSession.active = true;
                g_multiScaleSession.factor = 1.0f;
                g_multiScaleSession.pivot = currentPivot;
            } else if (edited && !activeEditSnapshot.has_value()) {
                activeEditSnapshot = scene;
                activeEditLabel = scaleLabel;
                g_multiScaleSession.active = true;
                g_multiScaleSession.factor = 1.0f;
                g_multiScaleSession.pivot = currentPivot;
            }

            if (edited && activeEditSnapshot.has_value()) {
                const float clampedFactor = std::clamp(scaleFactor, 0.05f, 20.0f);
                g_multiScaleSession.factor = clampedFactor;
                for (const core::ObjectId oid : selectedIds) {
                    const scene::SceneObject* origObj = activeEditSnapshot->findObject(oid);
                    scene::SceneObject* dstObj = scene.findObject(oid);
                    if (origObj == nullptr || dstObj == nullptr) {
                        continue;
                    }
                    dstObj->transform.position =
                        g_multiScaleSession.pivot +
                        (origObj->transform.position - g_multiScaleSession.pivot) * clampedFactor;
                    dstObj->transform.scale = origObj->transform.scale * clampedFactor;
                    dstObj->transform.scale = dstObj->transform.safeScale();
                }
                mutated = true;
            }

            if (deactivatedAfterEdit) {
                if (activeEditSnapshot.has_value()) {
                    if (*activeEditSnapshot != scene) {
                        undoStack.pushUndoState(std::move(*activeEditSnapshot), activeEditLabel);
                    }
                    activeEditSnapshot.reset();
                    activeEditLabel.clear();
                }
                g_multiScaleSession = {};
            } else if (deactivated) {
                if (g_multiScaleSession.active && activeEditSnapshot.has_value() &&
                    *activeEditSnapshot != scene) {
                    for (const core::ObjectId oid : selectedIds) {
                        const scene::SceneObject* origObj = activeEditSnapshot->findObject(oid);
                        scene::SceneObject* dstObj = scene.findObject(oid);
                        if (origObj != nullptr && dstObj != nullptr) {
                            dstObj->transform = origObj->transform;
                        }
                    }
                    mutated = true;
                }
                activeEditSnapshot.reset();
                activeEditLabel.clear();
                g_multiScaleSession = {};
            }

            // Quick uniform scale buttons
            auto applyQuickScale = [&](float mult) {
                flushPendingEdit();
                undoStack.pushUndoState(scene, "Scale " + countSuffix);
                const glm::vec3 pivot =
                    combinedBounds.valid() ? combinedBounds.center() : glm::vec3{0.0f};
                for (scene::SceneObject* obj : selectedObjs) {
                    obj->transform.position = pivot + (obj->transform.position - pivot) * mult;
                    obj->transform.scale = obj->transform.scale * mult;
                    obj->transform.scale = obj->transform.safeScale();
                }
                mutated = true;
            };

            if (ImGui::SmallButton("0.5x")) {
                applyQuickScale(0.5f);
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("2x")) {
                applyQuickScale(2.0f);
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("5x")) {
                applyQuickScale(5.0f);
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("10x")) {
                applyQuickScale(10.0f);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("Uniformly scale all selected objects around their center");
            }
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Visibility", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextDisabled("%zu of %zu visible", visibleCount, selectedObjs.size());
        const bool allVisible = (visibleCount == selectedObjs.size());
        const bool noneVisible = (visibleCount == 0u);

        ImGui::BeginDisabled(allVisible);
        if (ImGui::Button("Show All")) {
            flushPendingEdit();
            undoStack.pushUndoState(scene, "Show " + countSuffix);
            for (scene::SceneObject* obj : selectedObjs) {
                obj->visible = true;
            }
            mutated = true;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(noneVisible);
        if (ImGui::Button("Hide All")) {
            flushPendingEdit();
            undoStack.pushUndoState(scene, "Hide " + countSuffix);
            for (scene::SceneObject* obj : selectedObjs) {
                obj->visible = false;
            }
            mutated = true;
        }
        ImGui::EndDisabled();
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Grouping", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool allSameGroup = !selectedObjs.front()->groupName.empty();
        const std::string& firstGroup = selectedObjs.front()->groupName;
        for (const scene::SceneObject* obj : selectedObjs) {
            if (obj->groupName != firstGroup) {
                allSameGroup = false;
                break;
            }
        }

        if (allSameGroup) {
            ImGui::TextDisabled("Group: %s", firstGroup.c_str());
        } else if (groupedCount > 0u) {
            ImGui::TextDisabled("Group: <Mixed>");
        } else {
            ImGui::TextDisabled("Group: Ungrouped");
        }

        if (ImGui::Button("Group Selected")) {
            flushPendingEdit();
            const std::string newGroupName = generateNextGroupName(scene);
            undoStack.pushUndoState(scene, "Group " + countSuffix);
            for (scene::SceneObject* obj : selectedObjs) {
                obj->groupName = newGroupName;
            }
            mutated = true;
        }

        ImGui::SameLine();
        ImGui::BeginDisabled(groupedCount == 0u);
        if (ImGui::Button("Ungroup")) {
            flushPendingEdit();
            undoStack.pushUndoState(scene, "Ungroup " + countSuffix);
            for (scene::SceneObject* obj : selectedObjs) {
                obj->groupName.clear();
            }
            mutated = true;
        }
        ImGui::EndDisabled();
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool allSameMat = true;
        const core::MaterialId sharedMatId = selectedObjs.front()->materialId;
        for (const scene::SceneObject* obj : selectedObjs) {
            if (obj->materialId != sharedMatId) {
                allSameMat = false;
                break;
            }
        }

        const scene::Material* sharedMat = allSameMat ? scene.findMaterial(sharedMatId) : nullptr;
        const char* previewName =
            !allSameMat ? "<Mixed Materials>"
                        : (sharedMat != nullptr ? sharedMat->name.c_str() : "<Default Material>");

        if (ImGui::BeginCombo("Shared Material", previewName)) {
            for (const auto& mat : scene.materials()) {
                const bool isSelected = allSameMat && (mat.id == sharedMatId);
                char itemLabel[192]{};
                std::snprintf(itemLabel, sizeof(itemLabel), "%s##multi_mat_%llu", mat.name.c_str(),
                              static_cast<unsigned long long>(mat.id.value));
                if (ImGui::Selectable(itemLabel, isSelected)) {
                    bool anyDiff = false;
                    for (const scene::SceneObject* obj : selectedObjs) {
                        if (obj->materialId != mat.id) {
                            anyDiff = true;
                            break;
                        }
                    }
                    if (anyDiff) {
                        flushPendingEdit();
                        undoStack.pushUndoState(scene, "Assign Material to " + countSuffix);
                        for (scene::SceneObject* obj : selectedObjs) {
                            obj->materialId = mat.id;
                        }
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    return mutated;
}

} // namespace

void InspectorPanel::resetPendingEdit(bool clearLastEntity) noexcept {
    m_activeEditSnapshot.reset();
    m_activeEditLabel.clear();
    g_multiScaleSession = {};
    m_lastDrawnSelection = {};
    if (clearLastEntity) {
        m_lastEntitySelection = {};
    }
}

void InspectorPanel::flushPendingEdit(const scene::Scene& currentScene,
                                      scene::UndoStack& undoStack) {
    if (m_activeEditSnapshot.has_value()) {
        if (*m_activeEditSnapshot != currentScene) {
            undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
        }
        m_activeEditSnapshot.reset();
        m_activeEditLabel.clear();
    }
    g_multiScaleSession = {};
}

glm::vec3 InspectorPanel::resolveCameraFocusTarget(const scene::Scene& scene) const noexcept {
    if (m_lastEntitySelection.kind == scene::SelectionKind::Object) {
        if (m_lastEntitySelection.isMultiObject()) {
            core::Aabb bounds{};
            auto expandById = [&](uint64_t rawId) noexcept {
                if (const auto* obj = scene.findObject(core::ObjectId{rawId})) {
                    const core::Aabb wb = scene::computeObjectWorldBounds(scene, *obj);
                    if (wb.valid()) {
                        bounds.expand(wb);
                    }
                }
            };
            expandById(m_lastEntitySelection.id);
            for (const uint64_t extra : m_lastEntitySelection.extraObjectIds) {
                expandById(extra);
            }
            if (bounds.valid()) {
                return bounds.center();
            }
        }
        if (const auto* obj = scene.findObject(core::ObjectId{m_lastEntitySelection.id})) {
            return obj->transform.position;
        }
    } else if (m_lastEntitySelection.kind == scene::SelectionKind::Light) {
        if (const auto* light = scene.findLight(core::LightId{m_lastEntitySelection.id})) {
            return light->transform.position;
        }
    }

    // Fallback to centroid of visible scene objects, or world origin if empty.
    glm::vec3 sum{0.0f};
    size_t visibleCount = 0;
    for (const auto& obj : scene.objects()) {
        if (obj.visible) {
            sum += obj.transform.position;
            ++visibleCount;
        }
    }
    if (visibleCount > 0) {
        return sum / static_cast<float>(visibleCount);
    }
    return glm::vec3{0.0f};
}

bool InspectorPanel::draw(scene::Scene& scene, scene::Selection& selection,
                          scene::UndoStack& undoStack,
                          std::optional<TextureBrowseRequest>* outTextureBrowse) {
    if (outTextureBrowse != nullptr) {
        outTextureBrowse->reset();
    }

    if (!ImGui::Begin("Inspector")) {
        ImGui::End();
        return false;
    }

    bool mutated = false;

    // Validate selection against current scene state (e.g., after Undo/Redo or external delete).
    selection.pruneInvalid(scene);

    // If selection switched while a widget had a pending snapshot, flush it before switching UI.
    if (selection != m_lastDrawnSelection) {
        flushPendingEdit(scene, undoStack);
        m_lastDrawnSelection = selection;
    }

    if (selection.kind == scene::SelectionKind::Object ||
        selection.kind == scene::SelectionKind::Light) {
        m_lastEntitySelection = selection;
    }

    switch (selection.kind) {
    case scene::SelectionKind::Object:
        if (selection.isMultiObject()) {
            mutated |= drawMultiObjectInspector(
                scene, selection, undoStack, m_activeEditSnapshot, m_activeEditLabel,
                [this, &scene, &undoStack]() { flushPendingEdit(scene, undoStack); });
        } else if (auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            mutated |= drawObjectInspector(scene, *obj, undoStack, outTextureBrowse);
        }
        break;
    case scene::SelectionKind::Light:
        if (auto* light = scene.findLight(core::LightId{selection.id})) {
            mutated |= drawLightInspector(scene, *light, undoStack);
        }
        break;
    case scene::SelectionKind::RenderCamera:
        mutated |= drawCameraInspector(scene, undoStack);
        break;
    case scene::SelectionKind::None:
        ImGui::TextDisabled("Nothing selected");
        ImGui::Spacing();
        ImGui::TextWrapped(
            "Select an object, light, or Render Camera in any viewport or the Scene panel "
            "to inspect and edit its properties.");
        break;
    }

    ImGui::End();
    return mutated;
}

bool InspectorPanel::drawTransformEditor(core::Transform& transform, scene::Scene& scene,
                                         scene::UndoStack& undoStack, const char* undoLabel) {
    bool mutated = false;

    {
        const glm::vec3 prev = transform.position;
        const bool edited = ImGui::DragFloat3("Position", glm::value_ptr(transform.position), 0.05f,
                                              0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackLazyFieldUndo(scene, transform.position, prev, edited, undoStack, undoLabel);
    }

    {
        const glm::vec3 prev = transform.rotationDeg;
        const bool edited = ImGui::DragFloat3(
            "Rotation (deg)", glm::value_ptr(transform.rotationDeg), 0.5f, 0.0f, 0.0f, "%.2f");
        if (edited) {
            mutated = true;
        }
        trackLazyFieldUndo(scene, transform.rotationDeg, prev, edited, undoStack, undoLabel);
    }

    {
        const glm::vec3 prev = transform.scale;
        const bool edited =
            ImGui::DragFloat3("Scale", glm::value_ptr(transform.scale), 0.02f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            transform.scale = transform.safeScale();
            mutated = true;
        }
        trackLazyFieldUndo(scene, transform.scale, prev, edited, undoStack, undoLabel);
    }

    return mutated;
}

bool InspectorPanel::drawObjectInspector(scene::Scene& scene, scene::SceneObject& obj,
                                         scene::UndoStack& undoStack,
                                         std::optional<TextureBrowseRequest>* outTextureBrowse) {
    bool mutated = false;

    ImGui::Text("Object  #%llu", static_cast<unsigned long long>(obj.id.value));
    if (!obj.groupName.empty()) {
        ImGui::TextDisabled("Group: %s", obj.groupName.c_str());
    }
    ImGui::Separator();

    // Name
    {
        char nameBuf[128]{};
        std::snprintf(nameBuf, sizeof(nameBuf), "%s", obj.name.c_str());
        const std::string prev = obj.name;
        const bool edited = ImGui::InputText("Name", nameBuf, sizeof(nameBuf));
        if (edited) {
            obj.name = nameBuf;
            mutated = true;
        }
        trackLazyFieldUndo(scene, obj.name, prev, edited, undoStack, "Rename Object");
    }

    // Visibility
    {
        bool visible = obj.visible;
        if (ImGui::Checkbox("Visible", &visible)) {
            undoStack.pushUndoState(scene, visible ? "Show Object" : "Hide Object");
            obj.visible = visible;
            mutated = true;
        }
    }

    // Primitive Type
    if (obj.primitive == scene::PrimitiveType::Mesh) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("Primitive");
        ImGui::SameLine();
        ImGui::TextUnformatted("Mesh (Triangle Asset)");

        ImGui::Spacing();
        if (ImGui::CollapsingHeader("Mesh Asset", ImGuiTreeNodeFlags_DefaultOpen)) {
            const auto mesh = scene.findMesh(obj.meshId);
            if (!mesh) {
                ImGui::TextColored(ImVec4(0.95f, 0.36f, 0.36f, 1.0f), "Missing mesh asset (#%llu)",
                                   static_cast<unsigned long long>(obj.meshId.value));
            } else if (ImGui::BeginTable("##MeshAssetStats", 2,
                                         ImGuiTableFlags_SizingStretchProp |
                                             ImGuiTableFlags_NoBordersInBody)) {
                ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, 76.0f);
                ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);

                auto statRow = [](const char* key, const char* value,
                                  const char* tooltip = nullptr) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::TextDisabled("%s", key);
                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(value);
                    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("%s", tooltip);
                    }
                };

                statRow("Mesh", mesh->name.c_str(),
                        mesh->name.empty() ? nullptr : mesh->name.c_str());

                const std::string vertsStr = formatUnsignedWithCommas(mesh->vertexCount());
                statRow("Vertices", vertsStr.c_str());

                const std::string trisStr = formatUnsignedWithCommas(mesh->triangleCount());
                statRow("Triangles", trisStr.c_str());

                const scene::BvhStats& blas2 = mesh->blas.stats();
                const scene::Bvh4Stats& blas4 = mesh->blas4.stats();
                const std::string nodesStr = formatUnsignedWithCommas(blas2.nodeCount);
                char blasBuf[96]{};
                std::snprintf(blasBuf, sizeof(blasBuf), "Depth %u / %s nodes",
                              static_cast<unsigned>(blas2.maxDepth), nodesStr.c_str());
                char blasTip[192]{};
                std::snprintf(
                    blasTip, sizeof(blasTip),
                    "BVH2 (GPU): depth %u, %u nodes, %u leaves\n"
                    "BVH4 (CPU SIMD): depth %u, %u nodes, %u leaves",
                    static_cast<unsigned>(blas2.maxDepth), static_cast<unsigned>(blas2.nodeCount),
                    static_cast<unsigned>(blas2.leafCount), static_cast<unsigned>(blas4.maxDepth),
                    static_cast<unsigned>(blas4.nodeCount), static_cast<unsigned>(blas4.leafCount));
                statRow("BLAS", blasBuf, blasTip);

                const char* uvTip = mesh->hasTangents
                                        ? "Vertex UVs and Gram-Schmidt tangents present"
                                        : (mesh->hasTexCoords ? "Vertex UVs present" : nullptr);
                statRow("UVs", mesh->hasTexCoords ? "Yes" : "No", uvTip);

                if (!mesh->sourcePath.empty()) {
                    const std::string srcFile = utf8FilenameFromPath(mesh->sourcePath);
                    statRow("Source", srcFile.c_str(), mesh->sourcePath.c_str());
                }

                ImGui::EndTable();
            }
        }
    } else {
        constexpr std::array<scene::PrimitiveType, 5> kPrimitives = {
            scene::PrimitiveType::Sphere,   scene::PrimitiveType::Box,
            scene::PrimitiveType::Cylinder, scene::PrimitiveType::Cone,
            scene::PrimitiveType::Plane,
        };
        const std::string_view currentName = scene::primitiveTypeName(obj.primitive);
        if (ImGui::BeginCombo("Primitive", currentName.data())) {
            for (const auto prim : kPrimitives) {
                const bool isSelected = (prim == obj.primitive);
                if (ImGui::Selectable(scene::primitiveTypeName(prim).data(), isSelected)) {
                    if (prim != obj.primitive) {
                        undoStack.pushUndoState(scene, "Change Primitive");
                        obj.primitive = prim;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        mutated |= drawTransformEditor(obj.transform, scene, undoStack, "Transform Object");
        if (ImGui::Button("Reset Transform")) {
            undoStack.pushUndoState(scene, "Reset Transform");
            obj.transform = core::Transform{};
            mutated = true;
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        const scene::Material* currentMat = scene.findMaterial(obj.materialId);
        const char* previewName =
            (currentMat != nullptr) ? currentMat->name.c_str() : "<Default Material>";

        if (ImGui::BeginCombo("Assigned", previewName)) {
            for (const auto& mat : scene.materials()) {
                const bool isSelected = (mat.id == obj.materialId);
                char itemLabel[192]{};
                std::snprintf(itemLabel, sizeof(itemLabel), "%s##mat_%llu", mat.name.c_str(),
                              static_cast<unsigned long long>(mat.id.value));
                if (ImGui::Selectable(itemLabel, isSelected)) {
                    if (mat.id != obj.materialId) {
                        undoStack.pushUndoState(scene, "Assign Material");
                        obj.materialId = mat.id;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        if (ImGui::Button("+ New Material")) {
            undoStack.pushUndoState(scene, "Create Material");
            scene::Material newMat{};
            newMat.name = "Material " + std::to_string(scene.materials().size() + 1);
            const core::MaterialId newId = scene.addMaterial(std::move(newMat));
            obj.materialId = newId;
            mutated = true;
        }

        if (scene::Material* mat = scene.findMaterial(obj.materialId)) {
            ImGui::Separator();
            ImGui::PushID("MaterialProps");

            {
                char matNameBuf[128]{};
                std::snprintf(matNameBuf, sizeof(matNameBuf), "%s", mat->name.c_str());
                const std::string prev = mat->name;
                const bool edited = ImGui::InputText("Name", matNameBuf, sizeof(matNameBuf));
                if (edited) {
                    mat->name = matNameBuf;
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->name, prev, edited, undoStack, "Rename Material");
            }

            {
                const glm::vec3 prev = mat->albedo;
                const bool edited = ImGui::ColorEdit3("Albedo", glm::value_ptr(mat->albedo));
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->albedo, prev, edited, undoStack, "Edit Material");
            }

            {
                const glm::vec3 prev = mat->specular;
                const bool edited = ImGui::ColorEdit3("Specular", glm::value_ptr(mat->specular));
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->specular, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->shininess;
                const bool edited =
                    ImGui::DragFloat("Shininess", &mat->shininess, 1.0f, 1.0f, 512.0f, "%.1f");
                if (edited) {
                    mat->shininess = std::clamp(mat->shininess, 1.0f, 512.0f);
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->shininess, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->reflectivity;
                const bool edited =
                    ImGui::SliderFloat("Reflectivity", &mat->reflectivity, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->reflectivity, prev, edited, undoStack,
                                   "Edit Material");
            }

            {
                const float prev = mat->transmission;
                const bool edited =
                    ImGui::SliderFloat("Transmission", &mat->transmission, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->transmission, prev, edited, undoStack,
                                   "Edit Material");
            }

            {
                const float prev = mat->ior;
                const bool edited = ImGui::DragFloat("IOR", &mat->ior, 0.01f, 1.0f, 3.0f, "%.3f");
                if (edited) {
                    mat->ior = std::clamp(mat->ior, 1.0f, 3.0f);
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->ior, prev, edited, undoStack, "Edit Material");
            }

            {
                const glm::vec3 prev = mat->emission;
                const bool edited =
                    ImGui::ColorEdit3("Emission", glm::value_ptr(mat->emission),
                                      ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->emission, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->emissiveStrength;
                const bool edited = ImGui::DragFloat("Emissive Strength", &mat->emissiveStrength,
                                                     0.05f, 0.0f, 100.0f, "%.2f");
                if (edited) {
                    mat->emissiveStrength = std::clamp(mat->emissiveStrength, 0.0f, 100.0f);
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->emissiveStrength, prev, edited, undoStack,
                                   "Edit Emissive Strength");
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("HDR radiance multiplier for Emission / Emissive Map");
                }
            }

            {
                const float prev = mat->metallic;
                const bool edited =
                    ImGui::SliderFloat("Metallic", &mat->metallic, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->metallic, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->roughness;
                const bool edited =
                    ImGui::SliderFloat("Roughness", &mat->roughness, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackLazyFieldUndo(scene, mat->roughness, prev, edited, undoStack, "Edit Material");
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Advanced PBR (Path Tracer)",
                                  ImGuiTreeNodeFlags_SpanAvailWidth)) {
                {
                    const float prev = mat->anisotropy;
                    const bool edited =
                        ImGui::SliderFloat("Anisotropy", &mat->anisotropy, 0.0f, 1.0f, "%.2f");
                    if (edited) {
                        mat->anisotropy = std::clamp(mat->anisotropy, 0.0f, 1.0f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->anisotropy, prev, edited, undoStack,
                                       "Edit Material Anisotropy");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Directional microfacet stretch (e.g. brushed metal)");
                    }
                }

                {
                    const float prev = mat->anisotropyRotationDeg;
                    const bool edited = ImGui::SliderFloat(
                        "Anisotropy Angle", &mat->anisotropyRotationDeg, 0.0f, 360.0f, "%.1f deg");
                    if (edited) {
                        mat->anisotropyRotationDeg =
                            std::clamp(mat->anisotropyRotationDeg, 0.0f, 360.0f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->anisotropyRotationDeg, prev, edited, undoStack,
                                       "Edit Material Anisotropy Angle");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Tangent-plane rotation of anisotropic brush direction");
                    }
                }

                {
                    const float prev = mat->clearcoat;
                    const bool edited =
                        ImGui::SliderFloat("Clearcoat", &mat->clearcoat, 0.0f, 1.0f, "%.2f");
                    if (edited) {
                        mat->clearcoat = std::clamp(mat->clearcoat, 0.0f, 1.0f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->clearcoat, prev, edited, undoStack,
                                       "Edit Material Clearcoat");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Dielectric IOR 1.5 top lacquer coat weight (car paint, varnish)");
                    }
                }

                {
                    const float prev = mat->clearcoatRoughness;
                    const bool edited = ImGui::SliderFloat(
                        "Clearcoat Roughness", &mat->clearcoatRoughness, 0.01f, 1.0f, "%.2f");
                    if (edited) {
                        mat->clearcoatRoughness = std::clamp(mat->clearcoatRoughness, 0.01f, 1.0f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->clearcoatRoughness, prev, edited, undoStack,
                                       "Edit Clearcoat Roughness");
                }

                {
                    const glm::vec3 prev = mat->volumeAttenuationColor;
                    const bool edited = ImGui::ColorEdit3(
                        "Glass Volume Color", glm::value_ptr(mat->volumeAttenuationColor));
                    if (edited) {
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->volumeAttenuationColor, prev, edited, undoStack,
                                       "Edit Glass Volume Color");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Beer-Lambert internal tint color for transmissive glass");
                    }
                }

                {
                    const float prev = mat->volumeAttenuationDistance;
                    const bool edited =
                        ImGui::DragFloat("Absorption Distance", &mat->volumeAttenuationDistance,
                                         0.05f, 0.0f, 50.0f, "%.2f m");
                    if (edited) {
                        mat->volumeAttenuationDistance =
                            std::clamp(mat->volumeAttenuationDistance, 0.0f, 50.0f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->volumeAttenuationDistance, prev, edited,
                                       undoStack, "Edit Absorption Distance");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "0 = clear; > 0 = Beer-Lambert tinted absorption distance in meters");
                    }
                }

                ImGui::TreePop();
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Textures", ImGuiTreeNodeFlags_DefaultOpen |
                                                  ImGuiTreeNodeFlags_SpanAvailWidth)) {
                const ImGuiStyle& style = ImGui::GetStyle();
                auto drawTextureSlot =
                    [&](const char* slotId, const char* label, core::TextureId& slotTexId,
                        FileDialogAction browseAction, const char* clearUndoLabel) {
                        ImGui::PushID(slotId);

                        const bool hasTex = slotTexId.valid();
                        const float browseW =
                            ImGui::CalcTextSize("Browse...").x + style.FramePadding.x * 2.0f;
                        const float clearW =
                            hasTex ? (ImGui::CalcTextSize("X").x + style.FramePadding.x * 2.0f +
                                      style.ItemInnerSpacing.x)
                                   : 0.0f;
                        const float buttonsW = browseW + clearW;

                        const float rowStartX = ImGui::GetCursorPosX();
                        const float rowRightX = rowStartX + ImGui::GetContentRegionAvail().x;
                        const float labelWidth = ImGui::CalcTextSize(label).x;

                        ImGui::TextUnformatted(label);

                        const float btnX = rowRightX - buttonsW;
                        if (btnX > rowStartX + labelWidth + 6.0f) {
                            ImGui::SameLine(btnX);
                        } else {
                            ImGui::SameLine();
                        }

                        const bool canBrowse = (outTextureBrowse != nullptr);
                        ImGui::BeginDisabled(!canBrowse);
                        if (ImGui::SmallButton("Browse...")) {
                            if (outTextureBrowse != nullptr) {
                                *outTextureBrowse = TextureBrowseRequest{mat->id, browseAction};
                            }
                        }
                        ImGui::EndDisabled();

                        if (hasTex) {
                            ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
                            if (ImGui::SmallButton("X")) {
                                flushPendingEdit(scene, undoStack);
                                undoStack.pushUndoState(scene, clearUndoLabel);
                                slotTexId = core::TextureId{};
                                mutated = true;
                            }
                            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                                ImGui::SetTooltip("Clear %s", label);
                            }
                        }

                        if (const auto tex = scene.findTexture(slotTexId)) {
                            const std::string displayName = textureDisplayName(*tex);
                            ImGui::TextDisabled("  %s (%ux%u)", displayName.c_str(),
                                                static_cast<unsigned>(tex->width),
                                                static_cast<unsigned>(tex->height));
                            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                                if (!tex->sourcePath.empty()) {
                                    ImGui::SetTooltip("%s\n%ux%u  |  %s\n%s", tex->name.c_str(),
                                                      static_cast<unsigned>(tex->width),
                                                      static_cast<unsigned>(tex->height),
                                                      textureColorSpaceName(tex->colorSpace),
                                                      tex->sourcePath.c_str());
                                } else {
                                    ImGui::SetTooltip("%s\n%ux%u  |  %s", tex->name.c_str(),
                                                      static_cast<unsigned>(tex->width),
                                                      static_cast<unsigned>(tex->height),
                                                      textureColorSpaceName(tex->colorSpace));
                                }
                            }
                        } else if (slotTexId.valid()) {
                            ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.30f, 1.0f),
                                               "  Missing Texture (#%llu)",
                                               static_cast<unsigned long long>(slotTexId.value));
                        } else {
                            ImGui::TextDisabled("  None");
                        }

                        ImGui::PopID();
                    };

                drawTextureSlot("AlbedoMap", "Albedo Map", mat->albedoTextureId,
                                FileDialogAction::OpenTextureAlbedo, "Clear Albedo Map");
                ImGui::Spacing();

                drawTextureSlot("NormalMap", "Normal Map", mat->normalTextureId,
                                FileDialogAction::OpenTextureNormal, "Clear Normal Map");
                if (mat->normalTextureId.valid()) {
                    const float prevStrength = mat->normalStrength;
                    const bool edited = ImGui::DragFloat("Normal Strength", &mat->normalStrength,
                                                         0.02f, 0.0f, 2.5f, "%.2f");
                    if (edited) {
                        mat->normalStrength = std::clamp(mat->normalStrength, 0.0f, 2.5f);
                        mutated = true;
                    }
                    trackLazyFieldUndo(scene, mat->normalStrength, prevStrength, edited, undoStack,
                                       "Edit Normal Strength");
                }
                ImGui::Spacing();

                drawTextureSlot(
                    "MetalRoughMap", "Metal / Rough Map", mat->metallicRoughnessTextureId,
                    FileDialogAction::OpenTextureMetallicRoughness, "Clear Metal/Rough Map");
                ImGui::Spacing();

                drawTextureSlot("EmissiveMap", "Emissive Map", mat->emissiveTextureId,
                                FileDialogAction::OpenTextureEmissive, "Clear Emissive Map");

                ImGui::TreePop();
            }

            ImGui::PopID();
        } else {
            ImGui::TextDisabled("Assign or create a material to edit surface properties.");
        }
    }

    return mutated;
}

bool InspectorPanel::drawLightInspector(scene::Scene& scene, scene::Light& light,
                                        scene::UndoStack& undoStack) {
    bool mutated = false;

    ImGui::Text("Light  #%llu", static_cast<unsigned long long>(light.id.value));
    ImGui::Separator();

    {
        char nameBuf[128]{};
        std::snprintf(nameBuf, sizeof(nameBuf), "%s", light.name.c_str());
        const std::string prev = light.name;
        const bool edited = ImGui::InputText("Name", nameBuf, sizeof(nameBuf));
        if (edited) {
            light.name = nameBuf;
            mutated = true;
        }
        trackLazyFieldUndo(scene, light.name, prev, edited, undoStack, "Rename Light");
    }

    {
        bool enabled = light.enabled;
        if (ImGui::Checkbox("Enabled", &enabled)) {
            undoStack.pushUndoState(scene, enabled ? "Enable Light" : "Disable Light");
            light.enabled = enabled;
            mutated = true;
        }
    }

    {
        constexpr std::array<scene::LightType, 3> kLightTypes = {
            scene::LightType::Point,
            scene::LightType::Directional,
            scene::LightType::Area,
        };
        const std::string_view currentType = scene::lightTypeName(light.type);
        if (ImGui::BeginCombo("Type", currentType.data())) {
            for (const auto type : kLightTypes) {
                const bool isSelected = (type == light.type);
                if (ImGui::Selectable(scene::lightTypeName(type).data(), isSelected)) {
                    if (type != light.type) {
                        flushPendingEdit(scene, undoStack);
                        undoStack.pushUndoState(scene, "Change Light Type");
                        light.type = type;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        mutated |= drawTransformEditor(light.transform, scene, undoStack, "Transform Light");
        if (light.type == scene::LightType::Directional || light.type == scene::LightType::Area) {
            const glm::vec3 dir = light.worldDirection();
            ImGui::TextDisabled("World Dir: (%.2f, %.2f, %.2f)", dir.x, dir.y, dir.z);
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Emission", ImGuiTreeNodeFlags_DefaultOpen)) {
        {
            const glm::vec3 prev = light.color;
            const bool edited = ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
            if (edited) {
                mutated = true;
            }
            trackLazyFieldUndo(scene, light.color, prev, edited, undoStack, "Edit Light Color");
        }

        {
            const float prev = light.intensity;
            const bool edited =
                ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 100.0f, "%.2f");
            if (edited) {
                light.intensity = std::max(0.0f, light.intensity);
                mutated = true;
            }
            trackLazyFieldUndo(scene, light.intensity, prev, edited, undoStack,
                               "Edit Light Intensity");
        }

        switch (light.type) {
        case scene::LightType::Point: {
            const float prev = light.radius;
            const bool edited =
                ImGui::DragFloat("Emitter Radius (m)", &light.radius, 0.01f, 0.0f, 5.0f, "%.3f");
            if (edited) {
                light.radius = std::clamp(light.radius, 0.0f, 5.0f);
                mutated = true;
            }
            trackLazyFieldUndo(scene, light.radius, prev, edited, undoStack,
                               "Edit Light Emitter Radius");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip(
                    "0 = sharp point light; > 0 = soft spherical shadows in Path Tracer");
            }
            break;
        }
        case scene::LightType::Directional: {
            const float prev = light.angularRadiusDeg;
            const bool edited = ImGui::DragFloat("Sun Angle (deg)", &light.angularRadiusDeg, 0.02f,
                                                 0.0f, 15.0f, "%.2f");
            if (edited) {
                light.angularRadiusDeg = std::clamp(light.angularRadiusDeg, 0.0f, 15.0f);
                mutated = true;
            }
            trackLazyFieldUndo(scene, light.angularRadiusDeg, prev, edited, undoStack,
                               "Edit Light Sun Angle");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip(
                    "0 = crisp parallel rays; 0.53 deg = realistic solar disk soft shadows");
            }
            break;
        }
        case scene::LightType::Area: {
            {
                const float prev = light.width;
                const bool edited =
                    ImGui::DragFloat("Width (m)", &light.width, 0.05f, 0.05f, 50.0f, "%.2f");
                if (edited) {
                    light.width = std::clamp(light.width, 0.05f, 50.0f);
                    mutated = true;
                }
                trackLazyFieldUndo(scene, light.width, prev, edited, undoStack,
                                   "Edit Area Light Width");
            }
            {
                const float prev = light.height;
                const bool edited =
                    ImGui::DragFloat("Height (m)", &light.height, 0.05f, 0.05f, 50.0f, "%.2f");
                if (edited) {
                    light.height = std::clamp(light.height, 0.05f, 50.0f);
                    mutated = true;
                }
                trackLazyFieldUndo(scene, light.height, prev, edited, undoStack,
                                   "Edit Area Light Height");
            }
            {
                bool doubleSided = light.doubleSided;
                if (ImGui::Checkbox("Double-Sided", &doubleSided)) {
                    flushPendingEdit(scene, undoStack);
                    undoStack.pushUndoState(scene, doubleSided ? "Enable Double-Sided Area Light"
                                                               : "Disable Double-Sided Area Light");
                    light.doubleSided = doubleSided;
                    mutated = true;
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip(
                        "Emit light from both front and back faces of the rectangular softbox");
                }
            }
            break;
        }
        }
    }

    return mutated;
}

bool InspectorPanel::drawCameraInspector(scene::Scene& scene, scene::UndoStack& undoStack) {
    bool mutated = false;
    scene::Camera& cam = scene.renderCamera();

    const std::string& headerName =
        scene.renderCameraName().empty() ? std::string("Render Camera") : scene.renderCameraName();
    ImGui::TextUnformatted(headerName.c_str());
    ImGui::Separator();

    {
        std::string prevName = scene.renderCameraName();
        char nameBuf[128]{};
        std::snprintf(nameBuf, sizeof(nameBuf), "%s", prevName.c_str());
        const bool edited = ImGui::InputText("Name", nameBuf, sizeof(nameBuf));
        if (edited) {
            scene.renderCameraName() = nameBuf;
            mutated = true;
        }
        trackLazyFieldUndo(scene, scene.renderCameraName(), prevName, edited, undoStack,
                           "Rename Camera");
    }

    {
        const glm::vec3 prev = cam.position;
        const bool edited =
            ImGui::DragFloat3("Position", glm::value_ptr(cam.position), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackLazyFieldUndo(scene, cam.position, prev, edited, undoStack, "Move Render Camera");
    }

    {
        const glm::vec3 prev = cam.target;
        const bool edited =
            ImGui::DragFloat3("Target", glm::value_ptr(cam.target), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackLazyFieldUndo(scene, cam.target, prev, edited, undoStack, "Aim Render Camera");
    }

    {
        const float prev = cam.fovYDeg;
        const bool edited = ImGui::SliderFloat("FOV Y (deg)", &cam.fovYDeg, 15.0f, 120.0f, "%.1f");
        if (edited) {
            cam.fovYDeg = std::clamp(cam.fovYDeg, 15.0f, 120.0f);
            mutated = true;
        }
        trackLazyFieldUndo(scene, cam.fovYDeg, prev, edited, undoStack, "Edit Camera FOV");
    }

    {
        const float prev = cam.nearPlane;
        const bool edited =
            ImGui::DragFloat("Near Plane", &cam.nearPlane, 0.01f, 0.001f, 100.0f, "%.3f");
        if (edited) {
            cam.nearPlane =
                std::clamp(cam.nearPlane, 0.001f, std::max(0.01f, cam.farPlane - 0.01f));
            mutated = true;
        }
        trackLazyFieldUndo(scene, cam.nearPlane, prev, edited, undoStack, "Edit Camera Near Plane");
    }

    {
        const float prev = cam.farPlane;
        const bool edited =
            ImGui::DragFloat("Far Plane", &cam.farPlane, 1.0f, 1.0f, 10000.0f, "%.1f");
        if (edited) {
            cam.farPlane = std::clamp(cam.farPlane, cam.nearPlane + 0.1f, 10000.0f);
            mutated = true;
        }
        trackLazyFieldUndo(scene, cam.farPlane, prev, edited, undoStack, "Edit Camera Far Plane");
    }

    ImGui::Spacing();
    if (ImGui::Button("Look at Origin")) {
        undoStack.pushUndoState(scene, "Camera Look at Origin");
        cam.target = glm::vec3{0.0f};
        mutated = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Look at Selected")) {
        undoStack.pushUndoState(scene, "Camera Look at Selected");
        cam.target = resolveCameraFocusTarget(scene);
        mutated = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Aim at last selected object/light (or center of visible objects)");
    }

    return mutated;
}

template <typename T>
void InspectorPanel::trackLazyFieldUndo(scene::Scene& scene, T& field, const T& prevValue,
                                        bool editedThisFrame, scene::UndoStack& undoStack,
                                        const char* label) {
    const char* safeLabel = (label != nullptr) ? label : "Edit";
    const bool activated = ImGui::IsItemActivated();
    const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool deactivated = ImGui::IsItemDeactivated();

    auto capturePreEditScene = [&]() -> scene::Scene {
        if (!editedThisFrame) {
            return scene;
        }
        T current = std::move(field);
        field = prevValue;
        scene::Scene snapshot = scene;
        field = std::move(current);
        return snapshot;
    };

    if (activated) {
        if (m_activeEditSnapshot.has_value()) {
            const scene::Scene preScene = capturePreEditScene();
            if (*m_activeEditSnapshot != preScene) {
                undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
            }
            m_activeEditSnapshot = preScene;
        } else {
            m_activeEditSnapshot = capturePreEditScene();
        }
        m_activeEditLabel = safeLabel;
    } else if (editedThisFrame && !m_activeEditSnapshot.has_value()) {
        m_activeEditSnapshot = capturePreEditScene();
        m_activeEditLabel = safeLabel;
    }

    if (deactivatedAfterEdit) {
        if (m_activeEditSnapshot.has_value()) {
            if (*m_activeEditSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
            }
            m_activeEditSnapshot.reset();
            m_activeEditLabel.clear();
        } else if (editedThisFrame) {
            undoStack.pushUndoState(capturePreEditScene(), safeLabel);
        }
    } else if (deactivated) {
        m_activeEditSnapshot.reset();
        m_activeEditLabel.clear();
    }
}

} // namespace rs::editor
