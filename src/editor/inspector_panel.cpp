#include "editor/inspector_panel.hpp"

#include "core/math.hpp"
#include "io/io_utils.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_internal.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

inline constexpr float kMaxFiniteSceneCoord = 1.0e12f;

struct MultiScaleSession {
    bool active = false;
    float factor = 1.0f;
    glm::vec3 pivot{0.0f};
    std::unordered_map<uint64_t, core::Transform> initialTransforms;

    void reset() noexcept {
        active = false;
        factor = 1.0f;
        pivot = glm::vec3{0.0f};
        initialTransforms.clear();
    }
};

MultiScaleSession g_multiScaleSession{};
bool g_colorPickerPopupOpenThisFrame = false;

[[nodiscard]] float currentUiScale() noexcept {
    return std::max(ImGui::GetFontSize() / 15.0f, 1.0f);
}

[[nodiscard]] float sanitizeFiniteFloat(float value, float fallback) noexcept {
    if (!std::isfinite(value) || std::abs(value) > kMaxFiniteSceneCoord) {
        return fallback;
    }
    return value;
}

[[nodiscard]] float sanitizeClampedFloat(float value, float fallback, float lo, float hi) noexcept {
    const float safeFallback =
        (std::isfinite(fallback) && std::abs(fallback) <= kMaxFiniteSceneCoord)
            ? std::clamp(fallback, lo, hi)
            : lo;
    const float finite = sanitizeFiniteFloat(value, safeFallback);
    return std::clamp(finite, lo, hi);
}

void sanitizeFiniteVec3(glm::vec3& v, const glm::vec3& fallback) noexcept {
    v.x = sanitizeFiniteFloat(v.x, fallback.x);
    v.y = sanitizeFiniteFloat(v.y, fallback.y);
    v.z = sanitizeFiniteFloat(v.z, fallback.z);
}

void sanitizeColorVec3(glm::vec3& v, const glm::vec3& fallback, float maxChannel) noexcept {
    v.x = sanitizeClampedFloat(v.x, fallback.x, 0.0f, maxChannel);
    v.y = sanitizeClampedFloat(v.y, fallback.y, 0.0f, maxChannel);
    v.z = sanitizeClampedFloat(v.z, fallback.z, 0.0f, maxChannel);
}

[[nodiscard]] std::string trimWhitespace(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start])) != 0) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1u])) != 0) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

[[nodiscard]] int inputTextStringResizeCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        const size_t newLen = (data->BufTextLen > 0) ? static_cast<size_t>(data->BufTextLen) : 0u;
        str->resize(newLen);
        data->Buf = str->data();
    }
    return 0;
}

[[nodiscard]] bool inputTextString(const char* label, std::string& text,
                                   ImGuiInputTextFlags flags = ImGuiInputTextFlags_None) {
    const ImGuiInputTextFlags effectiveFlags = flags | ImGuiInputTextFlags_CallbackResize;
    if (text.capacity() == 0u) {
        text.reserve(32u);
    }
    return ImGui::InputText(label, text.data(), text.capacity() + 1u, effectiveFlags,
                            inputTextStringResizeCallback, &text);
}

/// Escapes consecutive `#` sequences (`##` / `###`) so user-authored names can never truncate
/// visible text or override `ImGui::PushID()` stacks inside `ImGui::Selectable`.
[[nodiscard]] std::string makeSafeImGuiDisplayLabel(std::string_view text,
                                                    std::string_view fallback) {
    if (text.empty()) {
        return std::string(fallback);
    }
    std::string out;
    out.reserve(text.size() + 8u);
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        out.push_back(c);
        if (c == '#' && (i + 1u) < text.size() && text[i + 1u] == '#') {
            out.push_back(' ');
        }
    }
    return out;
}

template <typename PreEditNameFn, typename TrackFn>
bool drawSanitizedNameField(const char* label, std::string& nameField,
                            const char* fallbackNonEmptyName,
                            const std::optional<scene::Scene>& activeEditSnapshot,
                            uint32_t activeEditWidgetId, PreEditNameFn&& getPreEditName,
                            TrackFn&& trackUndo) {
    std::string editBuf = nameField;
    const std::string prev = nameField;
    const bool inputEdited = inputTextString(label, editBuf);
    const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool deactivated = ImGui::IsItemDeactivated();
    const uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());

    auto resolveRestoreName = [&]() -> std::string {
        if (activeEditSnapshot.has_value() && activeEditWidgetId == widgetId) {
            const std::string preEdit = io::sanitizeUtf8(getPreEditName(*activeEditSnapshot));
            if (!trimWhitespace(preEdit).empty()) {
                return preEdit;
            }
        }
        const std::string sanitizedPrev = io::sanitizeUtf8(prev);
        if (!trimWhitespace(sanitizedPrev).empty()) {
            return sanitizedPrev;
        }
        return std::string(fallbackNonEmptyName);
    };

    bool fieldEdited = false;
    if (inputEdited) {
        const std::string sanitized = io::sanitizeUtf8(editBuf);
        const std::string trimmed = trimWhitespace(sanitized);
        if (trimmed.empty()) {
            const std::string restored = resolveRestoreName();
            if (nameField != restored) {
                nameField = restored;
                fieldEdited = true;
            }
        } else if (nameField != sanitized) {
            nameField = sanitized;
            fieldEdited = true;
        }
    }

    const bool ownsActiveSnapshot =
        !activeEditSnapshot.has_value() || activeEditWidgetId == widgetId;
    if ((deactivatedAfterEdit || deactivated) && ownsActiveSnapshot) {
        const std::string sanitized = io::sanitizeUtf8(editBuf);
        const std::string trimmed = trimWhitespace(sanitized);
        if (trimmed.empty()) {
            const std::string restored = resolveRestoreName();
            if (nameField != restored) {
                nameField = restored;
                fieldEdited = true;
            }
        } else if (nameField != trimmed) {
            nameField = trimmed;
            fieldEdited = true;
        }
    }

    trackUndo(nameField, prev, fieldEdited);
    return fieldEdited;
}

template <typename TrackFn>
bool editColorField(const char* label, glm::vec3& colorField, ImGuiColorEditFlags flags,
                    float maxChannel, const std::optional<scene::Scene>& activeEditSnapshot,
                    bool& activeEditIsColorPicker, TrackFn&& trackUndo) {
    const glm::vec3 prev = colorField;
    bool edited = ImGui::ColorEdit3(label, glm::value_ptr(colorField), flags);
    const bool colorActivated = ImGui::IsItemActivated();
    const bool colorDeactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool colorDeactivated = ImGui::IsItemDeactivated();

    if (edited) {
        sanitizeColorVec3(colorField, prev, maxChannel);
        if (colorField == prev) {
            edited = false;
        }
    }

    trackUndo(colorField, prev, edited);

    if ((colorActivated || edited) && activeEditSnapshot.has_value() &&
        !colorDeactivatedAfterEdit && !colorDeactivated) {
        activeEditIsColorPicker = true;
    }

    ImGui::PushID(label);
    if (ImGui::IsPopupOpen("picker")) {
        g_colorPickerPopupOpenThisFrame = true;
    }
    ImGui::PopID();

    return edited;
}

[[nodiscard]] core::Aabb
computeObjectWorldBoundsWithMesh(const scene::SceneObject& obj,
                                 const scene::TriangleMesh* mesh) noexcept {
    const glm::mat4 model = obj.transform.modelMatrix();
    core::Aabb localBox{};
    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (mesh != nullptr && !mesh->empty() && mesh->localBounds.valid()) {
            localBox = mesh->localBounds;
        } else {
            return core::Aabb{};
        }
    } else if (obj.primitive == scene::PrimitiveType::Plane) {
        localBox.min = glm::vec3{-0.5f, -1e-4f, -0.5f};
        localBox.max = glm::vec3{0.5f, 1e-4f, 0.5f};
    } else {
        localBox.min = glm::vec3{-0.5f};
        localBox.max = glm::vec3{0.5f};
    }

    core::Aabb worldBox{};
    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? localBox.min.x : localBox.max.x;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? localBox.min.y : localBox.max.y;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? localBox.min.z : localBox.max.z;
                worldBox.expand(glm::vec3{model * glm::vec4{x, y, z, 1.0f}});
            }
        }
    }
    return worldBox;
}

[[nodiscard]] std::string utf8FilenameFromPath(std::string_view utf8Path) {
    if (utf8Path.empty()) {
        return {};
    }
    const std::filesystem::path p = io::utf8ToPathSafe(utf8Path);
    const std::string name = io::pathToUtf8Safe(p.filename());
    if (name.empty()) {
        return std::string(utf8Path);
    }
    return name;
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
    std::unordered_set<std::string_view> existingGroups;
    existingGroups.reserve(scene.objects().size());
    for (const auto& obj : scene.objects()) {
        if (!obj.groupName.empty()) {
            existingGroups.insert(obj.groupName);
        }
    }

    uint32_t idx = 1u;
    std::string candidate = "Group 1";
    while (existingGroups.find(candidate) != existingGroups.end()) {
        ++idx;
        candidate = "Group " + std::to_string(idx);
    }
    return candidate;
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
                              std::string& activeEditLabel, uint32_t& activeEditWidgetId,
                              bool& activeEditIsColorPicker, FlushFn&& flushPendingEdit) {
    bool mutated = false;

    if (g_multiScaleSession.active && !activeEditSnapshot.has_value()) {
        g_multiScaleSession.reset();
    }

    // Build O(1) lookup tables once so multi-object inspection and scaling run in O(N) (C7-022).
    std::unordered_map<uint64_t, scene::SceneObject*> objectMap;
    objectMap.reserve(scene.objects().size());
    for (auto& obj : scene.objects()) {
        objectMap.emplace(obj.id.value, &obj);
    }

    std::unordered_map<uint64_t, const scene::TriangleMesh*> meshMap;
    if (!scene.meshes().empty()) {
        meshMap.reserve(scene.meshes().size());
        for (const auto& mesh : scene.meshes()) {
            if (mesh) {
                meshMap.emplace(mesh->id.value, mesh.get());
            }
        }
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
        const auto objIt = objectMap.find(oid.value);
        if (objIt == objectMap.end()) {
            continue;
        }
        scene::SceneObject* obj = objIt->second;
        selectedObjs.push_back(obj);

        const scene::TriangleMesh* meshPtr = nullptr;
        if (obj->primitive == scene::PrimitiveType::Mesh) {
            ++meshObjectCount;
            if (const auto meshIt = meshMap.find(obj->meshId.value); meshIt != meshMap.end()) {
                meshPtr = meshIt->second;
                totalTriangles += meshPtr->triangleCount();
            }
        }

        const core::Aabb wb = computeObjectWorldBoundsWithMesh(*obj, meshPtr);
        if (wb.valid()) {
            combinedBounds.expand(wb);
        }
        if (obj->visible) {
            ++visibleCount;
        }
        if (!obj->groupName.empty()) {
            ++groupedCount;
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
            const bool rawEdited = ImGui::DragFloat3("Center Position", glm::value_ptr(center),
                                                     0.05f, 0.0f, 0.0f, "%.3f");
            const bool activated = ImGui::IsItemActivated();
            const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
            const bool deactivated = ImGui::IsItemDeactivated();
            uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
            if (widgetId == 0u && (activated || rawEdited || deactivatedAfterEdit || deactivated)) {
                widgetId = static_cast<uint32_t>(ImGui::GetID("Center Position"));
                if (widgetId == 0u) {
                    widgetId = 1u;
                }
            }

            if (rawEdited) {
                sanitizeFiniteVec3(center, prevCenter);
            }
            const glm::vec3 delta = rawEdited ? (center - prevCenter) : glm::vec3{0.0f};
            const bool hasValidDelta = rawEdited && std::isfinite(delta.x) &&
                                       std::isfinite(delta.y) && std::isfinite(delta.z) &&
                                       (glm::dot(delta, delta) > 0.0f);

            const std::string moveLabel = "Move " + countSuffix;
            if (activated) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId != widgetId) {
                    flushPendingEdit();
                }
                if (!activeEditSnapshot.has_value()) {
                    activeEditSnapshot = scene;
                }
                activeEditLabel = moveLabel;
                activeEditWidgetId = widgetId;
                activeEditIsColorPicker = false;
            } else if (hasValidDelta) {
                if (!activeEditSnapshot.has_value()) {
                    activeEditSnapshot = scene;
                    activeEditLabel = moveLabel;
                    activeEditWidgetId = widgetId;
                    activeEditIsColorPicker = false;
                } else if (activeEditWidgetId != widgetId && !deactivatedAfterEdit &&
                           !deactivated) {
                    flushPendingEdit();
                    activeEditSnapshot = scene;
                    activeEditLabel = moveLabel;
                    activeEditWidgetId = widgetId;
                    activeEditIsColorPicker = false;
                }
            }

            if (hasValidDelta) {
                for (scene::SceneObject* obj : selectedObjs) {
                    const glm::vec3 prevPos = obj->transform.position;
                    obj->transform.position = prevPos + delta;
                    sanitizeFiniteVec3(obj->transform.position, prevPos);
                }
                if (combinedBounds.valid()) {
                    combinedBounds.min += delta;
                    combinedBounds.max += delta;
                }
                mutated = true;
            }

            if (deactivatedAfterEdit) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId == widgetId) {
                    flushPendingEdit();
                }
            } else if (deactivated) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId == widgetId) {
                    if (*activeEditSnapshot == scene) {
                        activeEditSnapshot.reset();
                        activeEditLabel.clear();
                        activeEditWidgetId = 0;
                        activeEditIsColorPicker = false;
                    } else {
                        flushPendingEdit();
                    }
                }
            }
        }

        // Rigid Uniform Scale around combined world AABB center (live drag + quick multipliers)
        {
            const glm::vec3 currentPivot =
                combinedBounds.valid() ? combinedBounds.center() : glm::vec3{0.0f};
            const float prevFactor = g_multiScaleSession.active ? g_multiScaleSession.factor : 1.0f;
            float scaleFactor = prevFactor;

            const bool rawEdited = ImGui::DragFloat("Scale Selected", &scaleFactor, 0.01f, 0.05f,
                                                    20.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
            const bool activated = ImGui::IsItemActivated();
            const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
            const bool deactivated = ImGui::IsItemDeactivated();
            uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
            if (widgetId == 0u && (activated || rawEdited || deactivatedAfterEdit || deactivated)) {
                widgetId = static_cast<uint32_t>(ImGui::GetID("Scale Selected"));
                if (widgetId == 0u) {
                    widgetId = 1u;
                }
            }

            const float clampedFactor =
                rawEdited ? sanitizeClampedFloat(scaleFactor, prevFactor, 0.05f, 20.0f)
                          : prevFactor;
            const bool edited = rawEdited && (clampedFactor != prevFactor);

            auto beginMultiScaleSession = [&]() {
                g_multiScaleSession.active = true;
                g_multiScaleSession.factor = 1.0f;
                g_multiScaleSession.pivot = currentPivot;
                g_multiScaleSession.initialTransforms.clear();
                g_multiScaleSession.initialTransforms.reserve(selectedObjs.size());
                for (const scene::SceneObject* obj : selectedObjs) {
                    g_multiScaleSession.initialTransforms.emplace(obj->id.value, obj->transform);
                }
            };

            const std::string scaleLabel = "Scale " + countSuffix;
            if (activated) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId != widgetId) {
                    flushPendingEdit();
                }
                if (!activeEditSnapshot.has_value()) {
                    activeEditSnapshot = scene;
                }
                activeEditLabel = scaleLabel;
                activeEditWidgetId = widgetId;
                activeEditIsColorPicker = false;
                if (!g_multiScaleSession.active) {
                    beginMultiScaleSession();
                }
            } else if (edited) {
                if (!activeEditSnapshot.has_value()) {
                    activeEditSnapshot = scene;
                    activeEditLabel = scaleLabel;
                    activeEditWidgetId = widgetId;
                    activeEditIsColorPicker = false;
                } else if (activeEditWidgetId != widgetId && !deactivatedAfterEdit &&
                           !deactivated) {
                    flushPendingEdit();
                    activeEditSnapshot = scene;
                    activeEditLabel = scaleLabel;
                    activeEditWidgetId = widgetId;
                    activeEditIsColorPicker = false;
                }
                if (!g_multiScaleSession.active && activeEditWidgetId == widgetId) {
                    beginMultiScaleSession();
                }
            }

            if (edited && activeEditSnapshot.has_value() && activeEditWidgetId == widgetId &&
                g_multiScaleSession.active) {
                g_multiScaleSession.factor = clampedFactor;
                for (scene::SceneObject* dstObj : selectedObjs) {
                    const auto it = g_multiScaleSession.initialTransforms.find(dstObj->id.value);
                    if (it == g_multiScaleSession.initialTransforms.end()) {
                        continue;
                    }
                    const core::Transform& origTransform = it->second;
                    glm::vec3 newPos =
                        g_multiScaleSession.pivot +
                        (origTransform.position - g_multiScaleSession.pivot) * clampedFactor;
                    sanitizeFiniteVec3(newPos, dstObj->transform.position);
                    dstObj->transform.position = newPos;

                    glm::vec3 newScale = origTransform.scale * clampedFactor;
                    sanitizeFiniteVec3(newScale, dstObj->transform.scale);
                    dstObj->transform.scale = newScale;
                    dstObj->transform.scale = dstObj->transform.safeScale();
                }
                mutated = true;
            }

            if (deactivatedAfterEdit) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId == widgetId) {
                    flushPendingEdit();
                }
            } else if (deactivated) {
                if (activeEditSnapshot.has_value() && activeEditWidgetId == widgetId) {
                    if (*activeEditSnapshot == scene) {
                        activeEditSnapshot.reset();
                        activeEditLabel.clear();
                        activeEditWidgetId = 0;
                        activeEditIsColorPicker = false;
                        g_multiScaleSession.reset();
                    } else {
                        flushPendingEdit();
                    }
                }
            }

            // Quick uniform scale buttons
            auto applyQuickScale = [&](float mult) {
                flushPendingEdit();
                undoStack.pushUndoState(scene, "Scale " + countSuffix);
                const glm::vec3 pivot =
                    combinedBounds.valid() ? combinedBounds.center() : glm::vec3{0.0f};
                for (scene::SceneObject* obj : selectedObjs) {
                    glm::vec3 newPos = pivot + (obj->transform.position - pivot) * mult;
                    sanitizeFiniteVec3(newPos, obj->transform.position);
                    obj->transform.position = newPos;

                    glm::vec3 newScale = obj->transform.scale * mult;
                    sanitizeFiniteVec3(newScale, obj->transform.scale);
                    obj->transform.scale = newScale;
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
            !allSameMat
                ? "<Mixed Materials>"
                : (sharedMat != nullptr
                       ? (sharedMat->name.empty() ? "<Unnamed Material>" : sharedMat->name.c_str())
                       : "<Default Material>");

        if (ImGui::BeginCombo("Shared Material", previewName)) {
            for (const auto& mat : scene.materials()) {
                const bool isSelected = allSameMat && (mat.id == sharedMatId);
                ImGui::PushID(static_cast<int>(mat.id.value & 0xFFFFFFFFu));
                ImGui::PushID(static_cast<int>(mat.id.value >> 32u));
                const std::string itemLabel =
                    makeSafeImGuiDisplayLabel(mat.name, "<Unnamed Material>");
                if (ImGui::Selectable(itemLabel.c_str(), isSelected)) {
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
                ImGui::PopID();
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    }

    return mutated;
}

} // namespace

void InspectorPanel::commitPendingEdit(const scene::Scene& currentScene,
                                       scene::UndoStack& undoStack) {
    flushPendingEdit(currentScene, undoStack);
    g_multiScaleSession.reset();
}

void InspectorPanel::resetPendingEdit(bool clearLastEntity) noexcept {
    m_activeEditSnapshot.reset();
    m_activeEditLabel.clear();
    m_activeEditWidgetId = 0;
    m_activeEditIsColorPicker = false;
    g_multiScaleSession.reset();
    m_lastDrawnSelection.clear();
    if (clearLastEntity) {
        m_lastEntitySelection.clear();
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
    m_activeEditWidgetId = 0;
    m_activeEditIsColorPicker = false;
    g_multiScaleSession.reset();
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
    g_colorPickerPopupOpenThisFrame = false;

    if (!ImGui::Begin("Inspector")) {
        flushPendingEdit(scene, undoStack);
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
            ImGui::PushID(static_cast<int>(selection.kind));
            ImGui::PushID("MultiObject");
            mutated |= drawMultiObjectInspector(
                scene, selection, undoStack, m_activeEditSnapshot, m_activeEditLabel,
                m_activeEditWidgetId, m_activeEditIsColorPicker,
                [this, &scene, &undoStack]() { flushPendingEdit(scene, undoStack); });
            ImGui::PopID();
            ImGui::PopID();
        } else if (auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            ImGui::PushID(static_cast<int>(selection.kind));
            ImGui::PushID(static_cast<int>(selection.id & 0xFFFFFFFFu));
            ImGui::PushID(static_cast<int>(selection.id >> 32u));
            mutated |= drawObjectInspector(scene, *obj, undoStack, outTextureBrowse);
            ImGui::PopID();
            ImGui::PopID();
            ImGui::PopID();
        }
        break;
    case scene::SelectionKind::Light:
        if (auto* light = scene.findLight(core::LightId{selection.id})) {
            ImGui::PushID(static_cast<int>(selection.kind));
            ImGui::PushID(static_cast<int>(selection.id & 0xFFFFFFFFu));
            ImGui::PushID(static_cast<int>(selection.id >> 32u));
            mutated |= drawLightInspector(scene, *light, undoStack);
            ImGui::PopID();
            ImGui::PopID();
            ImGui::PopID();
        }
        break;
    case scene::SelectionKind::RenderCamera:
        ImGui::PushID(static_cast<int>(selection.kind));
        ImGui::PushID(static_cast<int>(selection.id & 0xFFFFFFFFu));
        ImGui::PushID(static_cast<int>(selection.id >> 32u));
        mutated |= drawCameraInspector(scene, undoStack);
        ImGui::PopID();
        ImGui::PopID();
        ImGui::PopID();
        break;
    case scene::SelectionKind::None:
        ImGui::TextDisabled("Nothing selected");
        ImGui::Spacing();
        ImGui::TextWrapped(
            "Select an object, light, or Render Camera in any viewport or the Scene panel "
            "to inspect and edit its properties.");
        break;
    }

    if (m_activeEditSnapshot.has_value() && m_activeEditIsColorPicker &&
        !g_colorPickerPopupOpenThisFrame && !ImGui::IsPopupOpen("picker") &&
        static_cast<uint32_t>(ImGui::GetActiveID()) != m_activeEditWidgetId) {
        flushPendingEdit(scene, undoStack);
    }

    ImGui::End();
    return mutated;
}

bool InspectorPanel::drawTransformEditor(core::Transform& transform, scene::Scene& scene,
                                         scene::UndoStack& undoStack, const char* undoLabel) {
    bool mutated = false;

    {
        const glm::vec3 prev = transform.position;
        bool edited = ImGui::DragFloat3("Position", glm::value_ptr(transform.position), 0.05f, 0.0f,
                                        0.0f, "%.3f");
        if (edited) {
            sanitizeFiniteVec3(transform.position, prev);
            if (transform.position != prev) {
                mutated = true;
            } else {
                edited = false;
            }
        }
        trackLazyFieldUndo(scene, transform.position, prev, edited, undoStack, undoLabel);
    }

    {
        const glm::vec3 prev = transform.rotationDeg;
        bool edited = ImGui::DragFloat3("Rotation (deg)", glm::value_ptr(transform.rotationDeg),
                                        0.5f, 0.0f, 0.0f, "%.2f");
        if (edited) {
            sanitizeFiniteVec3(transform.rotationDeg, prev);
            if (transform.rotationDeg != prev) {
                mutated = true;
            } else {
                edited = false;
            }
        }
        trackLazyFieldUndo(scene, transform.rotationDeg, prev, edited, undoStack, undoLabel);
    }

    {
        const glm::vec3 prev = transform.scale;
        bool edited =
            ImGui::DragFloat3("Scale", glm::value_ptr(transform.scale), 0.02f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            sanitizeFiniteVec3(transform.scale, prev);
            transform.scale = transform.safeScale();
            if (transform.scale != prev) {
                mutated = true;
            } else {
                edited = false;
            }
        }
        trackLazyFieldUndo(scene, transform.scale, prev, edited, undoStack, undoLabel);
    }

    return mutated;
}

bool InspectorPanel::drawObjectInspector(scene::Scene& scene, scene::SceneObject& obj,
                                         scene::UndoStack& undoStack,
                                         std::optional<TextureBrowseRequest>* outTextureBrowse) {
    bool mutated = false;
    const float uiScale = currentUiScale();

    ImGui::Text("Object  #%llu", static_cast<unsigned long long>(obj.id.value));
    if (!obj.groupName.empty()) {
        ImGui::TextDisabled("Group: %s", obj.groupName.c_str());
    }
    ImGui::Separator();

    // Name
    {
        const core::ObjectId targetId = obj.id;
        mutated |= drawSanitizedNameField(
            "Name", obj.name, "Object", m_activeEditSnapshot, m_activeEditWidgetId,
            [targetId](const scene::Scene& snap) -> std::string {
                const auto* orig = snap.findObject(targetId);
                return (orig != nullptr) ? orig->name : std::string{};
            },
            [&](std::string& field, const std::string& prev, bool edited) {
                trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Rename Object");
            });
    }

    // Visibility
    {
        bool visible = obj.visible;
        if (ImGui::Checkbox("Visible", &visible)) {
            flushPendingEdit(scene, undoStack);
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
                ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, 76.0f * uiScale);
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
                        flushPendingEdit(scene, undoStack);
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
            flushPendingEdit(scene, undoStack);
            undoStack.pushUndoState(scene, "Reset Transform");
            obj.transform = core::Transform{};
            mutated = true;
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        const scene::Material* currentMat = scene.findMaterial(obj.materialId);
        const char* previewName =
            (currentMat != nullptr)
                ? (currentMat->name.empty() ? "<Unnamed Material>" : currentMat->name.c_str())
                : "<Default Material>";

        if (ImGui::BeginCombo("Assigned", previewName)) {
            for (const auto& mat : scene.materials()) {
                const bool isSelected = (mat.id == obj.materialId);
                ImGui::PushID(static_cast<int>(mat.id.value & 0xFFFFFFFFu));
                ImGui::PushID(static_cast<int>(mat.id.value >> 32u));
                const std::string itemLabel =
                    makeSafeImGuiDisplayLabel(mat.name, "<Unnamed Material>");
                if (ImGui::Selectable(itemLabel.c_str(), isSelected)) {
                    if (mat.id != obj.materialId) {
                        flushPendingEdit(scene, undoStack);
                        undoStack.pushUndoState(scene, "Assign Material");
                        obj.materialId = mat.id;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
                ImGui::PopID();
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }

        if (ImGui::Button("+ New Material")) {
            flushPendingEdit(scene, undoStack);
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
            ImGui::PushID(static_cast<int>(mat->id.value & 0xFFFFFFFFu));
            ImGui::PushID(static_cast<int>(mat->id.value >> 32u));

            {
                const core::MaterialId targetMatId = mat->id;
                mutated |= drawSanitizedNameField(
                    "Name", mat->name, "Material", m_activeEditSnapshot, m_activeEditWidgetId,
                    [targetMatId](const scene::Scene& snap) -> std::string {
                        const auto* orig = snap.findMaterial(targetMatId);
                        return (orig != nullptr) ? orig->name : std::string{};
                    },
                    [&](std::string& field, const std::string& prev, bool edited) {
                        trackLazyFieldUndo(scene, field, prev, edited, undoStack,
                                           "Rename Material");
                    });
            }

            {
                mutated |= editColorField(
                    "Albedo", mat->albedo, ImGuiColorEditFlags_None, 1.0f, m_activeEditSnapshot,
                    m_activeEditIsColorPicker,
                    [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                        trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Edit Material");
                    });
            }

            {
                mutated |= editColorField(
                    "Specular", mat->specular, ImGuiColorEditFlags_None, 1.0f, m_activeEditSnapshot,
                    m_activeEditIsColorPicker,
                    [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                        trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Edit Material");
                    });
            }

            {
                const float prev = mat->shininess;
                bool edited = ImGui::DragFloat("Shininess", &mat->shininess, 1.0f, 1.0f, 512.0f,
                                               "%.1f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->shininess = sanitizeClampedFloat(mat->shininess, prev, 1.0f, 512.0f);
                    if (mat->shininess != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->shininess, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->reflectivity;
                bool edited = ImGui::SliderFloat("Reflectivity", &mat->reflectivity, 0.0f, 1.0f,
                                                 "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->reflectivity = sanitizeClampedFloat(mat->reflectivity, prev, 0.0f, 1.0f);
                    if (mat->reflectivity != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->reflectivity, prev, edited, undoStack,
                                   "Edit Material");
            }

            {
                const float prev = mat->transmission;
                bool edited = ImGui::SliderFloat("Transmission", &mat->transmission, 0.0f, 1.0f,
                                                 "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->transmission = sanitizeClampedFloat(mat->transmission, prev, 0.0f, 1.0f);
                    if (mat->transmission != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->transmission, prev, edited, undoStack,
                                   "Edit Material");
            }

            {
                const float prev = mat->ior;
                bool edited = ImGui::DragFloat("IOR", &mat->ior, 0.01f, 1.0f, 3.0f, "%.3f",
                                               ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->ior = sanitizeClampedFloat(mat->ior, prev, 1.0f, 3.0f);
                    if (mat->ior != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->ior, prev, edited, undoStack, "Edit Material");
            }

            {
                mutated |= editColorField(
                    "Emission", mat->emission, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR,
                    1000.0f, m_activeEditSnapshot, m_activeEditIsColorPicker,
                    [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                        trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Edit Material");
                    });
            }

            {
                const float prev = mat->emissiveStrength;
                bool edited = ImGui::DragFloat("Emissive Strength", &mat->emissiveStrength, 0.05f,
                                               0.0f, 100.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->emissiveStrength =
                        sanitizeClampedFloat(mat->emissiveStrength, prev, 0.0f, 100.0f);
                    if (mat->emissiveStrength != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->emissiveStrength, prev, edited, undoStack,
                                   "Edit Emissive Strength");
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("HDR radiance multiplier for Emission / Emissive Map");
                }
            }

            {
                const float prev = mat->metallic;
                bool edited = ImGui::SliderFloat("Metallic", &mat->metallic, 0.0f, 1.0f, "%.2f",
                                                 ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->metallic = sanitizeClampedFloat(mat->metallic, prev, 0.0f, 1.0f);
                    if (mat->metallic != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->metallic, prev, edited, undoStack, "Edit Material");
            }

            {
                const float prev = mat->roughness;
                bool edited = ImGui::SliderFloat("Roughness", &mat->roughness, 0.0f, 1.0f, "%.2f",
                                                 ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    mat->roughness = sanitizeClampedFloat(mat->roughness, prev, 0.0f, 1.0f);
                    if (mat->roughness != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, mat->roughness, prev, edited, undoStack, "Edit Material");
            }

            {
                constexpr std::array<std::pair<scene::AlphaMode, const char*>, 3> kAlphaModes = {{
                    {scene::AlphaMode::Opaque, "Opaque"},
                    {scene::AlphaMode::Mask, "Mask (Cutout)"},
                    {scene::AlphaMode::Blend, "Blend (Opacity)"},
                }};
                const char* currentAlphaLabel = "Opaque";
                for (const auto& [mode, label] : kAlphaModes) {
                    if (mode == mat->alphaMode) {
                        currentAlphaLabel = label;
                        break;
                    }
                }
                if (ImGui::BeginCombo("Alpha Mode", currentAlphaLabel)) {
                    for (const auto& [mode, label] : kAlphaModes) {
                        const bool isSelected = (mode == mat->alphaMode);
                        if (ImGui::Selectable(label, isSelected)) {
                            if (mode != mat->alphaMode) {
                                flushPendingEdit(scene, undoStack);
                                undoStack.pushUndoState(scene, "Change Alpha Mode");
                                mat->alphaMode = mode;
                                mutated = true;
                            }
                        }
                        if (isSelected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip(
                        "Opaque = ignore alpha; Mask = hard cutout; Blend = stochastic opacity");
                }
            }

            if (mat->alphaMode != scene::AlphaMode::Opaque) {
                {
                    const float prev = mat->opacity;
                    bool edited = ImGui::SliderFloat("Opacity", &mat->opacity, 0.0f, 1.0f, "%.2f",
                                                     ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->opacity = sanitizeClampedFloat(mat->opacity, prev, 0.0f, 1.0f);
                        if (mat->opacity != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->opacity, prev, edited, undoStack,
                                       "Edit Material Opacity");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Scalar alpha multiplier combined with Albedo Map alpha channel");
                    }
                }

                if (mat->alphaMode == scene::AlphaMode::Mask) {
                    const float prev = mat->alphaCutoff;
                    bool edited = ImGui::SliderFloat("Alpha Cutoff", &mat->alphaCutoff, 0.0f, 1.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->alphaCutoff = sanitizeClampedFloat(mat->alphaCutoff, prev, 0.0f, 1.0f);
                        if (mat->alphaCutoff != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->alphaCutoff, prev, edited, undoStack,
                                       "Edit Alpha Cutoff");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Hard cutout threshold: ray passes through when opacity * alpha < "
                            "cutoff");
                    }
                }
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Advanced PBR (Path Tracer)",
                                  ImGuiTreeNodeFlags_SpanAvailWidth)) {
                {
                    const float prev = mat->anisotropy;
                    bool edited = ImGui::SliderFloat("Anisotropy", &mat->anisotropy, 0.0f, 1.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->anisotropy = sanitizeClampedFloat(mat->anisotropy, prev, 0.0f, 1.0f);
                        if (mat->anisotropy != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->anisotropy, prev, edited, undoStack,
                                       "Edit Material Anisotropy");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Directional microfacet stretch (e.g. brushed metal)");
                    }
                }

                {
                    const float prev = mat->anisotropyRotationDeg;
                    bool edited =
                        ImGui::SliderFloat("Anisotropy Angle", &mat->anisotropyRotationDeg, 0.0f,
                                           360.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->anisotropyRotationDeg =
                            sanitizeClampedFloat(mat->anisotropyRotationDeg, prev, 0.0f, 360.0f);
                        if (mat->anisotropyRotationDeg != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->anisotropyRotationDeg, prev, edited, undoStack,
                                       "Edit Material Anisotropy Angle");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Tangent-plane rotation of anisotropic brush direction");
                    }
                }

                {
                    const float prev = mat->clearcoat;
                    bool edited = ImGui::SliderFloat("Clearcoat", &mat->clearcoat, 0.0f, 1.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->clearcoat = sanitizeClampedFloat(mat->clearcoat, prev, 0.0f, 1.0f);
                        if (mat->clearcoat != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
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
                    bool edited =
                        ImGui::SliderFloat("Clearcoat Roughness", &mat->clearcoatRoughness, 0.01f,
                                           1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->clearcoatRoughness =
                            sanitizeClampedFloat(mat->clearcoatRoughness, prev, 0.01f, 1.0f);
                        if (mat->clearcoatRoughness != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->clearcoatRoughness, prev, edited, undoStack,
                                       "Edit Clearcoat Roughness");
                }

                {
                    mutated |= editColorField(
                        "Glass Volume Color", mat->volumeAttenuationColor, ImGuiColorEditFlags_None,
                        1.0f, m_activeEditSnapshot, m_activeEditIsColorPicker,
                        [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                            trackLazyFieldUndo(scene, field, prev, edited, undoStack,
                                               "Edit Glass Volume Color");
                        });
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Beer-Lambert internal tint color for transmissive glass");
                    }
                }

                {
                    const float prev = mat->volumeAttenuationDistance;
                    bool edited = ImGui::DragFloat("Absorption Distance",
                                                   &mat->volumeAttenuationDistance, 0.05f, 0.0f,
                                                   50.0f, "%.2f m", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->volumeAttenuationDistance =
                            sanitizeClampedFloat(mat->volumeAttenuationDistance, prev, 0.0f, 50.0f);
                        if (mat->volumeAttenuationDistance != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->volumeAttenuationDistance, prev, edited,
                                       undoStack, "Edit Absorption Distance");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "0 = clear; > 0 = Beer-Lambert tinted absorption distance in meters");
                    }
                }

                {
                    const float prev = mat->dispersion;
                    bool edited = ImGui::SliderFloat("Dispersion (20/Vd)", &mat->dispersion, 0.0f,
                                                     3.0f, "%.3f", ImGuiSliderFlags_None);
                    if (edited) {
                        mat->dispersion = sanitizeClampedFloat(mat->dispersion, prev, 0.0f, 5.0f);
                        if (mat->dispersion != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->dispersion, prev, edited, undoStack,
                                       "Edit Material Dispersion");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "glTF 2.0 KHR_materials_dispersion (20 / Abbe V_d): 0 = none, "
                            "~0.35 crown glass, ~0.55 flint, ~0.45 diamond (Ctrl+Click up to 5.0)");
                    }
                }

                {
                    const int32_t prev = mat->mediumPriority;
                    int prio = static_cast<int>(mat->mediumPriority);
                    bool edited = ImGui::DragInt("Medium Priority", &prio, 0.25f, -100, 100, "%d",
                                                 ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->mediumPriority = static_cast<int32_t>(std::clamp(prio, -100, 100));
                        if (mat->mediumPriority != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->mediumPriority, prev, edited, undoStack,
                                       "Edit Medium Priority");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Nested dielectric overlap priority [-100..100]: higher value wins "
                            "where transmissive volumes overlap");
                    }
                }

                ImGui::TreePop();
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Sheen (Cloth/Velvet)", ImGuiTreeNodeFlags_SpanAvailWidth)) {
                {
                    mutated |=
                        editColorField("Sheen Color", mat->sheenColor, ImGuiColorEditFlags_None,
                                       1.0f, m_activeEditSnapshot, m_activeEditIsColorPicker,
                                       [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                                           trackLazyFieldUndo(scene, field, prev, edited, undoStack,
                                                              "Edit Sheen Color");
                                       });
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Grazing microfiber sheen color (velvet, satin, woven fabric)");
                    }
                }

                {
                    const float prev = mat->sheenRoughness;
                    bool edited = ImGui::SliderFloat("Sheen Roughness", &mat->sheenRoughness, 0.01f,
                                                     1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->sheenRoughness =
                            sanitizeClampedFloat(mat->sheenRoughness, prev, 0.01f, 1.0f);
                        if (mat->sheenRoughness != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->sheenRoughness, prev, edited, undoStack,
                                       "Edit Sheen Roughness");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Charlie microfiber sheen lobe roughness");
                    }
                }

                ImGui::TreePop();
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Thin-Film Iridescence", ImGuiTreeNodeFlags_SpanAvailWidth)) {
                {
                    const float prev = mat->iridescence;
                    bool edited = ImGui::SliderFloat("Iridescence", &mat->iridescence, 0.0f, 1.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->iridescence = sanitizeClampedFloat(mat->iridescence, prev, 0.0f, 1.0f);
                        if (mat->iridescence != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->iridescence, prev, edited, undoStack,
                                       "Edit Iridescence");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Thin-film interference blend weight (soap bubbles, oil "
                                          "slicks, coated optics)");
                    }
                }

                {
                    const float prev = mat->iridescenceIor;
                    bool edited = ImGui::SliderFloat("Film IOR", &mat->iridescenceIor, 1.0f, 3.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->iridescenceIor =
                            sanitizeClampedFloat(mat->iridescenceIor, prev, 1.0f, 3.0f);
                        if (mat->iridescenceIor != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->iridescenceIor, prev, edited, undoStack,
                                       "Edit Iridescence IOR");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Dielectric thin-film refractive index (default 1.3)");
                    }
                }

                {
                    const float prev = mat->iridescenceThicknessMin;
                    bool edited =
                        ImGui::SliderFloat("Thickness Min (nm)", &mat->iridescenceThicknessMin,
                                           0.0f, 1200.0f, "%.0f nm", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->iridescenceThicknessMin =
                            sanitizeClampedFloat(mat->iridescenceThicknessMin, prev, 0.0f, 1200.0f);
                        if (mat->iridescenceThicknessMin != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->iridescenceThicknessMin, prev, edited, undoStack,
                                       "Edit Iridescence Thickness Min");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Minimum thin-film thickness in nanometers (used with thickness map)");
                    }
                }

                {
                    const float prev = mat->iridescenceThicknessMax;
                    bool edited =
                        ImGui::SliderFloat("Thickness Max (nm)", &mat->iridescenceThicknessMax,
                                           0.0f, 1200.0f, "%.0f nm", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->iridescenceThicknessMax =
                            sanitizeClampedFloat(mat->iridescenceThicknessMax, prev, 0.0f, 1200.0f);
                        if (mat->iridescenceThicknessMax != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->iridescenceThicknessMax, prev, edited, undoStack,
                                       "Edit Iridescence Thickness Max");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Maximum thin-film thickness in nanometers (constant "
                                          "thickness when no thickness map is bound)");
                    }
                }

                ImGui::TreePop();
            }

            ImGui::Spacing();
            if (ImGui::TreeNodeEx("Subsurface Scattering (SSS)",
                                  ImGuiTreeNodeFlags_SpanAvailWidth)) {
                {
                    const float prev = mat->subsurfaceWeight;
                    bool edited =
                        ImGui::SliderFloat("Subsurface Weight", &mat->subsurfaceWeight, 0.0f, 1.0f,
                                           "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->subsurfaceWeight =
                            sanitizeClampedFloat(mat->subsurfaceWeight, prev, 0.0f, 1.0f);
                        if (mat->subsurfaceWeight != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->subsurfaceWeight, prev, edited, undoStack,
                                       "Edit Subsurface Weight");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Random-walk volumetric subsurface scattering blend weight "
                            "(0 = diffuse, 1 = full SSS: skin, wax, marble, jade)");
                    }
                }

                {
                    const glm::vec3 prev = mat->subsurfaceRadius;
                    bool edited =
                        ImGui::DragFloat3("SSS Radius (m)", glm::value_ptr(mat->subsurfaceRadius),
                                          0.01f, 0.001f, 10.0f, "%.3f", ImGuiSliderFlags_None);
                    if (edited) {
                        mat->subsurfaceRadius.x =
                            sanitizeClampedFloat(mat->subsurfaceRadius.x, prev.x, 0.001f, 100.0f);
                        mat->subsurfaceRadius.y =
                            sanitizeClampedFloat(mat->subsurfaceRadius.y, prev.y, 0.001f, 100.0f);
                        mat->subsurfaceRadius.z =
                            sanitizeClampedFloat(mat->subsurfaceRadius.z, prev.z, 0.001f, 100.0f);
                        if (mat->subsurfaceRadius != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->subsurfaceRadius, prev, edited, undoStack,
                                       "Edit SSS Radius");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("Per-channel RGB mean free path in meters [0.001..100.0] "
                                          "(drag 0.001..10.0, Ctrl+Click for larger values)");
                    }
                }

                {
                    const float prev = mat->subsurfaceAnisotropy;
                    bool edited =
                        ImGui::SliderFloat("SSS Anisotropy", &mat->subsurfaceAnisotropy, -0.9f,
                                           0.9f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->subsurfaceAnisotropy =
                            sanitizeClampedFloat(mat->subsurfaceAnisotropy, prev, -0.9f, 0.9f);
                        if (mat->subsurfaceAnisotropy != prev) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
                    }
                    trackLazyFieldUndo(scene, mat->subsurfaceAnisotropy, prev, edited, undoStack,
                                       "Edit SSS Anisotropy");
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip(
                            "Henyey-Greenstein phase function g: < 0 back-scatter, 0 isotropic, "
                            "> 0 forward-scatter");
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
                        if (btnX > rowStartX + labelWidth + 6.0f * uiScale) {
                            ImGui::SameLine(btnX);
                        } else {
                            ImGui::SameLine();
                        }

                        const bool canBrowse = (outTextureBrowse != nullptr);
                        ImGui::BeginDisabled(!canBrowse);
                        if (ImGui::SmallButton("Browse...")) {
                            flushPendingEdit(scene, undoStack);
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
                    bool edited =
                        ImGui::DragFloat("Normal Strength", &mat->normalStrength, 0.02f, 0.0f, 2.5f,
                                         "%.2f", ImGuiSliderFlags_AlwaysClamp);
                    if (edited) {
                        mat->normalStrength =
                            sanitizeClampedFloat(mat->normalStrength, prevStrength, 0.0f, 2.5f);
                        if (mat->normalStrength != prevStrength) {
                            mutated = true;
                        } else {
                            edited = false;
                        }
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
            ImGui::PopID();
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
        const core::LightId targetLightId = light.id;
        mutated |= drawSanitizedNameField(
            "Name", light.name, "Light", m_activeEditSnapshot, m_activeEditWidgetId,
            [targetLightId](const scene::Scene& snap) -> std::string {
                const auto* orig = snap.findLight(targetLightId);
                return (orig != nullptr) ? orig->name : std::string{};
            },
            [&](std::string& field, const std::string& prev, bool edited) {
                trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Rename Light");
            });
    }

    {
        bool enabled = light.enabled;
        if (ImGui::Checkbox("Enabled", &enabled)) {
            flushPendingEdit(scene, undoStack);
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
            mutated |= editColorField("Color", light.color, ImGuiColorEditFlags_None, 1.0f,
                                      m_activeEditSnapshot, m_activeEditIsColorPicker,
                                      [&](glm::vec3& field, const glm::vec3& prev, bool edited) {
                                          trackLazyFieldUndo(scene, field, prev, edited, undoStack,
                                                             "Edit Light Color");
                                      });
        }

        {
            const float prev = light.intensity;
            bool edited = ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 100.0f,
                                           "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                light.intensity = sanitizeClampedFloat(light.intensity, prev, 0.0f, 100.0f);
                if (light.intensity != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, light.intensity, prev, edited, undoStack,
                               "Edit Light Intensity");
        }

        switch (light.type) {
        case scene::LightType::Point: {
            const float prev = light.radius;
            bool edited = ImGui::DragFloat("Emitter Radius (m)", &light.radius, 0.01f, 0.0f, 5.0f,
                                           "%.3f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                light.radius = sanitizeClampedFloat(light.radius, prev, 0.0f, 5.0f);
                if (light.radius != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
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
            bool edited = ImGui::DragFloat("Sun Angle (deg)", &light.angularRadiusDeg, 0.02f, 0.0f,
                                           15.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                light.angularRadiusDeg =
                    sanitizeClampedFloat(light.angularRadiusDeg, prev, 0.0f, 15.0f);
                if (light.angularRadiusDeg != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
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
                bool edited = ImGui::DragFloat("Width (m)", &light.width, 0.05f, 0.05f, 50.0f,
                                               "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    light.width = sanitizeClampedFloat(light.width, prev, 0.05f, 50.0f);
                    if (light.width != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
                }
                trackLazyFieldUndo(scene, light.width, prev, edited, undoStack,
                                   "Edit Area Light Width");
            }
            {
                const float prev = light.height;
                bool edited = ImGui::DragFloat("Height (m)", &light.height, 0.05f, 0.05f, 50.0f,
                                               "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (edited) {
                    light.height = sanitizeClampedFloat(light.height, prev, 0.05f, 50.0f);
                    if (light.height != prev) {
                        mutated = true;
                    } else {
                        edited = false;
                    }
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

    const char* headerName =
        scene.renderCameraName().empty() ? "Render Camera" : scene.renderCameraName().c_str();
    ImGui::TextUnformatted(headerName);
    ImGui::Separator();

    {
        mutated |= drawSanitizedNameField(
            "Name", scene.renderCameraName(), "Render Camera", m_activeEditSnapshot,
            m_activeEditWidgetId,
            [](const scene::Scene& snap) -> std::string { return snap.renderCameraName(); },
            [&](std::string& field, const std::string& prev, bool edited) {
                trackLazyFieldUndo(scene, field, prev, edited, undoStack, "Rename Camera");
            });
    }

    {
        const glm::vec3 prev = cam.position;
        bool edited =
            ImGui::DragFloat3("Position", glm::value_ptr(cam.position), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            sanitizeFiniteVec3(cam.position, prev);
            if (cam.position != prev) {
                mutated = true;
            } else {
                edited = false;
            }
        }
        trackLazyFieldUndo(scene, cam.position, prev, edited, undoStack, "Move Render Camera");
    }

    {
        const glm::vec3 prev = cam.target;
        bool edited =
            ImGui::DragFloat3("Target", glm::value_ptr(cam.target), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            sanitizeFiniteVec3(cam.target, prev);
            if (cam.target != prev) {
                mutated = true;
            } else {
                edited = false;
            }
        }
        trackLazyFieldUndo(scene, cam.target, prev, edited, undoStack, "Aim Render Camera");
    }

    {
        const char* currentProj = (cam.projection == scene::ProjectionType::Orthographic)
                                      ? "Orthographic"
                                      : "Perspective";
        if (ImGui::BeginCombo("Projection", currentProj)) {
            const bool isPersp = (cam.projection == scene::ProjectionType::Perspective);
            if (ImGui::Selectable("Perspective", isPersp)) {
                if (!isPersp) {
                    flushPendingEdit(scene, undoStack);
                    undoStack.pushUndoState(scene, "Change Camera Projection");
                    cam.projection = scene::ProjectionType::Perspective;
                    mutated = true;
                }
            }
            if (isPersp) {
                ImGui::SetItemDefaultFocus();
            }

            const bool isOrtho = (cam.projection == scene::ProjectionType::Orthographic);
            if (ImGui::Selectable("Orthographic", isOrtho)) {
                if (!isOrtho) {
                    flushPendingEdit(scene, undoStack);
                    undoStack.pushUndoState(scene, "Change Camera Projection");
                    cam.projection = scene::ProjectionType::Orthographic;
                    mutated = true;
                }
            }
            if (isOrtho) {
                ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    if (cam.projection == scene::ProjectionType::Orthographic) {
        {
            const float prev = cam.orthoHalfHeight;
            bool edited = ImGui::DragFloat("Ortho Half-Height", &cam.orthoHalfHeight, 0.05f, 0.01f,
                                           5000.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                cam.orthoHalfHeight =
                    sanitizeClampedFloat(cam.orthoHalfHeight, prev, 0.01f, 5000.0f);
                if (cam.orthoHalfHeight != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.orthoHalfHeight, prev, edited, undoStack,
                               "Edit Camera Ortho Half-Height");
        }

        {
            const float prev = cam.orthoNear;
            const float safeOrthoFar =
                sanitizeClampedFloat(cam.orthoFar, 500.0f, -9999.9f, 10000.0f);
            const float maxOrthoNear = std::clamp(safeOrthoFar - 0.1f, -10000.0f, 9999.0f);
            bool edited = ImGui::DragFloat("Ortho Near", &cam.orthoNear, 1.0f, -10000.0f,
                                           maxOrthoNear, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                cam.orthoNear = sanitizeClampedFloat(cam.orthoNear, prev, -10000.0f, maxOrthoNear);
                if (cam.orthoNear != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.orthoNear, prev, edited, undoStack,
                               "Edit Camera Ortho Near");
        }

        {
            const float prev = cam.orthoFar;
            const float safeOrthoNear =
                sanitizeClampedFloat(cam.orthoNear, -500.0f, -10000.0f, 9999.0f);
            const float minOrthoFar = safeOrthoNear + 0.1f;
            bool edited = ImGui::DragFloat("Ortho Far", &cam.orthoFar, 1.0f, minOrthoFar, 10000.0f,
                                           "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                if (cam.orthoNear != safeOrthoNear) {
                    cam.orthoNear = safeOrthoNear;
                }
                cam.orthoFar = sanitizeClampedFloat(cam.orthoFar, prev, minOrthoFar, 10000.0f);
                if (cam.orthoFar != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.orthoFar, prev, edited, undoStack,
                               "Edit Camera Ortho Far");
        }
    } else {
        {
            const float prev = cam.fovYDeg;
            bool edited = ImGui::SliderFloat("FOV Y (deg)", &cam.fovYDeg, 15.0f, 120.0f, "%.1f",
                                             ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                cam.fovYDeg = sanitizeClampedFloat(cam.fovYDeg, prev, 15.0f, 120.0f);
                if (cam.fovYDeg != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.fovYDeg, prev, edited, undoStack, "Edit Camera FOV");
        }

        {
            const float prev = cam.nearPlane;
            const float safeFar = sanitizeClampedFloat(cam.farPlane, 500.0f, 0.101f, 10000.0f);
            const float maxNear = std::clamp(safeFar - 0.1f, 0.001f, 9999.0f);
            bool edited = ImGui::DragFloat("Near Plane", &cam.nearPlane, 0.01f, 0.001f, maxNear,
                                           "%.3f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                cam.nearPlane = sanitizeClampedFloat(cam.nearPlane, prev, 0.001f, maxNear);
                if (cam.nearPlane != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.nearPlane, prev, edited, undoStack,
                               "Edit Camera Near Plane");
        }

        {
            const float prev = cam.farPlane;
            const float safeNear = sanitizeClampedFloat(cam.nearPlane, 0.05f, 0.001f, 9999.0f);
            const float minFar = safeNear + 0.1f; // Guaranteed <= 9999.1f < 10000.0f (C7-007)
            bool edited = ImGui::DragFloat("Far Plane", &cam.farPlane, 1.0f, minFar, 10000.0f,
                                           "%.1f", ImGuiSliderFlags_AlwaysClamp);
            if (edited) {
                if (cam.nearPlane != safeNear) {
                    cam.nearPlane = safeNear;
                }
                cam.farPlane = sanitizeClampedFloat(cam.farPlane, prev, minFar, 10000.0f);
                if (cam.farPlane != prev) {
                    mutated = true;
                } else {
                    edited = false;
                }
            }
            trackLazyFieldUndo(scene, cam.farPlane, prev, edited, undoStack,
                               "Edit Camera Far Plane");
        }
    }

    ImGui::Spacing();
    if (ImGui::Button("Look at Origin")) {
        flushPendingEdit(scene, undoStack);
        undoStack.pushUndoState(scene, "Camera Look at Origin");
        cam.target = glm::vec3{0.0f};
        mutated = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Look at Selected")) {
        flushPendingEdit(scene, undoStack);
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
    uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
    const bool activated = ImGui::IsItemActivated();
    const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool deactivated = ImGui::IsItemDeactivated();

    if (widgetId == 0u && (activated || editedThisFrame || deactivatedAfterEdit || deactivated)) {
        widgetId = static_cast<uint32_t>(ImGui::GetID(safeLabel));
        if (widgetId == 0u) {
            widgetId = 1u;
        }
    }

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
        const scene::Scene preScene = capturePreEditScene();
        if (m_activeEditSnapshot.has_value() && m_activeEditWidgetId != widgetId) {
            flushPendingEdit(preScene, undoStack);
        }
        if (!m_activeEditSnapshot.has_value()) {
            m_activeEditSnapshot = preScene;
        }
        m_activeEditLabel = safeLabel;
        m_activeEditWidgetId = widgetId;
        m_activeEditIsColorPicker = false;
    } else if (editedThisFrame) {
        if (!m_activeEditSnapshot.has_value()) {
            m_activeEditSnapshot = capturePreEditScene();
            m_activeEditLabel = safeLabel;
            m_activeEditWidgetId = widgetId;
            m_activeEditIsColorPicker = false;
        } else if (m_activeEditWidgetId != widgetId && !deactivatedAfterEdit && !deactivated) {
            const scene::Scene preScene = capturePreEditScene();
            flushPendingEdit(preScene, undoStack);
            m_activeEditSnapshot = preScene;
            m_activeEditLabel = safeLabel;
            m_activeEditWidgetId = widgetId;
            m_activeEditIsColorPicker = false;
        }
    }

    if (deactivatedAfterEdit) {
        if (m_activeEditSnapshot.has_value() && m_activeEditWidgetId == widgetId) {
            flushPendingEdit(scene, undoStack);
        } else if (!m_activeEditSnapshot.has_value() && editedThisFrame) {
            undoStack.pushUndoState(capturePreEditScene(), safeLabel);
        }
    } else if (deactivated) {
        if (m_activeEditSnapshot.has_value() && m_activeEditWidgetId == widgetId) {
            if (*m_activeEditSnapshot == scene) {
                m_activeEditSnapshot.reset();
                m_activeEditLabel.clear();
                m_activeEditWidgetId = 0;
                m_activeEditIsColorPicker = false;
            } else {
                flushPendingEdit(scene, undoStack);
            }
        }
    }
}

} // namespace rs::editor
