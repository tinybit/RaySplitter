#include "editor/hierarchy_panel.hpp"

#include "io/io_utils.hpp"
#include "scene/light.hpp"
#include "scene/primitive.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <imgui.h>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;
constexpr size_t kClipperThreshold = 64u;

[[nodiscard]] float currentUiScale() noexcept {
    return std::max(ImGui::GetFontSize() / 15.0f, 1.0f);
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
    std::unordered_set<std::string> existingGroups;
    for (const auto& obj : scene.objects()) {
        if (!obj.groupName.empty()) {
            existingGroups.insert(obj.groupName);
        }
    }

    std::string candidate = baseGroupName + " Copy";
    if (!existingGroups.contains(candidate)) {
        return candidate;
    }

    uint32_t suffix = 2u;
    do {
        candidate = baseGroupName + " Copy " + std::to_string(suffix);
        ++suffix;
    } while (existingGroups.contains(candidate));
    return candidate;
}

/// Ensures renaming `oldGroupName` to `desiredName` never silently merges into an unrelated
/// existing group by appending `" (2)"`, `" (3)"`, etc. when another group already uses the name.
[[nodiscard]] std::string makeUniqueGroupRename(const scene::Scene& scene,
                                                const std::string& oldGroupName,
                                                const std::string& desiredName) {
    std::unordered_set<std::string> otherGroups;
    for (const auto& obj : scene.objects()) {
        if (!obj.groupName.empty() && obj.groupName != oldGroupName) {
            otherGroups.insert(obj.groupName);
        }
    }
    if (!otherGroups.contains(desiredName)) {
        return desiredName;
    }

    uint32_t suffix = 2u;
    std::string candidate;
    do {
        candidate = desiredName + " (" + std::to_string(suffix) + ")";
        ++suffix;
    } while (otherGroups.contains(candidate));
    return candidate;
}

bool duplicateObjectSet(scene::Scene& scene, const std::vector<core::ObjectId>& targetIds,
                        scene::Selection& selection, scene::UndoStack& undoStack,
                        std::optional<core::ObjectId>& lastClickedObjectId) {
    std::unordered_set<uint64_t> targetSet;
    targetSet.reserve(targetIds.size());
    for (const core::ObjectId oid : targetIds) {
        if (oid.valid()) {
            targetSet.insert(oid.value);
        }
    }

    // Preserve scene order and deduplicate so duplicated assemblies keep exact part ordering.
    std::vector<core::ObjectId> orderedIds;
    orderedIds.reserve(targetSet.size());
    std::string commonGroup;
    bool allSameNonEmptyGroup = true;
    for (const auto& obj : scene.objects()) {
        if (targetSet.contains(obj.id.value)) {
            orderedIds.push_back(obj.id);
            if (obj.groupName.empty()) {
                allSameNonEmptyGroup = false;
            } else if (commonGroup.empty()) {
                commonGroup = obj.groupName;
            } else if (obj.groupName != commonGroup) {
                allSameNonEmptyGroup = false;
            }
        }
    }
    if (orderedIds.empty()) {
        return false;
    }

    // If duplicating every member of a single non-empty group, assign a new "<Group> Copy" group
    // name so the duplicate appears as its own collapsible group; otherwise preserve groupName.
    std::string copyGroupName;
    if (allSameNonEmptyGroup && !commonGroup.empty()) {
        size_t totalInGroup = 0;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == commonGroup) {
                ++totalInGroup;
            }
        }
        if (totalInGroup == orderedIds.size()) {
            copyGroupName = makeUniqueGroupCopyName(scene, commonGroup);
        }
    }

    scene::Scene before = scene;
    std::vector<core::ObjectId> newIds;
    newIds.reserve(orderedIds.size());
    for (const core::ObjectId oid : orderedIds) {
        const core::ObjectId newId = scene.duplicateObject(oid);
        if (newId.valid()) {
            if (!copyGroupName.empty()) {
                if (!scene.objects().empty() && scene.objects().back().id == newId) {
                    scene.objects().back().groupName = copyGroupName;
                } else if (auto* dup = scene.findObject(newId)) {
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
    std::vector<size_t> memberIndices; // Indices into scene.objects() (stable during draw loop)
    size_t visibleCount = 0;
    size_t selectedCount = 0;
    size_t meshCount = 0;
    int renamedMemberLocalIdx = -1;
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
    switch (type) {
    case scene::LightType::Directional:
        t.position = glm::vec3{0.0f, 4.0f, 0.0f};
        t.rotationDeg = glm::vec3{-45.0f, 35.0f, 0.0f};
        break;
    case scene::LightType::Area:
        t.position = glm::vec3{0.0f, 4.2f, 1.5f};
        t.rotationDeg = glm::vec3{20.0f, 0.0f, 0.0f};
        break;
    case scene::LightType::Point:
        t.position = glm::vec3{0.0f, 3.0f, 0.0f};
        break;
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
                             float uiScale, bool dangerHover = false) {
    const ImVec2 buttonSize(std::round(28.0f * uiScale),
                            std::max(ImGui::GetFrameHeight(), std::round(24.0f * uiScale)));
    if (dangerHover && enabled) {
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.68f, 0.18f, 0.20f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.56f, 0.14f, 0.16f, 1.0f));
    }

    const bool clicked = ImGui::Button(id, buttonSize);

    if (dangerHover && enabled) {
        ImGui::PopStyleColor(2);
    }

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    const float cx = std::floor((bMin.x + bMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;
    const float s = uiScale;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImU32 col = enabled ? IM_COL32(228, 233, 240, 245) : IM_COL32(130, 136, 146, 130);

    switch (icon) {
    case HierarchyIcon::Add:
        // Crisp centered '+' glyph
        dl->AddLine(ImVec2(cx - 5.0f * s, cy), ImVec2(cx + 5.0f * s, cy), col, 1.6f * s);
        dl->AddLine(ImVec2(cx, cy - 5.0f * s), ImVec2(cx, cy + 5.0f * s), col, 1.6f * s);
        break;

    case HierarchyIcon::ImportModel: {
        // Crisp downward arrow into an open tray (standard Import 3D Asset glyph)
        dl->AddLine(ImVec2(cx, cy - 5.5f * s), ImVec2(cx, cy + 1.8f * s), col, 1.5f * s);
        dl->AddLine(ImVec2(cx - 3.2f * s, cy - 1.2f * s), ImVec2(cx, cy + 2.0f * s), col, 1.5f * s);
        dl->AddLine(ImVec2(cx + 3.2f * s, cy - 1.2f * s), ImVec2(cx, cy + 2.0f * s), col, 1.5f * s);
        dl->AddLine(ImVec2(cx - 5.5f * s, cy + 2.0f * s), ImVec2(cx - 5.5f * s, cy + 5.2f * s), col,
                    1.4f * s);
        dl->AddLine(ImVec2(cx - 5.5f * s, cy + 5.2f * s), ImVec2(cx + 5.5f * s, cy + 5.2f * s), col,
                    1.4f * s);
        dl->AddLine(ImVec2(cx + 5.5f * s, cy + 5.2f * s), ImVec2(cx + 5.5f * s, cy + 2.0f * s), col,
                    1.4f * s);
        break;
    }

    case HierarchyIcon::Duplicate: {
        // Two overlapping crisp rounded squares
        dl->AddRect(ImVec2(cx - 5.0f * s, cy - 5.0f * s), ImVec2(cx + 1.5f * s, cy + 1.5f * s), col,
                    1.0f * s, 0, 1.3f * s);
        dl->AddRectFilled(ImVec2(cx - 1.5f * s, cy - 1.5f * s),
                          ImVec2(cx + 5.0f * s, cy + 5.0f * s), IM_COL32(34, 37, 43, 220),
                          1.0f * s);
        dl->AddRect(ImVec2(cx - 1.5f * s, cy - 1.5f * s), ImVec2(cx + 5.0f * s, cy + 5.0f * s), col,
                    1.0f * s, 0, 1.3f * s);
        break;
    }

    case HierarchyIcon::Delete: {
        // Clean minimalist trash can (lid + handle + body + 2 inner ribs)
        dl->AddLine(ImVec2(cx - 5.5f * s, cy - 3.5f * s), ImVec2(cx + 5.5f * s, cy - 3.5f * s), col,
                    1.3f * s);
        dl->AddRect(ImVec2(cx - 2.2f * s, cy - 5.6f * s), ImVec2(cx + 2.2f * s, cy - 3.5f * s), col,
                    0.5f * s, 0, 1.2f * s);
        dl->AddRect(ImVec2(cx - 4.0f * s, cy - 3.5f * s), ImVec2(cx + 4.0f * s, cy + 5.5f * s), col,
                    1.0f * s, 0, 1.3f * s);
        dl->AddLine(ImVec2(cx - 1.5f * s, cy - 1.2f * s), ImVec2(cx - 1.5f * s, cy + 3.4f * s), col,
                    1.1f * s);
        dl->AddLine(ImVec2(cx + 1.5f * s, cy - 1.2f * s), ImVec2(cx + 1.5f * s, cy + 3.4f * s), col,
                    1.1f * s);
        break;
    }
    }

    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

/// Photoshop / Blender Outliner-style eye visibility toggle (open eye vs crossed-out eye).
bool drawEyeVisibilityButton(const char* id, bool visible, float rowHeight, float uiScale,
                             const char* tooltip) {
    const float s = uiScale;
    const float eyeBtnW = std::round(20.0f * s);
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(eyeBtnW, rowHeight));
    const bool hovered = ImGui::IsItemHovered();

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    const float cx = std::floor((bMin.x + bMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hovered) {
        dl->AddRectFilled(bMin, bMax, IM_COL32(255, 255, 255, 22), 3.0f * s);
    }

    const ImVec2 leftPt(cx - 6.2f * s, cy);
    const ImVec2 rightPt(cx + 6.2f * s, cy);
    const ImVec2 topCtrl(cx, cy - 5.4f * s);
    const ImVec2 botCtrl(cx, cy + 5.4f * s);

    if (visible) {
        const ImU32 col = hovered ? IM_COL32(248, 251, 255, 255) : IM_COL32(204, 212, 226, 232);
        dl->AddBezierQuadratic(leftPt, topCtrl, rightPt, col, 1.25f * s, 12);
        dl->AddBezierQuadratic(leftPt, botCtrl, rightPt, col, 1.25f * s, 12);
        dl->AddCircleFilled(ImVec2(cx, cy), 2.15f * s, col, 12);
    } else {
        const ImU32 dimEye = hovered ? IM_COL32(142, 150, 166, 210) : IM_COL32(94, 100, 114, 170);
        const ImU32 slashCol =
            hovered ? IM_COL32(214, 220, 232, 240) : IM_COL32(148, 156, 172, 215);
        dl->AddBezierQuadratic(leftPt, topCtrl, rightPt, dimEye, 1.15f * s, 12);
        dl->AddBezierQuadratic(leftPt, botCtrl, rightPt, dimEye, 1.15f * s, 12);
        dl->AddCircle(ImVec2(cx, cy), 1.85f * s, dimEye, 10, 1.0f * s);
        // Subtle dark cutout parallel to slash so the crossed-out eye reads cleanly at any DPI.
        dl->AddLine(ImVec2(cx - 5.2f * s, cy - 3.6f * s), ImVec2(cx + 5.2f * s, cy + 5.0f * s),
                    IM_COL32(24, 27, 32, 215), 2.1f * s);
        dl->AddLine(ImVec2(cx - 5.2f * s, cy - 4.4f * s), ImVec2(cx + 5.2f * s, cy + 4.2f * s),
                    slashCol, 1.35f * s);
    }

    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

enum class EntityGlyph {
    Camera,
    GroupFolder,
    Sphere,
    Box,
    Cylinder,
    Cone,
    Plane,
    Mesh,
    PointLight,
    DirectionalLight,
    AreaLight,
};

[[nodiscard]] EntityGlyph glyphForPrimitive(scene::PrimitiveType type) noexcept {
    switch (type) {
    case scene::PrimitiveType::Sphere:
        return EntityGlyph::Sphere;
    case scene::PrimitiveType::Box:
        return EntityGlyph::Box;
    case scene::PrimitiveType::Cylinder:
        return EntityGlyph::Cylinder;
    case scene::PrimitiveType::Cone:
        return EntityGlyph::Cone;
    case scene::PrimitiveType::Plane:
        return EntityGlyph::Plane;
    case scene::PrimitiveType::Mesh:
        return EntityGlyph::Mesh;
    }
    return EntityGlyph::Sphere;
}

[[nodiscard]] EntityGlyph glyphForLight(scene::LightType type) noexcept {
    switch (type) {
    case scene::LightType::Point:
        return EntityGlyph::PointLight;
    case scene::LightType::Directional:
        return EntityGlyph::DirectionalLight;
    case scene::LightType::Area:
        return EntityGlyph::AreaLight;
    }
    return EntityGlyph::PointLight;
}

[[nodiscard]] ImU32 applyDimAlpha(ImU32 rgba, bool dimmed) noexcept {
    if (!dimmed) {
        return rgba;
    }
    const ImU32 r = (rgba >> IM_COL32_R_SHIFT) & 0xFFu;
    const ImU32 g = (rgba >> IM_COL32_G_SHIFT) & 0xFFu;
    const ImU32 b = (rgba >> IM_COL32_B_SHIFT) & 0xFFu;
    const ImU32 a = ((rgba >> IM_COL32_A_SHIFT) & 0xFFu) * 42u / 100u;
    return IM_COL32(r, g, b, a);
}

void drawEllipse(ImDrawList* dl, float cx, float cy, float rx, float ry, ImU32 col, float thickness,
                 float startAngle = 0.0f, float endAngle = 2.0f * kPi, int segments = 16) {
    std::array<ImVec2, 24> pts{};
    const int clampedSegs = std::clamp(segments, 4, static_cast<int>(pts.size()) - 1);
    for (int i = 0; i <= clampedSegs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(clampedSegs);
        const float a = startAngle + (endAngle - startAngle) * t;
        pts[static_cast<size_t>(i)] = ImVec2(cx + std::cos(a) * rx, cy + std::sin(a) * ry);
    }
    dl->AddPolyline(pts.data(), clampedSegs + 1, col, ImDrawFlags_None, thickness);
}

/// Draws a crisp HiDPI-scaled pixel-snapped vector type glyph centered at `(centerX, centerY)`.
void drawEntityTypeIcon(ImDrawList* dl, float centerX, float centerY, EntityGlyph glyph,
                        bool dimmed, float uiScale) {
    const float cx = std::floor(centerX) + 0.5f;
    const float cy = std::floor(centerY) + 0.5f;
    const float s = uiScale;

    switch (glyph) {
    case EntityGlyph::Camera: {
        const ImU32 col = applyDimAlpha(IM_COL32(246, 204, 88, 245), dimmed);
        dl->AddRect(ImVec2(cx - 6.0f * s, cy - 3.6f * s), ImVec2(cx + 1.4f * s, cy + 3.6f * s), col,
                    1.2f * s, 0, 1.25f * s);
        const ImVec2 hood[4] = {
            {cx + 1.6f * s, cy - 1.5f * s},
            {cx + 6.0f * s, cy - 3.6f * s},
            {cx + 6.0f * s, cy + 3.6f * s},
            {cx + 1.6f * s, cy + 1.5f * s},
        };
        dl->AddPolyline(hood, 4, col, ImDrawFlags_Closed, 1.2f * s);
        break;
    }

    case EntityGlyph::GroupFolder: {
        const ImU32 col = applyDimAlpha(IM_COL32(126, 186, 252, 242), dimmed);
        const ImVec2 folder[6] = {
            {cx - 6.0f * s, cy - 4.4f * s}, {cx - 1.6f * s, cy - 4.4f * s},
            {cx - 0.2f * s, cy - 2.6f * s}, {cx + 6.0f * s, cy - 2.6f * s},
            {cx + 6.0f * s, cy + 4.4f * s}, {cx - 6.0f * s, cy + 4.4f * s},
        };
        dl->AddPolyline(folder, 6, col, ImDrawFlags_Closed, 1.2f * s);
        break;
    }

    case EntityGlyph::Sphere: {
        const ImU32 col = applyDimAlpha(IM_COL32(116, 204, 248, 242), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(116, 204, 248, 155), dimmed);
        dl->AddCircle(ImVec2(cx, cy), 5.4f * s, col, 18, 1.25f * s);
        drawEllipse(dl, cx, cy, 5.2f * s, 2.0f * s, inner, 1.0f * s, 0.0f, kPi, 12);
        drawEllipse(dl, cx, cy, 2.1f * s, 5.2f * s, inner, 1.0f * s, -0.5f * kPi, 0.5f * kPi, 12);
        break;
    }

    case EntityGlyph::Box: {
        const ImU32 col = applyDimAlpha(IM_COL32(138, 178, 254, 242), dimmed);
        const ImVec2 top(cx, cy - 5.6f * s);
        const ImVec2 rt(cx + 5.0f * s, cy - 2.7f * s);
        const ImVec2 rb(cx + 5.0f * s, cy + 2.7f * s);
        const ImVec2 bot(cx, cy + 5.6f * s);
        const ImVec2 lb(cx - 5.0f * s, cy + 2.7f * s);
        const ImVec2 lt(cx - 5.0f * s, cy - 2.7f * s);
        const ImVec2 mid(cx, cy + 0.1f * s);
        const ImVec2 hex[6] = {top, rt, rb, bot, lb, lt};
        dl->AddPolyline(hex, 6, col, ImDrawFlags_Closed, 1.2f * s);
        dl->AddLine(lt, mid, col, 1.1f * s);
        dl->AddLine(rt, mid, col, 1.1f * s);
        dl->AddLine(mid, bot, col, 1.1f * s);
        break;
    }

    case EntityGlyph::Cylinder: {
        const ImU32 col = applyDimAlpha(IM_COL32(132, 218, 170, 242), dimmed);
        drawEllipse(dl, cx, cy - 3.6f * s, 4.4f * s, 1.8f * s, col, 1.2f * s, 0.0f, 2.0f * kPi, 16);
        dl->AddLine(ImVec2(cx - 4.4f * s, cy - 3.6f * s), ImVec2(cx - 4.4f * s, cy + 3.6f * s), col,
                    1.2f * s);
        dl->AddLine(ImVec2(cx + 4.4f * s, cy - 3.6f * s), ImVec2(cx + 4.4f * s, cy + 3.6f * s), col,
                    1.2f * s);
        drawEllipse(dl, cx, cy + 3.6f * s, 4.4f * s, 1.8f * s, col, 1.2f * s, 0.0f, kPi, 12);
        break;
    }

    case EntityGlyph::Cone: {
        const ImU32 col = applyDimAlpha(IM_COL32(242, 202, 108, 242), dimmed);
        const ImVec2 apex(cx, cy - 5.4f * s);
        const ImVec2 baseL(cx - 4.8f * s, cy + 3.4f * s);
        const ImVec2 baseR(cx + 4.8f * s, cy + 3.4f * s);
        dl->AddLine(apex, baseL, col, 1.25f * s);
        dl->AddLine(apex, baseR, col, 1.25f * s);
        drawEllipse(dl, cx, cy + 3.4f * s, 4.8f * s, 1.7f * s, col, 1.2f * s, 0.0f, kPi, 12);
        break;
    }

    case EntityGlyph::Plane: {
        const ImU32 col = applyDimAlpha(IM_COL32(174, 190, 212, 240), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(174, 190, 212, 165), dimmed);
        const ImVec2 tl(cx - 3.6f * s, cy - 3.6f * s);
        const ImVec2 tr(cx + 3.6f * s, cy - 3.6f * s);
        const ImVec2 br(cx + 6.0f * s, cy + 3.8f * s);
        const ImVec2 bl(cx - 6.0f * s, cy + 3.8f * s);
        const ImVec2 quad[4] = {tl, tr, br, bl};
        dl->AddPolyline(quad, 4, col, ImDrawFlags_Closed, 1.2f * s);
        dl->AddLine(ImVec2(cx, cy - 3.6f * s), ImVec2(cx, cy + 3.8f * s), inner, 1.0f * s);
        dl->AddLine(ImVec2(cx - 4.8f * s, cy + 0.1f * s), ImVec2(cx + 4.8f * s, cy + 0.1f * s),
                    inner, 1.0f * s);
        break;
    }

    case EntityGlyph::Mesh: {
        // Crisp triangulated 3D diamond / icosahedron glyph
        const ImU32 col = applyDimAlpha(IM_COL32(190, 154, 252, 245), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(190, 154, 252, 175), dimmed);
        const ImVec2 top(cx, cy - 5.6f * s);
        const ImVec2 right(cx + 5.2f * s, cy);
        const ImVec2 bot(cx, cy + 5.6f * s);
        const ImVec2 left(cx - 5.2f * s, cy);
        const ImVec2 midL(cx - 1.8f * s, cy - 0.5f * s);
        const ImVec2 midR(cx + 1.8f * s, cy + 0.5f * s);
        const ImVec2 diamond[4] = {top, right, bot, left};
        dl->AddPolyline(diamond, 4, col, ImDrawFlags_Closed, 1.2f * s);
        dl->AddLine(left, midL, inner, 1.0f * s);
        dl->AddLine(midL, midR, inner, 1.0f * s);
        dl->AddLine(midR, right, inner, 1.0f * s);
        dl->AddLine(top, midL, inner, 1.0f * s);
        dl->AddLine(top, midR, inner, 1.0f * s);
        dl->AddLine(bot, midL, inner, 1.0f * s);
        dl->AddLine(bot, midR, inner, 1.0f * s);
        break;
    }

    case EntityGlyph::PointLight: {
        // Glowing central point bulb + 8 crisp radial rays
        const ImU32 col = applyDimAlpha(IM_COL32(252, 206, 84, 248), dimmed);
        dl->AddCircleFilled(ImVec2(cx, cy), 2.35f * s, col, 12);
        for (int i = 0; i < 8; ++i) {
            const float a = static_cast<float>(i) * (0.25f * kPi);
            const float ca = std::cos(a);
            const float sa = std::sin(a);
            dl->AddLine(ImVec2(cx + ca * 3.8f * s, cy + sa * 3.8f * s),
                        ImVec2(cx + ca * 5.8f * s, cy + sa * 5.8f * s), col, 1.15f * s);
        }
        break;
    }

    case EntityGlyph::DirectionalLight: {
        // Sun emitter bar on top-left + 3 parallel diagonal sun rays pointing down-right
        const ImU32 col = applyDimAlpha(IM_COL32(252, 224, 114, 248), dimmed);
        dl->AddLine(ImVec2(cx - 5.4f * s, cy - 0.6f * s), ImVec2(cx - 0.6f * s, cy - 5.4f * s), col,
                    1.4f * s);
        const float offsets[3] = {-2.2f * s, 0.2f * s, 2.6f * s};
        for (const float off : offsets) {
            const ImVec2 p0(cx - 2.6f * s + off, cy - 2.6f * s - off);
            const ImVec2 p1(cx + 2.8f * s + off, cy + 2.8f * s - off);
            dl->AddLine(p0, p1, col, 1.15f * s);
            dl->AddLine(ImVec2(p1.x - 2.1f * s, p1.y - 0.3f * s), p1, col, 1.1f * s);
            dl->AddLine(ImVec2(p1.x - 0.3f * s, p1.y - 2.1f * s), p1, col, 1.1f * s);
        }
        break;
    }

    case EntityGlyph::AreaLight: {
        // Tilted overhead studio softbox rectangle + 2 downward emission rays
        const ImU32 col = applyDimAlpha(IM_COL32(252, 214, 102, 248), dimmed);
        const ImU32 fillCol = applyDimAlpha(IM_COL32(252, 214, 102, 56), dimmed);
        const ImVec2 panel[4] = {
            {cx - 4.0f * s, cy - 5.2f * s},
            {cx + 4.0f * s, cy - 5.2f * s},
            {cx + 5.8f * s, cy - 0.8f * s},
            {cx - 5.8f * s, cy - 0.8f * s},
        };
        dl->AddQuadFilled(panel[0], panel[1], panel[2], panel[3], fillCol);
        dl->AddPolyline(panel, 4, col, ImDrawFlags_Closed, 1.25f * s);

        const ImVec2 leftStart(cx - 2.3f * s, cy + 0.8f * s);
        const ImVec2 leftEnd(cx - 2.9f * s, cy + 5.4f * s);
        dl->AddLine(leftStart, leftEnd, col, 1.15f * s);
        dl->AddLine(ImVec2(leftEnd.x - 1.5f * s, leftEnd.y - 1.7f * s), leftEnd, col, 1.1f * s);
        dl->AddLine(ImVec2(leftEnd.x + 1.5f * s, leftEnd.y - 1.5f * s), leftEnd, col, 1.1f * s);

        const ImVec2 rightStart(cx + 2.3f * s, cy + 0.8f * s);
        const ImVec2 rightEnd(cx + 2.9f * s, cy + 5.4f * s);
        dl->AddLine(rightStart, rightEnd, col, 1.15f * s);
        dl->AddLine(ImVec2(rightEnd.x - 1.5f * s, rightEnd.y - 1.5f * s), rightEnd, col, 1.1f * s);
        dl->AddLine(ImVec2(rightEnd.x + 1.5f * s, rightEnd.y - 1.7f * s), rightEnd, col, 1.1f * s);
        break;
    }
    }
}

/// Draws a clipped text label inside `[textX, rowMaxX]` so long names never overflow the panel.
void drawClippedRowText(ImDrawList* dl, float textX, float rowMinY, float rowMaxX, float rowMaxY,
                        const char* text, ImU32 color, float uiScale) {
    const float textH = ImGui::GetTextLineHeight();
    const float textY = std::floor(rowMinY + (rowMaxY - rowMinY - textH) * 0.5f);
    const float clipPad = std::round(4.0f * uiScale);
    const ImVec4 clipRect(textX, rowMinY, std::max(textX + clipPad, rowMaxX - clipPad), rowMaxY);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(textX, textY), color, text, nullptr,
                0.0f, &clipRect);
}

} // namespace

void HierarchyPanel::resetState() noexcept {
    cancelRename();
    m_lastClickedObjectId.reset();
    m_expandGroupKey.clear();
}

void HierarchyPanel::beginRename(RenameTargetKind kind, uint64_t id, const std::string& currentName,
                                 std::string groupKey) {
    m_renameKind = kind;
    m_renameId = id;
    m_renameGroupKey = std::move(groupKey);
    m_renameOriginalName = currentName;
    m_renameText = currentName;
    m_expandGroupKey.clear();
    m_renameFocusPending = true;
}

void HierarchyPanel::cancelRename() noexcept {
    m_renameKind = RenameTargetKind::None;
    m_renameId = 0;
    m_renameGroupKey.clear();
    m_renameOriginalName.clear();
    m_renameText.clear();
    m_expandGroupKey.clear();
    m_renameFocusPending = false;
}

bool HierarchyPanel::draw(scene::Scene& scene, scene::Selection& selection,
                          scene::UndoStack& undoStack, bool* outRequestImportModel) {
    bool mutated = false;

    if (!ImGui::Begin("Scene###Scene Hierarchy")) {
        ImGui::End();
        return false;
    }

    const ImGuiIO& io = ImGui::GetIO();
    const bool mac = io.ConfigMacOSXBehaviors;
    // ImGui already swaps Cmd <-> Ctrl when ConfigMacOSXBehaviors is enabled, so io.KeyCtrl is
    // Cmd on macOS and Ctrl on Windows/Linux (C6-001).
    const bool primaryMod = io.KeyCtrl;

    const float uiScale = currentUiScale();
    const float toolbarGap = std::round(5.0f * uiScale);
    const float eyeBtnW = std::round(20.0f * uiScale);
    const float eyeGap = std::round(3.0f * uiScale);
    const float iconOffsetX = std::round(10.0f * uiScale);
    const float textOffsetX = std::round(22.0f * uiScale);
    const float groupIconExtraX = std::round(5.0f * uiScale);
    const float groupLabelOffsetX = std::round(12.0f * uiScale);
    const ImVec2 renameFramePad(std::round(4.0f * uiScale), std::round(1.0f * uiScale));
    const ImVec2 groupFramePad(std::round(2.0f * uiScale), std::round(2.0f * uiScale));

    // Validate active inline rename target in case Undo/New/Open/Delete removed the entity or
    // group.
    auto validateActiveRename = [&]() {
        if (m_renameKind == RenameTargetKind::Object) {
            if (scene.findObject(core::ObjectId{m_renameId}) == nullptr) {
                cancelRename();
            }
        } else if (m_renameKind == RenameTargetKind::Light) {
            if (scene.findLight(core::LightId{m_renameId}) == nullptr) {
                cancelRename();
            }
        } else if (m_renameKind == RenameTargetKind::Group) {
            const bool groupExists = !m_renameGroupKey.empty() &&
                                     std::any_of(scene.objects().begin(), scene.objects().end(),
                                                 [&](const scene::SceneObject& obj) {
                                                     return obj.groupName == m_renameGroupKey;
                                                 });
            if (!groupExists) {
                cancelRename();
            }
        }
    };
    validateActiveRename();

    // F2 shortcut starts inline rename on the selected entity or whole selected group when focused.
    if (m_renameKind == RenameTargetKind::None && !io.WantTextInput &&
        ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
        ImGui::IsKeyPressed(ImGuiKey_F2, false)) {
        if (selection.kind == scene::SelectionKind::Object) {
            if (!selection.isMultiObject()) {
                if (const auto* obj = scene.findObject(core::ObjectId{selection.id})) {
                    beginRename(RenameTargetKind::Object, obj->id.value, obj->name);
                    if (!obj->groupName.empty()) {
                        m_expandGroupKey = obj->groupName;
                    }
                }
            } else {
                // If all selected objects belong to the same non-empty group and every member of
                // that group is selected, start inline rename on the group header (C7-033).
                const std::vector<core::ObjectId> selIds = selection.selectedObjectIds();
                std::unordered_set<uint64_t> selSet;
                selSet.reserve(selIds.size());
                for (const core::ObjectId oid : selIds) {
                    selSet.insert(oid.value);
                }

                std::string commonGroup;
                bool allSameNonEmptyGroup = !selSet.empty();
                size_t matchedSelected = 0;
                for (const auto& obj : scene.objects()) {
                    if (!selSet.contains(obj.id.value)) {
                        continue;
                    }
                    ++matchedSelected;
                    if (obj.groupName.empty()) {
                        allSameNonEmptyGroup = false;
                        break;
                    }
                    if (commonGroup.empty()) {
                        commonGroup = obj.groupName;
                    } else if (obj.groupName != commonGroup) {
                        allSameNonEmptyGroup = false;
                        break;
                    }
                }

                if (allSameNonEmptyGroup && !commonGroup.empty() &&
                    matchedSelected == selSet.size()) {
                    size_t totalInCommonGroup = 0;
                    for (const auto& obj : scene.objects()) {
                        if (obj.groupName == commonGroup) {
                            ++totalInCommonGroup;
                        }
                    }
                    if (totalInCommonGroup == matchedSelected) {
                        beginRename(RenameTargetKind::Group, 0, commonGroup, commonGroup);
                        m_expandGroupKey = commonGroup;
                    }
                }
            }
        } else if (selection.kind == scene::SelectionKind::Light) {
            if (const auto* light = scene.findLight(core::LightId{selection.id})) {
                beginRename(RenameTargetKind::Light, light->id.value, light->name);
            }
        } else if (selection.kind == scene::SelectionKind::RenderCamera) {
            const std::string& camName = scene.renderCameraName();
            beginRename(RenameTargetKind::RenderCamera, 0,
                        camName.empty() ? std::string("Render Camera") : camName);
        }
    }

    const bool canModifySelection =
        (selection.kind == scene::SelectionKind::Object && selection.selectedObjectCount() > 0u) ||
        (selection.kind == scene::SelectionKind::Light);

    // Compact studio icon toolbar (Add / Import / Duplicate / Delete)
    if (drawHierarchyIconButton("##HierarchyAdd", HierarchyIcon::Add, "Add Primitive or Light",
                                true, uiScale)) {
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
        if (ImGui::MenuItem("Area Light")) {
            undoStack.pushUndoState(scene, "Add Area Light");
            const core::LightId id = scene.addLight(
                scene::LightType::Area, {}, defaultTransformForLight(scene::LightType::Area));
            if (auto* light = scene.findLight(id)) {
                light->intensity = 8.0f;
                light->width = 2.5f;
                light->height = 2.0f;
            }
            selection = scene::Selection{scene::SelectionKind::Light, id.value};
            m_lastClickedObjectId.reset();
            mutated = true;
        }

        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, toolbarGap);
    const bool canImport = (outRequestImportModel != nullptr);
    ImGui::BeginDisabled(!canImport);
    if (drawHierarchyIconButton("##HierarchyImportModel", HierarchyIcon::ImportModel,
                                mac ? "Import 3D Model (.obj, .gltf, .glb) [Cmd+I]"
                                    : "Import 3D Model (.obj, .gltf, .glb) [Ctrl+I]",
                                canImport, uiScale)) {
        if (outRequestImportModel != nullptr) {
            *outRequestImportModel = true;
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, toolbarGap);
    ImGui::BeginDisabled(!canModifySelection);
    if (drawHierarchyIconButton("##HierarchyDuplicate", HierarchyIcon::Duplicate,
                                mac ? "Duplicate Selected (Cmd+D)" : "Duplicate Selected (Ctrl+D)",
                                canModifySelection, uiScale)) {
        if (selection.kind == scene::SelectionKind::Object) {
            mutated |= duplicateObjectSet(scene, selection.selectedObjectIds(), selection,
                                          undoStack, m_lastClickedObjectId);
        } else if (selection.kind == scene::SelectionKind::Light) {
            scene::Scene before = scene;
            const core::LightId newId = scene.duplicateLight(core::LightId{selection.id});
            if (newId.valid()) {
                undoStack.pushUndoState(std::move(before), "Duplicate Light");
                selection = scene::Selection{scene::SelectionKind::Light, newId.value};
                m_lastClickedObjectId.reset();
                mutated = true;
            }
        }
    }

    ImGui::SameLine(0.0f, toolbarGap);
    if (drawHierarchyIconButton("##HierarchyDelete", HierarchyIcon::Delete,
                                "Delete Selected (Backspace / Del)", canModifySelection, uiScale,
                                true)) {
        if (selection.kind == scene::SelectionKind::Object) {
            mutated |= deleteObjectSet(scene, selection.selectedObjectIds(), selection, undoStack,
                                       m_lastClickedObjectId);
        } else if (selection.kind == scene::SelectionKind::Light) {
            scene::Scene before = scene;
            if (scene.removeLight(core::LightId{selection.id})) {
                undoStack.pushUndoState(std::move(before), "Delete Light");
                selection.clear();
                m_lastClickedObjectId.reset();
                mutated = true;
            }
        }
    }
    ImGui::EndDisabled();

    if (mutated) {
        validateActiveRename();
    }

    ImGui::Separator();

    // Defer structural mutations requested from inline rename / context menus until after loops.
    std::vector<core::ObjectId> pendingDuplicateObjs;
    std::vector<core::ObjectId> pendingDeleteObjs;
    std::optional<core::ObjectId> pendingRemoveFromGroupObj;
    std::optional<std::string> pendingUngroupName;
    std::optional<std::string> pendingDuplicateGroup;
    std::optional<std::string> pendingDeleteGroup;
    std::optional<std::pair<std::string, std::string>> pendingRenameGroup;
    std::optional<core::LightId> pendingDuplicateLight;
    std::optional<core::LightId> pendingDeleteLight;

    const float rowH = std::max(ImGui::GetTextLineHeight() + std::round(4.0f * uiScale),
                                std::round(20.0f * uiScale));
    const float itemStepH = rowH + ImGui::GetStyle().ItemSpacing.y;
    const ImU32 textColNormal = ImGui::GetColorU32(ImGuiCol_Text);
    const ImU32 textColDimmed = ImGui::GetColorU32(ImGuiCol_TextDisabled);

    // Helper rendering a dynamically-resized inline InputText for renaming.
    // Returns true + sanitized non-empty text ONLY when the committed name changed (C7-015/C7-001).
    auto drawInlineRenameField = [&](std::string& outCommitted) -> bool {
        const bool wasPending = m_renameFocusPending;
        if (m_renameFocusPending) {
            const ImVec2 fieldPos = ImGui::GetCursorScreenPos();
            if (!ImGui::IsRectVisible(fieldPos, ImVec2(fieldPos.x + 1.0f, fieldPos.y + rowH))) {
                ImGui::SetScrollHereY(0.5f);
            }
            ImGui::SetKeyboardFocusHere();
            m_renameFocusPending = false;
        }
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, renameFramePad);
        const ImGuiInputTextCallback resizeCallback = [](ImGuiInputTextCallbackData* data) -> int {
            if (data->EventFlag == ImGuiInputTextFlags_CallbackResize && data->BufTextLen >= 0) {
                auto* str = static_cast<std::string*>(data->UserData);
                str->resize(static_cast<size_t>(data->BufTextLen));
                data->Buf = str->data();
            }
            return 0;
        };
        const bool enterPressed = ImGui::InputText(
            "##inline_rename", m_renameText.data(), m_renameText.capacity() + 1u,
            ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue |
                ImGuiInputTextFlags_CallbackResize,
            resizeCallback, &m_renameText);
        ImGui::PopStyleVar();

        const bool escPressed = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
        if (escPressed) {
            cancelRename();
            return false;
        }
        const bool deactivated = !wasPending && ImGui::IsItemDeactivated();
        if (enterPressed || deactivated) {
            std::string trimmed = trimWhitespace(m_renameText);
            if (!trimmed.empty()) {
                trimmed = trimWhitespace(io::sanitizeUtf8(trimmed));
            }
            const bool changed = !trimmed.empty() && (trimmed != m_renameOriginalName);
            cancelRename();
            if (changed) {
                outCommitted = std::move(trimmed);
                return true;
            }
            return false;
        }
        return false;
    };

    if (ImGui::BeginChild("HierarchyScrollRegion", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None)) {
        // --- Render Camera section ---
        if (m_renameFocusPending && m_renameKind == RenameTargetKind::RenderCamera) {
            ImGui::SetNextItemOpen(true);
        }
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushID("render_cam_row");
            // Align the Camera type icon cleanly with the Object/Light type icon column.
            ImGui::Dummy(ImVec2(eyeBtnW, rowH));
            ImGui::SameLine(0.0f, eyeGap);

            const bool camSelected = (selection.kind == scene::SelectionKind::RenderCamera);
            const bool renamingCam = (m_renameKind == RenameTargetKind::RenderCamera);
            const std::string camName = scene.renderCameraName().empty()
                                            ? std::string("Render Camera")
                                            : scene.renderCameraName();
            const ImVec2 rowStart = ImGui::GetCursorScreenPos();
            ImDrawList* dl = ImGui::GetWindowDrawList();

            if (renamingCam) {
                drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                   EntityGlyph::Camera, false, uiScale);
                ImGui::SetCursorScreenPos(ImVec2(rowStart.x + textOffsetX, rowStart.y));
                std::string newName;
                if (drawInlineRenameField(newName) && newName != scene.renderCameraName()) {
                    undoStack.pushUndoState(scene, "Rename Camera");
                    scene.renderCameraName() = std::move(newName);
                    mutated = true;
                }
            } else {
                const bool clicked =
                    ImGui::Selectable("##RenderCamRow", camSelected,
                                      ImGuiSelectableFlags_AllowDoubleClick, ImVec2(0.0f, rowH));
                const ImVec2 rowMax = ImGui::GetItemRectMax();
                drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                   EntityGlyph::Camera, false, uiScale);
                drawClippedRowText(dl, rowStart.x + textOffsetX, rowStart.y, rowMax.x, rowMax.y,
                                   camName.c_str(), textColNormal, uiScale);

                if (clicked) {
                    selection = scene::Selection{scene::SelectionKind::RenderCamera, 0};
                    m_lastClickedObjectId.reset();
                    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                        beginRename(RenameTargetKind::RenderCamera, 0, camName);
                    }
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("Render Camera\nDouble-click to rename");
                }
                if (ImGui::BeginPopupContextItem("CamCtx")) {
                    selection = scene::Selection{scene::SelectionKind::RenderCamera, 0};
                    m_lastClickedObjectId.reset();
                    if (ImGui::MenuItem("Rename")) {
                        beginRename(RenameTargetKind::RenderCamera, 0, camName);
                    }
                    ImGui::EndPopup();
                }
            }
            ImGui::PopID();
        }

        // --- Objects section (with collapsible group folders preserving first-appearance order)
        // ---
        char objHeader[64]{};
        std::snprintf(objHeader, sizeof(objHeader), "Objects (%zu)###ObjectsSection",
                      scene.objects().size());
        if (m_renameFocusPending &&
            (m_renameKind == RenameTargetKind::Object || m_renameKind == RenameTargetKind::Group)) {
            ImGui::SetNextItemOpen(true);
        }
        if (ImGui::CollapsingHeader(objHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            // Single O(S) selection hash set for O(1) membership checks across all rows (C7-022).
            std::unordered_set<uint64_t> selectedObjSet;
            auto syncSelectedObjSet = [&]() {
                selectedObjSet.clear();
                const std::vector<core::ObjectId> selIds = selection.selectedObjectIds();
                selectedObjSet.reserve(selIds.size());
                for (const core::ObjectId oid : selIds) {
                    selectedObjSet.insert(oid.value);
                }
            };
            syncSelectedObjSet();

            // Single O(N) grouping + per-group visible/selected/mesh summary pass (C7-022).
            std::vector<HierarchyEntry> entries;
            entries.reserve(scene.objects().size());
            std::unordered_map<std::string, size_t> groupToEntryIdx;
            const auto& objectsRef = scene.objects();
            for (size_t objIdx = 0u; objIdx < objectsRef.size(); ++objIdx) {
                const auto& obj = objectsRef[objIdx];
                const bool isSel = selectedObjSet.contains(obj.id.value);
                const bool isMesh = (obj.primitive == scene::PrimitiveType::Mesh);
                const bool isRenamedObj =
                    (m_renameKind == RenameTargetKind::Object && obj.id.value == m_renameId);

                if (obj.groupName.empty()) {
                    HierarchyEntry entry{};
                    entry.isGroup = false;
                    entry.memberIndices.push_back(objIdx);
                    entry.visibleCount = obj.visible ? 1u : 0u;
                    entry.selectedCount = isSel ? 1u : 0u;
                    entry.meshCount = isMesh ? 1u : 0u;
                    if (isRenamedObj) {
                        entry.renamedMemberLocalIdx = 0;
                    }
                    entries.push_back(std::move(entry));
                } else {
                    auto [it, inserted] = groupToEntryIdx.emplace(obj.groupName, entries.size());
                    if (inserted) {
                        HierarchyEntry entry{};
                        entry.isGroup = true;
                        entry.groupName = obj.groupName;
                        entries.push_back(std::move(entry));
                    }
                    HierarchyEntry& groupEntry = entries[it->second];
                    const size_t localIdx = groupEntry.memberIndices.size();
                    groupEntry.memberIndices.push_back(objIdx);
                    if (obj.visible) {
                        ++groupEntry.visibleCount;
                    }
                    if (isSel) {
                        ++groupEntry.selectedCount;
                    }
                    if (isMesh) {
                        ++groupEntry.meshCount;
                    }
                    if (isRenamedObj &&
                        localIdx < static_cast<size_t>(std::numeric_limits<int>::max())) {
                        groupEntry.renamedMemberLocalIdx = static_cast<int>(localIdx);
                    }
                }
            }

            // Strictly visible object order (top-level ungrouped + children of expanded groups
            // only) built during the Objects pass for Shift+Click range selection (C7-026).
            std::vector<core::ObjectId> visibleOrder;
            visibleOrder.reserve(scene.objects().size());
            std::optional<core::ObjectId> pendingShiftClickObject;
            bool selectionChangedThisFrame = false;

            // Lazily populated only when hovering a group tooltip containing meshes.
            std::optional<std::unordered_map<uint64_t, uint64_t>> meshTriCounts;

            auto drawObjectRow = [&](size_t objIndex) {
                scene::SceneObject& obj = scene.objects()[objIndex];

                char rowIdBuf[64]{};
                std::snprintf(rowIdBuf, sizeof(rowIdBuf), "obj_%llu",
                              static_cast<unsigned long long>(obj.id.value));
                ImGui::PushID(rowIdBuf);

                if (drawEyeVisibilityButton("##vis", obj.visible, rowH, uiScale,
                                            obj.visible ? "Hide Object" : "Show Object")) {
                    undoStack.pushUndoState(scene, obj.visible ? "Hide Object" : "Show Object");
                    obj.visible = !obj.visible;
                    mutated = true;
                }

                ImGui::SameLine(0.0f, eyeGap);
                const bool isSelected = selectedObjSet.contains(obj.id.value);
                const bool renamingThis =
                    (m_renameKind == RenameTargetKind::Object && m_renameId == obj.id.value);
                const EntityGlyph glyph = glyphForPrimitive(obj.primitive);
                const ImVec2 rowStart = ImGui::GetCursorScreenPos();
                ImDrawList* dl = ImGui::GetWindowDrawList();

                if (renamingThis) {
                    drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                       glyph, !obj.visible, uiScale);
                    ImGui::SetCursorScreenPos(ImVec2(rowStart.x + textOffsetX, rowStart.y));
                    std::string newName;
                    if (drawInlineRenameField(newName) && newName != obj.name) {
                        undoStack.pushUndoState(scene, "Rename Object");
                        obj.name = std::move(newName);
                        mutated = true;
                    }
                } else {
                    const bool clicked = ImGui::Selectable("##obj_sel", isSelected,
                                                           ImGuiSelectableFlags_AllowDoubleClick,
                                                           ImVec2(0.0f, rowH));
                    const ImVec2 rowMax = ImGui::GetItemRectMax();
                    drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                       glyph, !obj.visible, uiScale);
                    drawClippedRowText(dl, rowStart.x + textOffsetX, rowStart.y, rowMax.x, rowMax.y,
                                       obj.name.c_str(),
                                       obj.visible ? textColNormal : textColDimmed, uiScale);

                    if (clicked) {
                        if (primaryMod) {
                            selection.toggleObject(obj.id);
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                            if (selectedObjSet.contains(obj.id.value)) {
                                m_lastClickedObjectId = obj.id;
                            } else if (m_lastClickedObjectId.has_value() &&
                                       !selectedObjSet.contains(m_lastClickedObjectId->value)) {
                                m_lastClickedObjectId.reset();
                            }
                        } else if (io.KeyShift) {
                            // Defer until visibleOrder is complete so Shift+Click works in both
                            // directions across expanded groups without overwriting the anchor.
                            pendingShiftClickObject = obj.id;
                        } else {
                            selection.setSingleObject(obj.id);
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                            m_lastClickedObjectId = obj.id;
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                beginRename(RenameTargetKind::Object, obj.id.value, obj.name);
                            }
                        }
                    }

                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        if (obj.primitive == scene::PrimitiveType::Mesh) {
                            if (const auto mesh = scene.findMesh(obj.meshId)) {
                                char triBuf[32]{};
                                char vertBuf[32]{};
                                formatCompactCount(mesh->triangleCount(), triBuf, sizeof(triBuf));
                                formatCompactCount(mesh->vertexCount(), vertBuf, sizeof(vertBuf));
                                ImGui::SetTooltip("Mesh: %s  (%s tris, %s verts)\n"
                                                  "Double-click to rename",
                                                  mesh->name.c_str(), triBuf, vertBuf);
                            } else {
                                ImGui::SetTooltip("Mesh (missing geometry asset)\n"
                                                  "Double-click to rename");
                            }
                        } else {
                            ImGui::SetTooltip("%s\nDouble-click to rename",
                                              scene::primitiveTypeName(obj.primitive).data());
                        }
                    }

                    if (ImGui::BeginPopupContextItem("ObjCtx")) {
                        if (!selectedObjSet.contains(obj.id.value)) {
                            selection.setSingleObject(obj.id);
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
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
                            if (ImGui::MenuItem("Rename")) {
                                beginRename(RenameTargetKind::Object, obj.id.value, obj.name);
                            }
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
                }

                ImGui::PopID();
            };

            size_t groupIndex = 0u;
            for (size_t entryIdx = 0u; entryIdx < entries.size();) {
                if (!entries[entryIdx].isGroup) {
                    // Clip large contiguous runs of ungrouped objects with ImGuiListClipper
                    // while keeping any active inline rename item pinned (C7-022).
                    size_t runEnd = entryIdx;
                    int renamedRunOffset = -1;
                    while (runEnd < entries.size() && !entries[runEnd].isGroup) {
                        const size_t objIdx = entries[runEnd].memberIndices.front();
                        const core::ObjectId oid = scene.objects()[objIdx].id;
                        visibleOrder.push_back(oid);
                        if (entries[runEnd].renamedMemberLocalIdx >= 0) {
                            const size_t offset = runEnd - entryIdx;
                            if (offset < static_cast<size_t>(std::numeric_limits<int>::max())) {
                                renamedRunOffset = static_cast<int>(offset);
                            }
                        }
                        ++runEnd;
                    }

                    const size_t runLen = runEnd - entryIdx;
                    if (runLen > kClipperThreshold &&
                        runLen <= static_cast<size_t>(std::numeric_limits<int>::max())) {
                        ImGuiListClipper clipper;
                        clipper.Begin(static_cast<int>(runLen), itemStepH);
                        if (renamedRunOffset >= 0) {
                            clipper.IncludeItemByIndex(renamedRunOffset);
                        }
                        while (clipper.Step()) {
                            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                                drawObjectRow(
                                    entries[entryIdx + static_cast<size_t>(i)].memberIndices[0]);
                            }
                        }
                    } else {
                        for (size_t k = entryIdx; k < runEnd; ++k) {
                            drawObjectRow(entries[k].memberIndices[0]);
                        }
                    }

                    entryIdx = runEnd;
                    continue;
                }

                HierarchyEntry& entry = entries[entryIdx];
                const size_t currentGroupIndex = groupIndex++;
                const bool groupVisible = (entry.visibleCount > 0u);
                bool allMembersSelected = !entry.memberIndices.empty() &&
                                          (entry.selectedCount == entry.memberIndices.size());
                if (selectionChangedThisFrame && !entry.memberIndices.empty()) {
                    allMembersSelected = true;
                    for (const size_t idx : entry.memberIndices) {
                        if (!selectedObjSet.contains(scene.objects()[idx].id.value)) {
                            allMembersSelected = false;
                            break;
                        }
                    }
                }

                // Unique integer ID + fixed "##GroupNode" label keeps group names containing
                // "###" from ever colliding or resetting ImGui's ID stack (C7-033).
                ImGui::PushID("grp");
                ImGui::PushID(static_cast<int>(currentGroupIndex));

                if (drawEyeVisibilityButton("##grp_vis", groupVisible, rowH, uiScale,
                                            groupVisible ? "Hide Group" : "Show Group")) {
                    const bool nextVis = !groupVisible;
                    undoStack.pushUndoState(scene, nextVis ? "Show Group" : "Hide Group");
                    for (const size_t idx : entry.memberIndices) {
                        scene.objects()[idx].visible = nextVis;
                    }
                    entry.visibleCount = nextVis ? entry.memberIndices.size() : 0u;
                    mutated = true;
                }

                ImGui::SameLine(0.0f, eyeGap);
                const bool renamingGroup = (m_renameKind == RenameTargetKind::Group &&
                                            m_renameGroupKey == entry.groupName);

                if (!m_expandGroupKey.empty() && m_expandGroupKey == entry.groupName) {
                    ImGui::SetNextItemOpen(true);
                    m_expandGroupKey.clear();
                }

                const ImGuiTreeNodeFlags treeFlags =
                    ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                    ImGuiTreeNodeFlags_FramePadding |
                    (renamingGroup ? ImGuiTreeNodeFlags_AllowOverlap : 0) |
                    (allMembersSelected && !renamingGroup ? ImGuiTreeNodeFlags_Selected : 0);

                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, groupFramePad);
                const bool groupOpen = ImGui::TreeNodeEx("##GroupNode", treeFlags);
                ImGui::PopStyleVar();

                const ImVec2 nodeMin = ImGui::GetItemRectMin();
                const ImVec2 nodeMax = ImGui::GetItemRectMax();
                const float iconX =
                    nodeMin.x + ImGui::GetTreeNodeToLabelSpacing() + groupIconExtraX;
                const float labelX = iconX + groupLabelOffsetX;
                ImDrawList* dl = ImGui::GetWindowDrawList();
                drawEntityTypeIcon(dl, iconX, (nodeMin.y + nodeMax.y) * 0.5f,
                                   EntityGlyph::GroupFolder, !groupVisible, uiScale);

                if (renamingGroup) {
                    const ImVec2 savedCursor = ImGui::GetCursorScreenPos();
                    ImGui::SetCursorScreenPos(ImVec2(labelX, nodeMin.y));
                    std::string newGroupName;
                    if (drawInlineRenameField(newGroupName) && newGroupName != entry.groupName) {
                        pendingRenameGroup =
                            std::make_pair(entry.groupName, std::move(newGroupName));
                    }
                    ImGui::SetCursorScreenPos(savedCursor);
                } else {
                    const std::string groupLabel =
                        entry.groupName + "  (" + std::to_string(entry.memberIndices.size()) + ")";
                    drawClippedRowText(dl, labelX, nodeMin.y, nodeMax.x, nodeMax.y,
                                       groupLabel.c_str(),
                                       groupVisible ? textColNormal : textColDimmed, uiScale);

                    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) &&
                        !ImGui::IsItemToggledOpen()) {
                        if (primaryMod) {
                            if (allMembersSelected) {
                                for (const size_t idx : entry.memberIndices) {
                                    selection.removeObject(scene.objects()[idx].id);
                                }
                            } else {
                                for (const size_t idx : entry.memberIndices) {
                                    selection.addObject(scene.objects()[idx].id);
                                }
                            }
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                            if (!entry.memberIndices.empty()) {
                                const core::ObjectId lastMemberId =
                                    scene.objects()[entry.memberIndices.back()].id;
                                if (selectedObjSet.contains(lastMemberId.value)) {
                                    m_lastClickedObjectId = lastMemberId;
                                } else if (m_lastClickedObjectId.has_value() &&
                                           !selectedObjSet.contains(m_lastClickedObjectId->value)) {
                                    m_lastClickedObjectId.reset();
                                }
                            }
                        } else if (io.KeyShift) {
                            for (const size_t idx : entry.memberIndices) {
                                selection.addObject(scene.objects()[idx].id);
                            }
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                        } else {
                            std::vector<core::ObjectId> memberIds;
                            memberIds.reserve(entry.memberIndices.size());
                            for (const size_t idx : entry.memberIndices) {
                                memberIds.push_back(scene.objects()[idx].id);
                            }
                            selection.setObjects(memberIds);
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                            if (!memberIds.empty()) {
                                m_lastClickedObjectId = memberIds.back();
                            }
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                beginRename(RenameTargetKind::Group, 0, entry.groupName,
                                            entry.groupName);
                            }
                        }
                    }

                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        if (entry.meshCount > 0u) {
                            if (!meshTriCounts.has_value()) {
                                meshTriCounts.emplace();
                                meshTriCounts->reserve(scene.meshes().size());
                                for (const auto& mesh : scene.meshes()) {
                                    if (mesh) {
                                        meshTriCounts->emplace(mesh->id.value,
                                                               mesh->triangleCount());
                                    }
                                }
                            }
                            uint64_t groupTris = 0u;
                            for (const size_t idx : entry.memberIndices) {
                                const auto& member = scene.objects()[idx];
                                if (member.primitive == scene::PrimitiveType::Mesh) {
                                    if (const auto it = meshTriCounts->find(member.meshId.value);
                                        it != meshTriCounts->end()) {
                                        groupTris += it->second;
                                    }
                                }
                            }
                            char triBuf[32]{};
                            formatCompactCount(groupTris, triBuf, sizeof(triBuf));
                            ImGui::SetTooltip(
                                "Group: %s  (%zu %s, %s tris)\n"
                                "Click to select all, double-click to rename",
                                entry.groupName.c_str(), entry.memberIndices.size(),
                                (entry.memberIndices.size() == 1u) ? "object" : "objects", triBuf);
                        } else {
                            ImGui::SetTooltip("Group: %s  (%zu %s)\n"
                                              "Click to select all, double-click to rename",
                                              entry.groupName.c_str(), entry.memberIndices.size(),
                                              (entry.memberIndices.size() == 1u) ? "object"
                                                                                 : "objects");
                        }
                    }

                    if (ImGui::BeginPopupContextItem("GrpCtx")) {
                        if (ImGui::MenuItem("Select All in Group")) {
                            std::vector<core::ObjectId> memberIds;
                            memberIds.reserve(entry.memberIndices.size());
                            for (const size_t idx : entry.memberIndices) {
                                memberIds.push_back(scene.objects()[idx].id);
                            }
                            selection.setObjects(memberIds);
                            syncSelectedObjSet();
                            selectionChangedThisFrame = true;
                            if (!memberIds.empty()) {
                                m_lastClickedObjectId = memberIds.back();
                            }
                        }
                        if (ImGui::MenuItem("Rename Group")) {
                            beginRename(RenameTargetKind::Group, 0, entry.groupName,
                                        entry.groupName);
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
                }

                if (groupOpen) {
                    for (const size_t idx : entry.memberIndices) {
                        visibleOrder.push_back(scene.objects()[idx].id);
                    }
                    const size_t memberCount = entry.memberIndices.size();
                    if (memberCount > kClipperThreshold &&
                        memberCount <= static_cast<size_t>(std::numeric_limits<int>::max())) {
                        ImGuiListClipper clipper;
                        clipper.Begin(static_cast<int>(memberCount), itemStepH);
                        if (entry.renamedMemberLocalIdx >= 0) {
                            clipper.IncludeItemByIndex(entry.renamedMemberLocalIdx);
                        }
                        while (clipper.Step()) {
                            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                                drawObjectRow(entry.memberIndices[static_cast<size_t>(i)]);
                            }
                        }
                    } else {
                        for (const size_t idx : entry.memberIndices) {
                            drawObjectRow(idx);
                        }
                    }
                    ImGui::TreePop();
                }

                ImGui::PopID();
                ImGui::PopID();
                ++entryIdx;
            }

            // Resolve Shift+Click range strictly against currently visible rows without
            // overwriting the Shift-selection anchor across consecutive Shift+Clicks (C7-026).
            if (pendingShiftClickObject.has_value()) {
                const core::ObjectId clickedId = *pendingShiftClickObject;
                auto findInVisible = [&](core::ObjectId oid) -> std::optional<size_t> {
                    const auto it = std::find(visibleOrder.begin(), visibleOrder.end(), oid);
                    if (it == visibleOrder.end()) {
                        return std::nullopt;
                    }
                    return static_cast<size_t>(std::distance(visibleOrder.begin(), it));
                };

                const std::optional<size_t> clickedVisIdx = findInVisible(clickedId);
                if (clickedVisIdx.has_value()) {
                    std::optional<size_t> anchorVisIdx;
                    if (m_lastClickedObjectId.has_value() &&
                        selectedObjSet.contains(m_lastClickedObjectId->value)) {
                        anchorVisIdx = findInVisible(*m_lastClickedObjectId);
                    }
                    if (!anchorVisIdx.has_value() &&
                        selection.kind == scene::SelectionKind::Object && selection.id != 0u) {
                        const core::ObjectId primaryId{selection.id};
                        anchorVisIdx = findInVisible(primaryId);
                        if (anchorVisIdx.has_value()) {
                            m_lastClickedObjectId = primaryId;
                        }
                    }

                    if (anchorVisIdx.has_value()) {
                        const size_t lo = std::min(*anchorVisIdx, *clickedVisIdx);
                        const size_t hi = std::max(*anchorVisIdx, *clickedVisIdx);
                        std::vector<core::ObjectId> rangeIds;
                        rangeIds.reserve(hi - lo + 1u);
                        for (size_t i = lo; i <= hi; ++i) {
                            rangeIds.push_back(visibleOrder[i]);
                        }
                        selection.setObjects(rangeIds);
                    } else {
                        selection.setSingleObject(clickedId);
                        m_lastClickedObjectId = clickedId;
                    }
                } else {
                    selection.setSingleObject(clickedId);
                    m_lastClickedObjectId = clickedId;
                }
            }
        }

        // --- Lights section ---
        char lightHeader[64]{};
        std::snprintf(lightHeader, sizeof(lightHeader), "Lights (%zu)###LightsSection",
                      scene.lights().size());
        if (m_renameFocusPending && m_renameKind == RenameTargetKind::Light) {
            ImGui::SetNextItemOpen(true);
        }
        if (ImGui::CollapsingHeader(lightHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            auto drawLightRow = [&](size_t lightIndex) {
                auto& light = scene.lights()[lightIndex];
                char rowIdBuf[64]{};
                std::snprintf(rowIdBuf, sizeof(rowIdBuf), "light_%llu",
                              static_cast<unsigned long long>(light.id.value));
                ImGui::PushID(rowIdBuf);

                if (drawEyeVisibilityButton("##enabled", light.enabled, rowH, uiScale,
                                            light.enabled ? "Disable Light" : "Enable Light")) {
                    undoStack.pushUndoState(scene,
                                            light.enabled ? "Disable Light" : "Enable Light");
                    light.enabled = !light.enabled;
                    mutated = true;
                }

                ImGui::SameLine(0.0f, eyeGap);
                const bool isSelected = (selection.kind == scene::SelectionKind::Light &&
                                         selection.id == light.id.value);
                const bool renamingLight =
                    (m_renameKind == RenameTargetKind::Light && m_renameId == light.id.value);
                const EntityGlyph glyph = glyphForLight(light.type);
                const ImVec2 rowStart = ImGui::GetCursorScreenPos();
                ImDrawList* dl = ImGui::GetWindowDrawList();

                if (renamingLight) {
                    drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                       glyph, !light.enabled, uiScale);
                    ImGui::SetCursorScreenPos(ImVec2(rowStart.x + textOffsetX, rowStart.y));
                    std::string newName;
                    if (drawInlineRenameField(newName) && newName != light.name) {
                        undoStack.pushUndoState(scene, "Rename Light");
                        light.name = std::move(newName);
                        mutated = true;
                    }
                } else {
                    const bool clicked = ImGui::Selectable("##light_sel", isSelected,
                                                           ImGuiSelectableFlags_AllowDoubleClick,
                                                           ImVec2(0.0f, rowH));
                    const ImVec2 rowMax = ImGui::GetItemRectMax();
                    drawEntityTypeIcon(dl, rowStart.x + iconOffsetX, rowStart.y + rowH * 0.5f,
                                       glyph, !light.enabled, uiScale);
                    drawClippedRowText(dl, rowStart.x + textOffsetX, rowStart.y, rowMax.x, rowMax.y,
                                       light.name.c_str(),
                                       light.enabled ? textColNormal : textColDimmed, uiScale);

                    if (clicked) {
                        selection = scene::Selection{scene::SelectionKind::Light, light.id.value};
                        m_lastClickedObjectId.reset();
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            beginRename(RenameTargetKind::Light, light.id.value, light.name);
                        }
                    }

                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("%s Light\nDouble-click to rename",
                                          scene::lightTypeName(light.type).data());
                    }

                    if (ImGui::BeginPopupContextItem("LightCtx")) {
                        selection = scene::Selection{scene::SelectionKind::Light, light.id.value};
                        m_lastClickedObjectId.reset();
                        if (ImGui::MenuItem("Rename")) {
                            beginRename(RenameTargetKind::Light, light.id.value, light.name);
                        }
                        if (ImGui::MenuItem("Duplicate")) {
                            pendingDuplicateLight = light.id;
                        }
                        if (ImGui::MenuItem("Delete")) {
                            pendingDeleteLight = light.id;
                        }
                        ImGui::EndPopup();
                    }
                }

                ImGui::PopID();
            };

            const size_t lightCount = scene.lights().size();
            if (lightCount > kClipperThreshold &&
                lightCount <= static_cast<size_t>(std::numeric_limits<int>::max())) {
                int renamedLightIdx = -1;
                if (m_renameKind == RenameTargetKind::Light) {
                    for (size_t idx = 0u; idx < lightCount; ++idx) {
                        if (scene.lights()[idx].id.value == m_renameId) {
                            renamedLightIdx = static_cast<int>(idx);
                            break;
                        }
                    }
                }
                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(lightCount), itemStepH);
                if (renamedLightIdx >= 0) {
                    clipper.IncludeItemByIndex(renamedLightIdx);
                }
                while (clipper.Step()) {
                    for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                        drawLightRow(static_cast<size_t>(i));
                    }
                }
            } else {
                for (size_t idx = 0u; idx < lightCount; ++idx) {
                    drawLightRow(idx);
                }
            }
        }
    }
    ImGui::EndChild();

    // Apply deferred structural / group mutations safely outside vector iteration.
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
    if (pendingRenameGroup.has_value()) {
        const std::string& oldName = pendingRenameGroup->first;
        const std::string& desiredName = pendingRenameGroup->second;
        bool anyChanged = false;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == oldName) {
                anyChanged = true;
                break;
            }
        }
        if (anyChanged && !desiredName.empty()) {
            const std::string uniqueNewName = makeUniqueGroupRename(scene, oldName, desiredName);
            if (uniqueNewName != oldName) {
                undoStack.pushUndoState(scene, "Rename Group");
                for (auto& obj : scene.objects()) {
                    if (obj.groupName == oldName) {
                        obj.groupName = uniqueNewName;
                    }
                }
                mutated = true;
            }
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
            undoStack.pushUndoState(scene, "Ungroup " + io::sanitizeUtf8(*pendingUngroupName));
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
