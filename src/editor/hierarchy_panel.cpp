#include "editor/hierarchy_panel.hpp"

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
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

constexpr float kPi = 3.14159265358979323846f;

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
                             bool dangerHover = false) {
    constexpr ImVec2 kButtonSize(28.0f, 24.0f);
    if (dangerHover && enabled) {
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.68f, 0.18f, 0.20f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.56f, 0.14f, 0.16f, 1.0f));
    }

    const bool clicked = ImGui::Button(id, kButtonSize);

    if (dangerHover && enabled) {
        ImGui::PopStyleColor(2);
    }

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    const float cx = std::floor((bMin.x + bMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImU32 col = enabled ? IM_COL32(228, 233, 240, 245) : IM_COL32(130, 136, 146, 130);

    switch (icon) {
    case HierarchyIcon::Add:
        // Crisp centered '+' glyph
        dl->AddLine(ImVec2(cx - 5.0f, cy), ImVec2(cx + 5.0f, cy), col, 1.6f);
        dl->AddLine(ImVec2(cx, cy - 5.0f), ImVec2(cx, cy + 5.0f), col, 1.6f);
        break;

    case HierarchyIcon::ImportModel: {
        // Crisp downward arrow into an open tray (standard Import 3D Asset glyph)
        dl->AddLine(ImVec2(cx, cy - 5.5f), ImVec2(cx, cy + 1.8f), col, 1.5f);
        dl->AddLine(ImVec2(cx - 3.2f, cy - 1.2f), ImVec2(cx, cy + 2.0f), col, 1.5f);
        dl->AddLine(ImVec2(cx + 3.2f, cy - 1.2f), ImVec2(cx, cy + 2.0f), col, 1.5f);
        dl->AddLine(ImVec2(cx - 5.5f, cy + 2.0f), ImVec2(cx - 5.5f, cy + 5.2f), col, 1.4f);
        dl->AddLine(ImVec2(cx - 5.5f, cy + 5.2f), ImVec2(cx + 5.5f, cy + 5.2f), col, 1.4f);
        dl->AddLine(ImVec2(cx + 5.5f, cy + 5.2f), ImVec2(cx + 5.5f, cy + 2.0f), col, 1.4f);
        break;
    }

    case HierarchyIcon::Duplicate: {
        // Two overlapping crisp rounded squares
        dl->AddRect(ImVec2(cx - 5.0f, cy - 5.0f), ImVec2(cx + 1.5f, cy + 1.5f), col, 1.0f, 0, 1.3f);
        dl->AddRectFilled(ImVec2(cx - 1.5f, cy - 1.5f), ImVec2(cx + 5.0f, cy + 5.0f),
                          IM_COL32(34, 37, 43, 220), 1.0f);
        dl->AddRect(ImVec2(cx - 1.5f, cy - 1.5f), ImVec2(cx + 5.0f, cy + 5.0f), col, 1.0f, 0, 1.3f);
        break;
    }

    case HierarchyIcon::Delete: {
        // Clean minimalist trash can (lid + handle + body + 2 inner ribs)
        dl->AddLine(ImVec2(cx - 5.5f, cy - 3.5f), ImVec2(cx + 5.5f, cy - 3.5f), col, 1.3f);
        dl->AddRect(ImVec2(cx - 2.2f, cy - 5.6f), ImVec2(cx + 2.2f, cy - 3.5f), col, 0.5f, 0, 1.2f);
        dl->AddRect(ImVec2(cx - 4.0f, cy - 3.5f), ImVec2(cx + 4.0f, cy + 5.5f), col, 1.0f, 0, 1.3f);
        dl->AddLine(ImVec2(cx - 1.5f, cy - 1.2f), ImVec2(cx - 1.5f, cy + 3.4f), col, 1.1f);
        dl->AddLine(ImVec2(cx + 1.5f, cy - 1.2f), ImVec2(cx + 1.5f, cy + 3.4f), col, 1.1f);
        break;
    }
    }

    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

/// Photoshop / Blender Outliner-style eye visibility toggle (open eye vs crossed-out eye).
bool drawEyeVisibilityButton(const char* id, bool visible, float rowHeight, const char* tooltip) {
    constexpr float kEyeBtnW = 20.0f;
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(kEyeBtnW, rowHeight));
    const bool hovered = ImGui::IsItemHovered();

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    const float cx = std::floor((bMin.x + bMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hovered) {
        dl->AddRectFilled(bMin, bMax, IM_COL32(255, 255, 255, 22), 3.0f);
    }

    const ImVec2 leftPt(cx - 6.2f, cy);
    const ImVec2 rightPt(cx + 6.2f, cy);
    const ImVec2 topCtrl(cx, cy - 5.4f);
    const ImVec2 botCtrl(cx, cy + 5.4f);

    if (visible) {
        const ImU32 col = hovered ? IM_COL32(248, 251, 255, 255) : IM_COL32(204, 212, 226, 232);
        dl->AddBezierQuadratic(leftPt, topCtrl, rightPt, col, 1.25f, 12);
        dl->AddBezierQuadratic(leftPt, botCtrl, rightPt, col, 1.25f, 12);
        dl->AddCircleFilled(ImVec2(cx, cy), 2.15f, col, 12);
    } else {
        const ImU32 dimEye = hovered ? IM_COL32(142, 150, 166, 210) : IM_COL32(94, 100, 114, 170);
        const ImU32 slashCol =
            hovered ? IM_COL32(214, 220, 232, 240) : IM_COL32(148, 156, 172, 215);
        dl->AddBezierQuadratic(leftPt, topCtrl, rightPt, dimEye, 1.15f, 12);
        dl->AddBezierQuadratic(leftPt, botCtrl, rightPt, dimEye, 1.15f, 12);
        dl->AddCircle(ImVec2(cx, cy), 1.85f, dimEye, 10, 1.0f);
        // Subtle dark cutout parallel to slash so the crossed-out eye reads cleanly at any DPI.
        dl->AddLine(ImVec2(cx - 5.2f, cy - 3.6f), ImVec2(cx + 5.2f, cy + 5.0f),
                    IM_COL32(24, 27, 32, 215), 2.1f);
        dl->AddLine(ImVec2(cx - 5.2f, cy - 4.4f), ImVec2(cx + 5.2f, cy + 4.2f), slashCol, 1.35f);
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

/// Draws a crisp 16x16 pixel-snapped vector type glyph centered at `(centerX, centerY)`.
void drawEntityTypeIcon(ImDrawList* dl, float centerX, float centerY, EntityGlyph glyph,
                        bool dimmed) {
    const float cx = std::floor(centerX) + 0.5f;
    const float cy = std::floor(centerY) + 0.5f;

    switch (glyph) {
    case EntityGlyph::Camera: {
        const ImU32 col = applyDimAlpha(IM_COL32(246, 204, 88, 245), dimmed);
        dl->AddRect(ImVec2(cx - 6.0f, cy - 3.6f), ImVec2(cx + 1.4f, cy + 3.6f), col, 1.2f, 0,
                    1.25f);
        const ImVec2 hood[4] = {
            {cx + 1.6f, cy - 1.5f},
            {cx + 6.0f, cy - 3.6f},
            {cx + 6.0f, cy + 3.6f},
            {cx + 1.6f, cy + 1.5f},
        };
        dl->AddPolyline(hood, 4, col, ImDrawFlags_Closed, 1.2f);
        break;
    }

    case EntityGlyph::GroupFolder: {
        const ImU32 col = applyDimAlpha(IM_COL32(126, 186, 252, 242), dimmed);
        const ImVec2 folder[6] = {
            {cx - 6.0f, cy - 4.4f}, {cx - 1.6f, cy - 4.4f}, {cx - 0.2f, cy - 2.6f},
            {cx + 6.0f, cy - 2.6f}, {cx + 6.0f, cy + 4.4f}, {cx - 6.0f, cy + 4.4f},
        };
        dl->AddPolyline(folder, 6, col, ImDrawFlags_Closed, 1.2f);
        break;
    }

    case EntityGlyph::Sphere: {
        const ImU32 col = applyDimAlpha(IM_COL32(116, 204, 248, 242), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(116, 204, 248, 155), dimmed);
        dl->AddCircle(ImVec2(cx, cy), 5.4f, col, 18, 1.25f);
        drawEllipse(dl, cx, cy, 5.2f, 2.0f, inner, 1.0f, 0.0f, kPi, 12);
        drawEllipse(dl, cx, cy, 2.1f, 5.2f, inner, 1.0f, -0.5f * kPi, 0.5f * kPi, 12);
        break;
    }

    case EntityGlyph::Box: {
        const ImU32 col = applyDimAlpha(IM_COL32(138, 178, 254, 242), dimmed);
        const ImVec2 top(cx, cy - 5.6f);
        const ImVec2 rt(cx + 5.0f, cy - 2.7f);
        const ImVec2 rb(cx + 5.0f, cy + 2.7f);
        const ImVec2 bot(cx, cy + 5.6f);
        const ImVec2 lb(cx - 5.0f, cy + 2.7f);
        const ImVec2 lt(cx - 5.0f, cy - 2.7f);
        const ImVec2 mid(cx, cy + 0.1f);
        const ImVec2 hex[6] = {top, rt, rb, bot, lb, lt};
        dl->AddPolyline(hex, 6, col, ImDrawFlags_Closed, 1.2f);
        dl->AddLine(lt, mid, col, 1.1f);
        dl->AddLine(rt, mid, col, 1.1f);
        dl->AddLine(mid, bot, col, 1.1f);
        break;
    }

    case EntityGlyph::Cylinder: {
        const ImU32 col = applyDimAlpha(IM_COL32(132, 218, 170, 242), dimmed);
        drawEllipse(dl, cx, cy - 3.6f, 4.4f, 1.8f, col, 1.2f, 0.0f, 2.0f * kPi, 16);
        dl->AddLine(ImVec2(cx - 4.4f, cy - 3.6f), ImVec2(cx - 4.4f, cy + 3.6f), col, 1.2f);
        dl->AddLine(ImVec2(cx + 4.4f, cy - 3.6f), ImVec2(cx + 4.4f, cy + 3.6f), col, 1.2f);
        drawEllipse(dl, cx, cy + 3.6f, 4.4f, 1.8f, col, 1.2f, 0.0f, kPi, 12);
        break;
    }

    case EntityGlyph::Cone: {
        const ImU32 col = applyDimAlpha(IM_COL32(242, 202, 108, 242), dimmed);
        const ImVec2 apex(cx, cy - 5.4f);
        const ImVec2 baseL(cx - 4.8f, cy + 3.4f);
        const ImVec2 baseR(cx + 4.8f, cy + 3.4f);
        dl->AddLine(apex, baseL, col, 1.25f);
        dl->AddLine(apex, baseR, col, 1.25f);
        drawEllipse(dl, cx, cy + 3.4f, 4.8f, 1.7f, col, 1.2f, 0.0f, kPi, 12);
        break;
    }

    case EntityGlyph::Plane: {
        const ImU32 col = applyDimAlpha(IM_COL32(174, 190, 212, 240), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(174, 190, 212, 165), dimmed);
        const ImVec2 tl(cx - 3.6f, cy - 3.6f);
        const ImVec2 tr(cx + 3.6f, cy - 3.6f);
        const ImVec2 br(cx + 6.0f, cy + 3.8f);
        const ImVec2 bl(cx - 6.0f, cy + 3.8f);
        const ImVec2 quad[4] = {tl, tr, br, bl};
        dl->AddPolyline(quad, 4, col, ImDrawFlags_Closed, 1.2f);
        dl->AddLine(ImVec2(cx, cy - 3.6f), ImVec2(cx, cy + 3.8f), inner, 1.0f);
        dl->AddLine(ImVec2(cx - 4.8f, cy + 0.1f), ImVec2(cx + 4.8f, cy + 0.1f), inner, 1.0f);
        break;
    }

    case EntityGlyph::Mesh: {
        // Crisp triangulated 3D diamond / icosahedron glyph
        const ImU32 col = applyDimAlpha(IM_COL32(190, 154, 252, 245), dimmed);
        const ImU32 inner = applyDimAlpha(IM_COL32(190, 154, 252, 175), dimmed);
        const ImVec2 top(cx, cy - 5.6f);
        const ImVec2 right(cx + 5.2f, cy);
        const ImVec2 bot(cx, cy + 5.6f);
        const ImVec2 left(cx - 5.2f, cy);
        const ImVec2 midL(cx - 1.8f, cy - 0.5f);
        const ImVec2 midR(cx + 1.8f, cy + 0.5f);
        const ImVec2 diamond[4] = {top, right, bot, left};
        dl->AddPolyline(diamond, 4, col, ImDrawFlags_Closed, 1.2f);
        dl->AddLine(left, midL, inner, 1.0f);
        dl->AddLine(midL, midR, inner, 1.0f);
        dl->AddLine(midR, right, inner, 1.0f);
        dl->AddLine(top, midL, inner, 1.0f);
        dl->AddLine(top, midR, inner, 1.0f);
        dl->AddLine(bot, midL, inner, 1.0f);
        dl->AddLine(bot, midR, inner, 1.0f);
        break;
    }

    case EntityGlyph::PointLight: {
        // Glowing central point bulb + 8 crisp radial rays
        const ImU32 col = applyDimAlpha(IM_COL32(252, 206, 84, 248), dimmed);
        dl->AddCircleFilled(ImVec2(cx, cy), 2.35f, col, 12);
        for (int i = 0; i < 8; ++i) {
            const float a = static_cast<float>(i) * (0.25f * kPi);
            const float ca = std::cos(a);
            const float sa = std::sin(a);
            dl->AddLine(ImVec2(cx + ca * 3.8f, cy + sa * 3.8f),
                        ImVec2(cx + ca * 5.8f, cy + sa * 5.8f), col, 1.15f);
        }
        break;
    }

    case EntityGlyph::DirectionalLight: {
        // Sun emitter bar on top-left + 3 parallel diagonal sun rays pointing down-right
        const ImU32 col = applyDimAlpha(IM_COL32(252, 224, 114, 248), dimmed);
        dl->AddLine(ImVec2(cx - 5.4f, cy - 0.6f), ImVec2(cx - 0.6f, cy - 5.4f), col, 1.4f);
        const float offsets[3] = {-2.2f, 0.2f, 2.6f};
        for (const float off : offsets) {
            const ImVec2 p0(cx - 2.6f + off, cy - 2.6f - off);
            const ImVec2 p1(cx + 2.8f + off, cy + 2.8f - off);
            dl->AddLine(p0, p1, col, 1.15f);
            dl->AddLine(ImVec2(p1.x - 2.1f, p1.y - 0.3f), p1, col, 1.1f);
            dl->AddLine(ImVec2(p1.x - 0.3f, p1.y - 2.1f), p1, col, 1.1f);
        }
        break;
    }

    case EntityGlyph::AreaLight: {
        // Tilted overhead studio softbox rectangle + 2 downward emission rays
        const ImU32 col = applyDimAlpha(IM_COL32(252, 214, 102, 248), dimmed);
        const ImU32 fillCol = applyDimAlpha(IM_COL32(252, 214, 102, 56), dimmed);
        const ImVec2 panel[4] = {
            {cx - 4.0f, cy - 5.2f},
            {cx + 4.0f, cy - 5.2f},
            {cx + 5.8f, cy - 0.8f},
            {cx - 5.8f, cy - 0.8f},
        };
        dl->AddQuadFilled(panel[0], panel[1], panel[2], panel[3], fillCol);
        dl->AddPolyline(panel, 4, col, ImDrawFlags_Closed, 1.25f);

        const ImVec2 leftStart(cx - 2.3f, cy + 0.8f);
        const ImVec2 leftEnd(cx - 2.9f, cy + 5.4f);
        dl->AddLine(leftStart, leftEnd, col, 1.15f);
        dl->AddLine(ImVec2(leftEnd.x - 1.5f, leftEnd.y - 1.7f), leftEnd, col, 1.1f);
        dl->AddLine(ImVec2(leftEnd.x + 1.5f, leftEnd.y - 1.5f), leftEnd, col, 1.1f);

        const ImVec2 rightStart(cx + 2.3f, cy + 0.8f);
        const ImVec2 rightEnd(cx + 2.9f, cy + 5.4f);
        dl->AddLine(rightStart, rightEnd, col, 1.15f);
        dl->AddLine(ImVec2(rightEnd.x - 1.5f, rightEnd.y - 1.5f), rightEnd, col, 1.1f);
        dl->AddLine(ImVec2(rightEnd.x + 1.5f, rightEnd.y - 1.7f), rightEnd, col, 1.1f);
        break;
    }
    }
}

/// Draws a clipped text label inside `[textX, rowMaxX]` so long names never overflow the panel.
void drawClippedRowText(ImDrawList* dl, float textX, float rowMinY, float rowMaxX, float rowMaxY,
                        const char* text, ImU32 color) {
    const float textH = ImGui::GetTextLineHeight();
    const float textY = std::floor(rowMinY + (rowMaxY - rowMinY - textH) * 0.5f);
    const ImVec4 clipRect(textX, rowMinY, std::max(textX + 4.0f, rowMaxX - 4.0f), rowMaxY);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(textX, textY), color, text, nullptr,
                0.0f, &clipRect);
}

} // namespace

void HierarchyPanel::beginRename(RenameTargetKind kind, uint64_t id, const std::string& currentName,
                                 std::string groupKey) {
    m_renameKind = kind;
    m_renameId = id;
    m_renameGroupKey = std::move(groupKey);
    std::snprintf(m_renameBuf, sizeof(m_renameBuf), "%s", currentName.c_str());
    m_renameFocusPending = true;
}

void HierarchyPanel::cancelRename() noexcept {
    m_renameKind = RenameTargetKind::None;
    m_renameId = 0;
    m_renameGroupKey.clear();
    m_renameBuf[0] = '\0';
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

    // Validate active inline rename target in case Undo/New/Open removed the entity.
    if (m_renameKind == RenameTargetKind::Object &&
        scene.findObject(core::ObjectId{m_renameId}) == nullptr) {
        cancelRename();
    } else if (m_renameKind == RenameTargetKind::Light &&
               scene.findLight(core::LightId{m_renameId}) == nullptr) {
        cancelRename();
    }

    // F2 shortcut starts inline rename on the primary selected entity when Scene panel is focused.
    if (m_renameKind == RenameTargetKind::None && !io.WantTextInput &&
        ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
        ImGui::IsKeyPressed(ImGuiKey_F2, false)) {
        if (selection.kind == scene::SelectionKind::Object && !selection.isMultiObject()) {
            if (const auto* obj = scene.findObject(core::ObjectId{selection.id})) {
                beginRename(RenameTargetKind::Object, obj->id.value, obj->name);
            }
        } else if (selection.kind == scene::SelectionKind::Light) {
            if (const auto* light = scene.findLight(core::LightId{selection.id})) {
                beginRename(RenameTargetKind::Light, light->id.value, light->name);
            }
        } else if (selection.kind == scene::SelectionKind::RenderCamera) {
            beginRename(RenameTargetKind::RenderCamera, 0, scene.renderCameraName());
        }
    }

    const bool canModifySelection =
        (selection.kind == scene::SelectionKind::Object && selection.selectedObjectCount() > 0u) ||
        (selection.kind == scene::SelectionKind::Light);

    // Compact studio icon toolbar (Add / Import / Duplicate / Delete)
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
                m_lastClickedObjectId.reset();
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
                m_lastClickedObjectId.reset();
                mutated = true;
            }
        }
    }
    ImGui::EndDisabled();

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

    const float rowH = std::max(ImGui::GetTextLineHeight() + 4.0f, 20.0f);
    const ImU32 textColNormal = ImGui::GetColorU32(ImGuiCol_Text);
    const ImU32 textColDimmed = ImGui::GetColorU32(ImGuiCol_TextDisabled);

    // Helper rendering an inline InputText for renaming, returning true + trimmed text on commit.
    auto drawInlineRenameField = [&](std::string& outCommitted) -> bool {
        const bool wasPending = m_renameFocusPending;
        if (m_renameFocusPending) {
            ImGui::SetKeyboardFocusHere();
            m_renameFocusPending = false;
        }
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 1.0f));
        const bool enterPressed = ImGui::InputText(
            "##inline_rename", m_renameBuf, sizeof(m_renameBuf),
            ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::PopStyleVar();

        const bool escPressed = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
        if (escPressed) {
            cancelRename();
            return false;
        }
        const bool deactivated = !wasPending && ImGui::IsItemDeactivated();
        if (enterPressed || deactivated) {
            outCommitted = trimWhitespace(m_renameBuf);
            cancelRename();
            return !outCommitted.empty();
        }
        return false;
    };

    if (ImGui::BeginChild("HierarchyScrollRegion", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None)) {
        // --- Render Camera section ---
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushID("render_cam_row");
            // Align the Camera type icon cleanly with the Object/Light type icon column.
            ImGui::Dummy(ImVec2(20.0f, rowH));
            ImGui::SameLine(0.0f, 3.0f);

            const bool camSelected = (selection.kind == scene::SelectionKind::RenderCamera);
            const bool renamingCam = (m_renameKind == RenameTargetKind::RenderCamera);
            const std::string& camName = scene.renderCameraName().empty()
                                             ? std::string("Render Camera")
                                             : scene.renderCameraName();
            const ImVec2 rowStart = ImGui::GetCursorScreenPos();
            ImDrawList* dl = ImGui::GetWindowDrawList();

            if (renamingCam) {
                drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f,
                                   EntityGlyph::Camera, false);
                ImGui::SetCursorScreenPos(ImVec2(rowStart.x + 22.0f, rowStart.y));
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
                drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f,
                                   EntityGlyph::Camera, false);
                drawClippedRowText(dl, rowStart.x + 22.0f, rowStart.y, rowMax.x, rowMax.y,
                                   camName.c_str(), textColNormal);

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

                if (drawEyeVisibilityButton("##vis", obj.visible, rowH,
                                            obj.visible ? "Hide Object" : "Show Object")) {
                    undoStack.pushUndoState(scene, obj.visible ? "Hide Object" : "Show Object");
                    obj.visible = !obj.visible;
                    mutated = true;
                }

                ImGui::SameLine(0.0f, 3.0f);
                const bool isSelected = selection.isObjectSelected(obj.id);
                const bool renamingThis =
                    (m_renameKind == RenameTargetKind::Object && m_renameId == obj.id.value);
                const EntityGlyph glyph = glyphForPrimitive(obj.primitive);
                const ImVec2 rowStart = ImGui::GetCursorScreenPos();
                ImDrawList* dl = ImGui::GetWindowDrawList();

                if (renamingThis) {
                    drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f, glyph,
                                       !obj.visible);
                    ImGui::SetCursorScreenPos(ImVec2(rowStart.x + 22.0f, rowStart.y));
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
                    drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f, glyph,
                                       !obj.visible);
                    drawClippedRowText(dl, rowStart.x + 22.0f, rowStart.y, rowMax.x, rowMax.y,
                                       obj.name.c_str(),
                                       obj.visible ? textColNormal : textColDimmed);

                    if (clicked) {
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
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                beginRename(RenameTargetKind::Object, obj.id.value, obj.name);
                            }
                        }
                        m_lastClickedObjectId = obj.id;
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

                if (drawEyeVisibilityButton("##grp_vis", groupVisible, rowH,
                                            groupVisible ? "Hide Group" : "Show Group")) {
                    const bool nextVis = !groupVisible;
                    undoStack.pushUndoState(scene, nextVis ? "Show Group" : "Hide Group");
                    for (const core::ObjectId memberId : entry.memberIds) {
                        if (auto* member = scene.findObject(memberId)) {
                            member->visible = nextVis;
                        }
                    }
                    mutated = true;
                }

                ImGui::SameLine(0.0f, 3.0f);
                const bool renamingGroup = (m_renameKind == RenameTargetKind::Group &&
                                            m_renameGroupKey == entry.groupName);

                const ImGuiTreeNodeFlags treeFlags =
                    ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                    ImGuiTreeNodeFlags_FramePadding |
                    (allMembersSelected && !renamingGroup ? ImGuiTreeNodeFlags_Selected : 0);

                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f, 2.0f));
                const bool groupOpen = ImGui::TreeNodeEx("##grp_node", treeFlags, "");
                ImGui::PopStyleVar();

                const ImVec2 nodeMin = ImGui::GetItemRectMin();
                const ImVec2 nodeMax = ImGui::GetItemRectMax();
                const float iconX = nodeMin.x + ImGui::GetTreeNodeToLabelSpacing() + 5.0f;
                const float labelX = iconX + 12.0f;
                ImDrawList* dl = ImGui::GetWindowDrawList();
                drawEntityTypeIcon(dl, iconX, (nodeMin.y + nodeMax.y) * 0.5f,
                                   EntityGlyph::GroupFolder, !groupVisible);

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
                    char groupLabel[256]{};
                    std::snprintf(groupLabel, sizeof(groupLabel), "%s  (%zu)",
                                  entry.groupName.c_str(), entry.memberIds.size());
                    drawClippedRowText(dl, labelX, nodeMin.y, nodeMax.x, nodeMax.y, groupLabel,
                                       groupVisible ? textColNormal : textColDimmed);

                    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) &&
                        !ImGui::IsItemToggledOpen()) {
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
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                beginRename(RenameTargetKind::Group, 0, entry.groupName,
                                            entry.groupName);
                            }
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
                                              "Click to select all, double-click to rename",
                                              entry.groupName.c_str(), entry.memberIds.size(),
                                              (entry.memberIds.size() == 1u) ? "object" : "objects",
                                              triBuf);
                        } else {
                            ImGui::SetTooltip("Group: %s  (%zu %s)\n"
                                              "Click to select all, double-click to rename",
                                              entry.groupName.c_str(), entry.memberIds.size(),
                                              (entry.memberIds.size() == 1u) ? "object"
                                                                             : "objects");
                        }
                    }

                    if (ImGui::BeginPopupContextItem("GrpCtx")) {
                        if (ImGui::MenuItem("Select All in Group")) {
                            selection.setObjects(entry.memberIds);
                            if (!entry.memberIds.empty()) {
                                m_lastClickedObjectId = entry.memberIds.back();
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
                    for (const core::ObjectId memberId : entry.memberIds) {
                        drawObjectRow(memberId);
                    }
                    ImGui::TreePop();
                }

                ImGui::PopID();
                ImGui::PopID();
            }
        }

        // --- Lights section ---
        char lightHeader[64]{};
        std::snprintf(lightHeader, sizeof(lightHeader), "Lights (%zu)###LightsSection",
                      scene.lights().size());
        if (ImGui::CollapsingHeader(lightHeader, ImGuiTreeNodeFlags_DefaultOpen)) {
            for (auto& light : scene.lights()) {
                char rowIdBuf[64]{};
                std::snprintf(rowIdBuf, sizeof(rowIdBuf), "light_%llu",
                              static_cast<unsigned long long>(light.id.value));
                ImGui::PushID(rowIdBuf);

                if (drawEyeVisibilityButton("##enabled", light.enabled, rowH,
                                            light.enabled ? "Disable Light" : "Enable Light")) {
                    undoStack.pushUndoState(scene,
                                            light.enabled ? "Disable Light" : "Enable Light");
                    light.enabled = !light.enabled;
                    mutated = true;
                }

                ImGui::SameLine(0.0f, 3.0f);
                const bool isSelected = (selection.kind == scene::SelectionKind::Light &&
                                         selection.id == light.id.value);
                const bool renamingLight =
                    (m_renameKind == RenameTargetKind::Light && m_renameId == light.id.value);
                const EntityGlyph glyph = glyphForLight(light.type);
                const ImVec2 rowStart = ImGui::GetCursorScreenPos();
                ImDrawList* dl = ImGui::GetWindowDrawList();

                if (renamingLight) {
                    drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f, glyph,
                                       !light.enabled);
                    ImGui::SetCursorScreenPos(ImVec2(rowStart.x + 22.0f, rowStart.y));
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
                    drawEntityTypeIcon(dl, rowStart.x + 10.0f, rowStart.y + rowH * 0.5f, glyph,
                                       !light.enabled);
                    drawClippedRowText(dl, rowStart.x + 22.0f, rowStart.y, rowMax.x, rowMax.y,
                                       light.name.c_str(),
                                       light.enabled ? textColNormal : textColDimmed);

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
        const std::string& newName = pendingRenameGroup->second;
        bool anyChanged = false;
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == oldName) {
                anyChanged = true;
                break;
            }
        }
        if (anyChanged && !newName.empty() && oldName != newName) {
            undoStack.pushUndoState(scene, "Rename Group");
            for (auto& obj : scene.objects()) {
                if (obj.groupName == oldName) {
                    obj.groupName = newName;
                }
            }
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
