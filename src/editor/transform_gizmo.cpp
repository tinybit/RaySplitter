#include "editor/transform_gizmo.hpp"

#include "scene/picking.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>
#include <string>
#include <vector>

namespace rs::editor {

namespace {

// Unified sharp studio gizmo palette (matches classic crisp minimal DCC look across all 3 tools).
constexpr ImU32 kColorX = IM_COL32(190, 28, 28, 255);
constexpr ImU32 kColorY = IM_COL32(28, 178, 42, 255);
constexpr ImU32 kColorZ = IM_COL32(36, 98, 212, 255);

constexpr ImU32 kPlaneFillX = IM_COL32(190, 28, 28, 96);
constexpr ImU32 kPlaneFillY = IM_COL32(28, 178, 42, 96);
constexpr ImU32 kPlaneFillZ = IM_COL32(36, 98, 212, 96);

constexpr ImU32 kHighlight = IM_COL32(255, 134, 24, 255);
constexpr ImU32 kHighlightFill = IM_COL32(255, 134, 24, 122);
constexpr ImU32 kInactive = IM_COL32(150, 152, 158, 145);
constexpr ImU32 kInactivePlane = IM_COL32(150, 152, 158, 52);
constexpr ImU32 kWhite = IM_COL32(255, 255, 255, 255);
constexpr ImU32 kShadow = IM_COL32(0, 0, 0, 240);
constexpr ImU32 kRefLine = IM_COL32(195, 198, 204, 180);

constexpr float kAxisThickness = 3.2f;
constexpr float kAxisActiveThickness = 4.2f;
constexpr float kRingThickness = 2.8f;
constexpr float kRingActiveThickness = 3.8f;
constexpr float kOuterRingThickness = 2.4f;
constexpr float kCenterRadiusPx = 6.0f;
constexpr float kArrowLenPx = 11.0f;
constexpr float kArrowHalfWidthPx = 5.0f;
constexpr float kScaleCapHalfPx = 4.8f;

constexpr float kPlaneMinFrac = 0.22f;
constexpr float kPlaneMaxFrac = 0.52f;

[[nodiscard]] ImU32 axisColor(int axis, bool active, bool enabled) noexcept {
    if (active) {
        return kHighlight;
    }
    if (!enabled) {
        return kInactive;
    }
    switch (axis) {
    case 0:
        return kColorX;
    case 1:
        return kColorY;
    default:
        return kColorZ;
    }
}

[[nodiscard]] ImU32 planeFillColor(int normalAxis, bool active, bool enabled) noexcept {
    if (active) {
        return kHighlightFill;
    }
    if (!enabled) {
        return kInactivePlane;
    }
    switch (normalAxis) {
    case 0:
        return kPlaneFillX;
    case 1:
        return kPlaneFillY;
    default:
        return kPlaneFillZ;
    }
}

void drawShadowText(ImDrawList* drawList, ImVec2 pos, const char* text,
                    ImU32 color = kWhite) noexcept {
    drawList->AddText(ImVec2(pos.x + 1.0f, pos.y + 1.0f), kShadow, text);
    drawList->AddText(pos, color, text);
}

[[nodiscard]] float pointToSegmentDist(glm::vec2 p, glm::vec2 a, glm::vec2 b) noexcept {
    const glm::vec2 ab = b - a;
    const float lenSq = glm::dot(ab, ab);
    const float t = (lenSq > 1e-4f) ? std::clamp(glm::dot(p - a, ab) / lenSq, 0.0f, 1.0f) : 0.0f;
    return glm::length(p - (a + ab * t));
}

[[nodiscard]] bool pointInOrNearConvexQuad(glm::vec2 p, const std::array<ImVec2, 4>& q,
                                           float borderPadPx = 3.0f) noexcept {
    int posCount = 0;
    int negCount = 0;
    for (int i = 0; i < 4; ++i) {
        const glm::vec2 a{q[static_cast<size_t>(i)].x, q[static_cast<size_t>(i)].y};
        const glm::vec2 b{q[static_cast<size_t>((i + 1) % 4)].x,
                          q[static_cast<size_t>((i + 1) % 4)].y};
        const float cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if (cross >= 0.0f) {
            ++posCount;
        }
        if (cross <= 0.0f) {
            ++negCount;
        }
    }
    if (posCount == 4 || negCount == 4) {
        return true;
    }
    for (int i = 0; i < 4; ++i) {
        const glm::vec2 a{q[static_cast<size_t>(i)].x, q[static_cast<size_t>(i)].y};
        const glm::vec2 b{q[static_cast<size_t>((i + 1) % 4)].x,
                          q[static_cast<size_t>((i + 1) % 4)].y};
        if (pointToSegmentDist(p, a, b) <= borderPadPx) {
            return true;
        }
    }
    return false;
}

/// Intersects a ray with plane `(P - planeOrigin) . planeNormal = 0`.
/// Rejects grazing rays (`|denom| < minCos`) or behind-camera hits (`t <= 0`) so dragging near the
/// perspective horizon never teleports objects to infinity.
[[nodiscard]] bool intersectRayPlaneSafe(const core::Ray& ray, const glm::vec3& planeOrigin,
                                         const glm::vec3& planeNormal, glm::vec3& outHit,
                                         float minCos = 0.04f) noexcept {
    const float denom = glm::dot(ray.dir, planeNormal);
    if (std::abs(denom) < minCos) {
        return false;
    }
    const float t = glm::dot(planeOrigin - ray.origin, planeNormal) / denom;
    if (!std::isfinite(t) || t <= 1e-4f) {
        return false;
    }
    outHit = ray.at(t);
    return true;
}

[[nodiscard]] float wrapAnglePi(float a) noexcept {
    while (a > core::kPi) {
        a -= 2.0f * core::kPi;
    }
    while (a < -core::kPi) {
        a += 2.0f * core::kPi;
    }
    return a;
}

[[nodiscard]] float snapValue(float v, float step, bool enabled) noexcept {
    if (!enabled || step <= 1e-5f) {
        return v;
    }
    return std::round(v / step) * step;
}

struct TargetRef {
    scene::SceneObject* object = nullptr;
    std::vector<scene::SceneObject*> objects;
    scene::Light* light = nullptr;
    bool isRenderCamera = false;

    glm::vec3 position{0.0f};
    glm::quat rotationQuat{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 eulerDeg{0.0f};
    glm::vec3 scale{1.0f};
    glm::vec3 camForward{0.0f, 0.0f, -1.0f};
    float camDist = 5.0f;

    [[nodiscard]] bool isMultiObject() const noexcept { return objects.size() > 1u; }

    [[nodiscard]] bool valid() const noexcept {
        return object != nullptr || !objects.empty() || light != nullptr || isRenderCamera;
    }
};

[[nodiscard]] TargetRef resolveTarget(scene::Scene& scene, const scene::Selection& selection) {
    TargetRef ref{};
    switch (selection.kind) {
    case scene::SelectionKind::Object: {
        for (const core::ObjectId oid : selection.selectedObjectIds()) {
            if (auto* obj = scene.findObject(oid)) {
                ref.objects.push_back(obj);
            }
        }
        if (ref.objects.size() == 1u) {
            ref.object = ref.objects[0];
            ref.position = ref.object->transform.position;
            ref.rotationQuat = ref.object->transform.rotationQuat();
            ref.eulerDeg = ref.object->transform.rotationDeg;
            ref.scale = ref.object->transform.safeScale();
        } else if (ref.objects.size() > 1u) {
            core::Aabb combinedBounds{};
            glm::vec3 sumPos{0.0f};
            for (const scene::SceneObject* obj : ref.objects) {
                combinedBounds.expand(scene::computeObjectWorldBounds(scene, *obj));
                sumPos += obj->transform.position;
            }
            const glm::vec3 averagePos = sumPos / static_cast<float>(ref.objects.size());
            ref.position = combinedBounds.valid() ? combinedBounds.center() : averagePos;
            ref.rotationQuat = glm::quat{1.0f, 0.0f, 0.0f, 0.0f};
            ref.eulerDeg = glm::vec3{0.0f};
            ref.scale = glm::vec3{1.0f};
        }
        break;
    }
    case scene::SelectionKind::Light:
        ref.light = scene.findLight(core::LightId{selection.id});
        if (ref.light != nullptr) {
            ref.position = ref.light->transform.position;
            ref.rotationQuat = ref.light->transform.rotationQuat();
            ref.eulerDeg = ref.light->transform.rotationDeg;
            ref.scale = ref.light->transform.safeScale();
        }
        break;
    case scene::SelectionKind::RenderCamera: {
        ref.isRenderCamera = true;
        const scene::Camera& rc = scene.renderCamera();
        ref.position = rc.position;
        ref.camForward = rc.forward();
        ref.camDist = std::max(0.25f, glm::length(rc.target - rc.position));
        const glm::mat3 camBasis{rc.right(), rc.orthoUp(), -ref.camForward};
        ref.rotationQuat = glm::normalize(glm::quat_cast(camBasis));
        break;
    }
    case scene::SelectionKind::None:
        break;
    }
    return ref;
}

} // namespace

void TransformGizmo::cancel() noexcept {
    m_active = false;
    m_dragTool = GizmoTool::Select;
    m_dragHandle = HandleKind::None;
    m_preDragSnapshot.reset();
    m_startObjects.clear();
    m_dragUndoLabel.clear();
}

void TransformGizmo::commitDragUndo(scene::Scene& scene, scene::UndoStack& undoStack) {
    if (m_preDragSnapshot.has_value()) {
        if (*m_preDragSnapshot != scene) {
            undoStack.pushUndoState(std::move(*m_preDragSnapshot), m_dragUndoLabel.empty()
                                                                       ? std::string{"Transform"}
                                                                       : m_dragUndoLabel);
        }
        m_preDragSnapshot.reset();
    }
    m_startObjects.clear();
    m_dragUndoLabel.clear();
}

void TransformGizmo::finishFrame(scene::Scene& scene, scene::UndoStack& undoStack) {
    if (m_active && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        m_active = false;
        m_dragHandle = HandleKind::None;
        commitDragUndo(scene, undoStack);
    }
}

bool TransformGizmo::drawForPane(const GizmoPaneContext& ctx, const GizmoSettings& settings,
                                 scene::Scene& scene, const scene::Selection& selection,
                                 scene::UndoStack& undoStack, bool& outHovered) {
    outHovered = false;
    if (settings.tool == GizmoTool::Select || selection.isEmpty()) {
        return false;
    }
    if (selection.kind == scene::SelectionKind::RenderCamera &&
        (ctx.lockToRenderCamera || settings.tool == GizmoTool::Scale)) {
        return false;
    }
    if (ctx.imageSize.x < 4.0f || ctx.imageSize.y < 4.0f) {
        return false;
    }

    TargetRef target = resolveTarget(scene, selection);
    if (!target.valid()) {
        return false;
    }

    // Keep the pivot steady across all viewports during an active multi-object Rotate or Scale
    // drag (axis-aligned bounds centers can otherwise drift slightly as rotated boxes reshape).
    if (m_active && !m_startObjects.empty() && m_dragTool != GizmoTool::Translate) {
        target.position = m_startPos;
    }

    auto captureStartObjects = [&]() {
        m_startObjects.clear();
        if (target.isMultiObject()) {
            m_startObjects.reserve(target.objects.size());
            for (const scene::SceneObject* obj : target.objects) {
                m_startObjects.push_back(StartObjectState{
                    obj->id,
                    obj->transform,
                    obj->transform.modelMatrix(),
                });
            }
            m_dragUndoLabel = "Transform " + std::to_string(m_startObjects.size()) + " Objects";
        } else {
            m_dragUndoLabel = "Transform";
        }
    };

    const float aspect = ctx.imageSize.x / ctx.imageSize.y;
    const glm::mat4 view = ctx.camera.viewMatrix();
    const glm::mat4 proj = ctx.camera.projectionMatrixZO(aspect);
    const glm::mat4 vp = proj * view;

    auto project = [&](const glm::vec3& worldPt, ImVec2& outPt) noexcept -> bool {
        const glm::vec4 clip = vp * glm::vec4{worldPt, 1.0f};
        if (!ctx.isOrtho && clip.w <= 1e-4f) {
            return false;
        }
        if (std::abs(clip.w) < 1e-6f) {
            return false;
        }
        const glm::vec3 ndc = glm::vec3{clip} / clip.w;
        outPt = ImVec2(ctx.imageMin.x + (ndc.x * 0.5f + 0.5f) * ctx.imageSize.x,
                       ctx.imageMin.y + (0.5f - ndc.y * 0.5f) * ctx.imageSize.y);
        return true;
    };

    ImVec2 centerScreen{};
    if (!project(target.position, centerScreen)) {
        return false;
    }

    // Compute world-space radius corresponding to a clean, constant screen-space handle size.
    const float desiredScreenRadius =
        std::clamp(std::min(ctx.imageSize.x, ctx.imageSize.y) * 0.165f, 44.0f, 82.0f);
    const glm::vec3 camForward = ctx.camera.forward();
    float worldRadius = 1.0f;
    if (ctx.isOrtho) {
        const float worldPerPx = (2.0f * ctx.camera.orthoHalfHeight) / ctx.imageSize.y;
        worldRadius = std::max(1e-3f, desiredScreenRadius * worldPerPx);
    } else {
        const float depth =
            std::max(0.1f, glm::dot(target.position - ctx.camera.position, camForward));
        const float fovRad = std::clamp(ctx.camera.fovYDeg, 1.0f, 179.0f) * core::kDegToRad;
        const float worldPerPx = (2.0f * depth * std::tan(0.5f * fovRad)) / ctx.imageSize.y;
        worldRadius = std::max(1e-3f, desiredScreenRadius * worldPerPx);
    }

    const bool ownsDrag = m_active && (m_ownerSlot == ctx.slot);
    const bool useLocalBasis =
        (settings.tool == GizmoTool::Scale) || (settings.space == GizmoSpace::Local);

    // Orthonormal gizmo basis axes (frozen during an active drag so handles never flip mid-drag).
    std::array<glm::vec3, 3> axes = {{
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
    }};
    if (ownsDrag) {
        axes[0] = m_dragAxes[0];
        axes[1] = m_dragAxes[1];
        axes[2] = m_dragAxes[2];
    } else if (useLocalBasis) {
        const glm::mat3 rotMat = glm::mat3_cast(target.rotationQuat);
        axes[0] = glm::normalize(rotMat[0]);
        axes[1] = glm::normalize(rotMat[1]);
        axes[2] = glm::normalize(rotMat[2]);
    }

    // View direction from gizmo center toward camera (for orienting plane squares & culling arcs).
    const glm::vec3 toCamera =
        ctx.isOrtho ? (-camForward) : glm::normalize(ctx.camera.position - target.position);

    // Flip signs for perspective plane handles so they face the camera cleanly (not hidden behind).
    std::array<float, 3> axisSign = {1.0f, 1.0f, 1.0f};
    if (!ctx.isOrtho && settings.tool != GizmoTool::Rotate) {
        for (int i = 0; i < 3; ++i) {
            if (glm::dot(axes[static_cast<size_t>(i)], toCamera) < -0.15f) {
                axisSign[static_cast<size_t>(i)] = -1.0f;
            }
        }
    }

    const ImGuiIO& io = ImGui::GetIO();
    const glm::vec2 mousePos{io.MousePos.x, io.MousePos.y};
    const glm::vec2 centerVec{centerScreen.x, centerScreen.y};
    const glm::vec2 mouseUv{
        (io.MousePos.x - ctx.imageMin.x) / ctx.imageSize.x,
        (io.MousePos.y - ctx.imageMin.y) / ctx.imageSize.y,
    };
    const core::Ray mouseRay = ctx.camera.screenPointToRay(mouseUv, aspect);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(
        ImVec2(ctx.imageMin.x, ctx.imageMin.y),
        ImVec2(ctx.imageMin.x + ctx.imageSize.x, ctx.imageMin.y + ctx.imageSize.y), true);

    bool changed = false;

    // =========================================================================
    // TRANSLATE & SCALE (Share the exact same sharp shafts, plane squares & center handle)
    // =========================================================================
    if (settings.tool == GizmoTool::Translate || settings.tool == GizmoTool::Scale) {
        const bool isTranslate = (settings.tool == GizmoTool::Translate);

        // Determine visible axes (in Ortho views, hide any axis pointing straight into the camera).
        std::array<bool, 3> axisVisible = {true, true, true};
        std::array<ImVec2, 3> axisTip{};
        std::array<glm::vec2, 3> axisDir2D{};
        for (int i = 0; i < 3; ++i) {
            if (ctx.isOrtho &&
                std::abs(glm::dot(axes[static_cast<size_t>(i)], camForward)) > 0.94f) {
                axisVisible[static_cast<size_t>(i)] = false;
                continue;
            }
            const glm::vec3 worldTip =
                target.position +
                axes[static_cast<size_t>(i)] * (axisSign[static_cast<size_t>(i)] * worldRadius);
            if (!project(worldTip, axisTip[static_cast<size_t>(i)])) {
                axisVisible[static_cast<size_t>(i)] = false;
                continue;
            }
            const glm::vec2 delta{axisTip[static_cast<size_t>(i)].x - centerScreen.x,
                                  axisTip[static_cast<size_t>(i)].y - centerScreen.y};
            const float len = glm::length(delta);
            if (len < 12.0f) {
                axisVisible[static_cast<size_t>(i)] = false;
                continue;
            }
            axisDir2D[static_cast<size_t>(i)] = delta / len;
        }

        // Build translucent 2D plane squares (Plane i has normal = axis i, spans axes (i+1)%3 and
        // (i+2)%3).
        struct PlaneQuad {
            bool visible = false;
            int axisA = 0;
            int axisB = 1;
            std::array<ImVec2, 4> corners{};
        };
        std::array<PlaneQuad, 3> planes{};
        for (int n = 0; n < 3; ++n) {
            const int a = (n + 1) % 3;
            const int b = (n + 2) % 3;
            if (!axisVisible[static_cast<size_t>(a)] || !axisVisible[static_cast<size_t>(b)]) {
                continue;
            }
            // Hide planes viewed nearly edge-on in Perspective.
            if (!ctx.isOrtho &&
                std::abs(glm::dot(axes[static_cast<size_t>(n)], toCamera)) < 0.14f) {
                continue;
            }
            const glm::vec3 va =
                axes[static_cast<size_t>(a)] * (axisSign[static_cast<size_t>(a)] * worldRadius);
            const glm::vec3 vb =
                axes[static_cast<size_t>(b)] * (axisSign[static_cast<size_t>(b)] * worldRadius);
            PlaneQuad pq{};
            pq.axisA = a;
            pq.axisB = b;
            if (project(target.position + va * kPlaneMinFrac + vb * kPlaneMinFrac, pq.corners[0]) &&
                project(target.position + va * kPlaneMaxFrac + vb * kPlaneMinFrac, pq.corners[1]) &&
                project(target.position + va * kPlaneMaxFrac + vb * kPlaneMaxFrac, pq.corners[2]) &&
                project(target.position + va * kPlaneMinFrac + vb * kPlaneMaxFrac, pq.corners[3])) {
                pq.visible = true;
            }
            planes[static_cast<size_t>(n)] = pq;
        }

        // Hit-test priority: Center circle -> 2D Plane squares -> Axis shafts/tips.
        HandleKind hovered = HandleKind::None;
        if (ctx.allowInteraction && !m_active) {
            if (glm::length(mousePos - centerVec) <= kCenterRadiusPx + 5.0f) {
                hovered = HandleKind::Center;
            }
            if (hovered == HandleKind::None) {
                for (int n = 0; n < 3; ++n) {
                    if (planes[static_cast<size_t>(n)].visible &&
                        pointInOrNearConvexQuad(mousePos, planes[static_cast<size_t>(n)].corners)) {
                        hovered =
                            static_cast<HandleKind>(static_cast<int>(HandleKind::PlaneYZ) + n);
                        break;
                    }
                }
            }
            if (hovered == HandleKind::None) {
                float bestDist = 11.0f;
                for (int i = 0; i < 3; ++i) {
                    if (!axisVisible[static_cast<size_t>(i)]) {
                        continue;
                    }
                    const glm::vec2 segStart =
                        centerVec + axisDir2D[static_cast<size_t>(i)] * (kCenterRadiusPx + 2.0f);
                    const glm::vec2 segEnd{axisTip[static_cast<size_t>(i)].x,
                                           axisTip[static_cast<size_t>(i)].y};
                    const float dist = pointToSegmentDist(mousePos, segStart, segEnd);
                    if (dist <= bestDist) {
                        bestDist = dist;
                        hovered = static_cast<HandleKind>(static_cast<int>(HandleKind::AxisX) + i);
                    }
                }
            }
        }

        outHovered = ownsDrag || (hovered != HandleKind::None);

        // Begin drag (`ctx.allowInteraction` already guarantees the viewport image canvas is the
        // hovered ImGui target with no occluding widget/popup, so never block on previous-frame
        // `HoveredIdPreviousFrame` or ImGui's window-background `MoveId`).
        if (hovered != HandleKind::None && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            m_active = true;
            m_ownerSlot = ctx.slot;
            m_dragTool = settings.tool;
            m_dragHandle = hovered;
            m_preDragSnapshot = scene;
            captureStartObjects();
            m_startPos = target.position;
            m_startQuat = target.rotationQuat;
            m_startEulerDeg = target.eulerDeg;
            m_startScale = target.scale;
            m_startCamForward = target.camForward;
            m_startCamDist = target.camDist;
            m_dragAxes[0] = axes[0];
            m_dragAxes[1] = axes[1];
            m_dragAxes[2] = axes[2];
            m_dragCenterScreen = centerVec;
            m_dragStartMouse = mousePos;
            m_dragLengthPx = desiredScreenRadius;
            m_dragPlaneValid = false;

            if (isTranslate) {
                if (hovered >= HandleKind::AxisX && hovered <= HandleKind::AxisZ) {
                    const int idx = static_cast<int>(hovered) - static_cast<int>(HandleKind::AxisX);
                    const glm::vec3 axis = axes[static_cast<size_t>(idx)];
                    const glm::vec3 side = glm::cross(axis, toCamera);
                    const float sideLen = glm::length(side);
                    m_dragPlaneNormal =
                        (sideLen > 1e-4f) ? glm::normalize(glm::cross(side, axis)) : toCamera;
                } else if (hovered >= HandleKind::PlaneYZ && hovered <= HandleKind::PlaneXY) {
                    const int n = static_cast<int>(hovered) - static_cast<int>(HandleKind::PlaneYZ);
                    m_dragPlaneNormal = axes[static_cast<size_t>(n)];
                } else {
                    m_dragPlaneNormal = -camForward;
                }
                m_dragPlaneValid = intersectRayPlaneSafe(mouseRay, m_startPos, m_dragPlaneNormal,
                                                         m_dragPlaneHitStart, 0.02f);
            } else {
                // Scale drag 2D direction (axisDir2D already points outward toward the drawn tip)
                if (hovered >= HandleKind::AxisX && hovered <= HandleKind::AxisZ) {
                    const int idx = static_cast<int>(hovered) - static_cast<int>(HandleKind::AxisX);
                    m_dragDir2D = axisDir2D[static_cast<size_t>(idx)];
                } else if (hovered >= HandleKind::PlaneYZ && hovered <= HandleKind::PlaneXY) {
                    const int n = static_cast<int>(hovered) - static_cast<int>(HandleKind::PlaneYZ);
                    const int a = (n + 1) % 3;
                    const int b = (n + 2) % 3;
                    const glm::vec2 sum =
                        axisDir2D[static_cast<size_t>(a)] + axisDir2D[static_cast<size_t>(b)];
                    const float sLen = glm::length(sum);
                    m_dragDir2D = (sLen > 1e-3f) ? (sum / sLen) : glm::vec2{0.7071f, -0.7071f};
                } else {
                    m_dragDir2D = glm::vec2{0.70710678f, -0.70710678f};
                }
            }
            outHovered = true;
        }

        // Update active drag
        float activeScaleFactor = 1.0f;
        glm::vec3 multiScaleFactor{1.0f};
        glm::vec3 translateDelta{0.0f};
        if (m_active && m_ownerSlot == ctx.slot && m_dragTool == settings.tool) {
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                m_active = false;
                m_dragHandle = HandleKind::None;
                commitDragUndo(scene, undoStack);
            } else if (isTranslate) {
                glm::vec3 hitNow{};
                if (m_dragPlaneValid &&
                    intersectRayPlaneSafe(mouseRay, m_startPos, m_dragPlaneNormal, hitNow, 0.04f)) {
                    glm::vec3 rawDelta = hitNow - m_dragPlaneHitStart;
                    if (m_dragHandle >= HandleKind::AxisX && m_dragHandle <= HandleKind::AxisZ) {
                        const int idx =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::AxisX);
                        const glm::vec3 axis = m_dragAxes[idx];
                        float dist = glm::dot(rawDelta, axis);
                        dist = snapValue(dist, settings.translateSnap, settings.snapEnabled);
                        translateDelta = axis * dist;
                    } else if (m_dragHandle >= HandleKind::PlaneYZ &&
                               m_dragHandle <= HandleKind::PlaneXY) {
                        const int n =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::PlaneYZ);
                        const int a = (n + 1) % 3;
                        const int b = (n + 2) % 3;
                        float da = snapValue(glm::dot(rawDelta, m_dragAxes[a]),
                                             settings.translateSnap, settings.snapEnabled);
                        float db = snapValue(glm::dot(rawDelta, m_dragAxes[b]),
                                             settings.translateSnap, settings.snapEnabled);
                        translateDelta = m_dragAxes[a] * da + m_dragAxes[b] * db;
                    } else {
                        if (settings.snapEnabled) {
                            rawDelta.x = snapValue(rawDelta.x, settings.translateSnap, true);
                            rawDelta.y = snapValue(rawDelta.y, settings.translateSnap, true);
                            rawDelta.z = snapValue(rawDelta.z, settings.translateSnap, true);
                        }
                        translateDelta = rawDelta;
                    }

                    const glm::vec3 nextPos = m_startPos + translateDelta;
                    if (!m_startObjects.empty()) {
                        for (const StartObjectState& st : m_startObjects) {
                            if (auto* obj = scene.findObject(st.id)) {
                                const glm::vec3 objNextPos = st.transform.position + translateDelta;
                                if (obj->transform.position != objNextPos) {
                                    obj->transform.position = objNextPos;
                                    changed = true;
                                }
                            }
                        }
                    } else if (target.object != nullptr) {
                        if (target.object->transform.position != nextPos) {
                            target.object->transform.position = nextPos;
                            changed = true;
                        }
                    } else if (target.light != nullptr) {
                        if (target.light->transform.position != nextPos) {
                            target.light->transform.position = nextPos;
                            changed = true;
                        }
                    } else if (target.isRenderCamera) {
                        scene::Camera& rc = scene.renderCamera();
                        if (rc.position != nextPos) {
                            const glm::vec3 step = nextPos - rc.position;
                            rc.position = nextPos;
                            rc.target += step;
                            changed = true;
                        }
                    }
                }
            } else {
                // Smooth C^1-continuous Scale drag (constant screen-size gizmo, zero explosion)
                const glm::vec2 mouseDelta = mousePos - m_dragStartMouse;
                const float normDelta =
                    glm::dot(mouseDelta, m_dragDir2D) / std::max(m_dragLengthPx, 20.0f);
                activeScaleFactor =
                    (normDelta >= 0.0f) ? (1.0f + normDelta) : std::exp(std::max(normDelta, -6.0f));
                activeScaleFactor = std::clamp(activeScaleFactor, 0.01f, 100.0f);

                if (!m_startObjects.empty()) {
                    const float snappedFactor = std::clamp(
                        snapValue(activeScaleFactor, settings.scaleSnap, settings.snapEnabled),
                        0.01f, 100.0f);
                    glm::vec3 factor{1.0f};
                    if (m_dragHandle >= HandleKind::AxisX && m_dragHandle <= HandleKind::AxisZ) {
                        const int idx =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::AxisX);
                        factor[idx] = snappedFactor;
                    } else if (m_dragHandle >= HandleKind::PlaneYZ &&
                               m_dragHandle <= HandleKind::PlaneXY) {
                        const int n =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::PlaneYZ);
                        const int a = (n + 1) % 3;
                        const int b = (n + 2) % 3;
                        factor[a] = snappedFactor;
                        factor[b] = snappedFactor;
                    } else {
                        factor = glm::vec3{snappedFactor};
                    }
                    factor = glm::clamp(factor, glm::vec3{0.01f}, glm::vec3{100.0f});
                    multiScaleFactor = factor;

                    const bool isUniform = (m_dragHandle == HandleKind::Center) ||
                                           (factor.x == factor.y && factor.y == factor.z);
                    const glm::mat4 pivotScaleM =
                        isUniform ? glm::mat4{1.0f}
                                  : (glm::translate(glm::mat4{1.0f}, m_startPos) *
                                     glm::scale(glm::mat4{1.0f}, factor) *
                                     glm::translate(glm::mat4{1.0f}, -m_startPos));

                    for (const StartObjectState& st : m_startObjects) {
                        if (auto* obj = scene.findObject(st.id)) {
                            core::Transform nextTf = st.transform;
                            if (isUniform) {
                                nextTf.position =
                                    m_startPos + (st.transform.position - m_startPos) * factor.x;
                                nextTf.scale = st.transform.safeScale() * factor.x;
                                nextTf.scale = nextTf.safeScale();
                            } else {
                                const glm::mat4 worldM = pivotScaleM * st.modelMatrix;
                                nextTf = core::Transform::fromMatrix(worldM);
                            }
                            if (obj->transform != nextTf) {
                                obj->transform = nextTf;
                                changed = true;
                            }
                        }
                    }
                } else {
                    glm::vec3 nextScale = m_startScale;
                    if (m_dragHandle >= HandleKind::AxisX && m_dragHandle <= HandleKind::AxisZ) {
                        const int idx =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::AxisX);
                        nextScale[idx] = snapValue(m_startScale[idx] * activeScaleFactor,
                                                   settings.scaleSnap, settings.snapEnabled);
                    } else if (m_dragHandle >= HandleKind::PlaneYZ &&
                               m_dragHandle <= HandleKind::PlaneXY) {
                        const int n =
                            static_cast<int>(m_dragHandle) - static_cast<int>(HandleKind::PlaneYZ);
                        const int a = (n + 1) % 3;
                        const int b = (n + 2) % 3;
                        nextScale[a] = snapValue(m_startScale[a] * activeScaleFactor,
                                                 settings.scaleSnap, settings.snapEnabled);
                        nextScale[b] = snapValue(m_startScale[b] * activeScaleFactor,
                                                 settings.scaleSnap, settings.snapEnabled);
                    } else {
                        nextScale = glm::vec3{
                            snapValue(m_startScale.x * activeScaleFactor, settings.scaleSnap,
                                      settings.snapEnabled),
                            snapValue(m_startScale.y * activeScaleFactor, settings.scaleSnap,
                                      settings.snapEnabled),
                            snapValue(m_startScale.z * activeScaleFactor, settings.scaleSnap,
                                      settings.snapEnabled),
                        };
                    }

                    core::Transform* tf = target.object
                                              ? &target.object->transform
                                              : (target.light ? &target.light->transform : nullptr);
                    if (tf != nullptr) {
                        core::Transform tmp = *tf;
                        tmp.scale = nextScale;
                        nextScale = tmp.safeScale();
                        if (tf->scale != nextScale) {
                            tf->scale = nextScale;
                            changed = true;
                        }
                    }
                }
            }
        }

        const bool draggingThis = m_active && (m_ownerSlot == ctx.slot);
        const HandleKind activeHandle = draggingThis ? m_dragHandle : hovered;

        // Re-project center & tips after any same-frame translate mutation so drawing has 0 lag.
        if (changed && isTranslate) {
            target = resolveTarget(scene, selection);
            (void)project(target.position, centerScreen);
            for (int i = 0; i < 3; ++i) {
                if (axisVisible[static_cast<size_t>(i)]) {
                    (void)project(target.position +
                                      axes[static_cast<size_t>(i)] *
                                          (axisSign[static_cast<size_t>(i)] * worldRadius),
                                  axisTip[static_cast<size_t>(i)]);
                }
            }
            for (int n = 0; n < 3; ++n) {
                if (planes[static_cast<size_t>(n)].visible) {
                    const int a = planes[static_cast<size_t>(n)].axisA;
                    const int b = planes[static_cast<size_t>(n)].axisB;
                    const glm::vec3 va = axes[static_cast<size_t>(a)] *
                                         (axisSign[static_cast<size_t>(a)] * worldRadius);
                    const glm::vec3 vb = axes[static_cast<size_t>(b)] *
                                         (axisSign[static_cast<size_t>(b)] * worldRadius);
                    (void)project(target.position + va * kPlaneMinFrac + vb * kPlaneMinFrac,
                                  planes[static_cast<size_t>(n)].corners[0]);
                    (void)project(target.position + va * kPlaneMaxFrac + vb * kPlaneMinFrac,
                                  planes[static_cast<size_t>(n)].corners[1]);
                    (void)project(target.position + va * kPlaneMaxFrac + vb * kPlaneMaxFrac,
                                  planes[static_cast<size_t>(n)].corners[2]);
                    (void)project(target.position + va * kPlaneMinFrac + vb * kPlaneMaxFrac,
                                  planes[static_cast<size_t>(n)].corners[3]);
                }
            }
        }

        // Draw Translate origin-to-destination reference line while dragging
        if (draggingThis && isTranslate) {
            ImVec2 startScreen{};
            if (project(m_startPos, startScreen)) {
                drawList->AddCircle(startScreen, 5.5f, kRefLine, 24, 1.5f);
                drawList->AddLine(startScreen, centerScreen, kRefLine, 1.8f);
            }
        }

        // 1. Draw translucent 2D plane squares
        for (int n = 0; n < 3; ++n) {
            const auto& pq = planes[static_cast<size_t>(n)];
            if (!pq.visible) {
                continue;
            }
            const HandleKind hk =
                static_cast<HandleKind>(static_cast<int>(HandleKind::PlaneYZ) + n);
            if (draggingThis && activeHandle != hk && activeHandle != HandleKind::Center) {
                continue;
            }
            const bool isAct = (activeHandle == hk || activeHandle == HandleKind::Center);
            const ImU32 fill = planeFillColor(n, isAct, ctx.allowInteraction);
            const ImU32 border = axisColor(n, isAct, ctx.allowInteraction);
            drawList->AddConvexPolyFilled(pq.corners.data(), 4, fill);
            drawList->AddPolyline(pq.corners.data(), 4, border, ImDrawFlags_Closed, 1.5f);
        }

        // 2. Draw crisp colored shafts + arrowheads (Move) or square cube-caps (Scale)
        for (int i = 0; i < 3; ++i) {
            if (!axisVisible[static_cast<size_t>(i)]) {
                continue;
            }
            const HandleKind hk = static_cast<HandleKind>(static_cast<int>(HandleKind::AxisX) + i);
            const bool axisUsedByPlane =
                (activeHandle >= HandleKind::PlaneYZ && activeHandle <= HandleKind::PlaneXY) &&
                ((static_cast<int>(activeHandle) - static_cast<int>(HandleKind::PlaneYZ)) != i);
            if (draggingThis && activeHandle != hk && !axisUsedByPlane &&
                activeHandle != HandleKind::Center) {
                continue;
            }
            const bool isAct =
                (activeHandle == hk) ||
                (draggingThis && (axisUsedByPlane || activeHandle == HandleKind::Center));
            const ImU32 col = axisColor(i, isAct, ctx.allowInteraction);
            const float thickness = isAct ? kAxisActiveThickness : kAxisThickness;
            const glm::vec2 dir = axisDir2D[static_cast<size_t>(i)];
            const glm::vec2 perp{-dir.y, dir.x};
            const ImVec2 tip = axisTip[static_cast<size_t>(i)];
            const ImVec2 shaftStart(centerScreen.x + dir.x * (kCenterRadiusPx + 1.0f),
                                    centerScreen.y + dir.y * (kCenterRadiusPx + 1.0f));

            if (isTranslate) {
                const ImVec2 arrowBase(tip.x - dir.x * kArrowLenPx, tip.y - dir.y * kArrowLenPx);
                drawList->AddLine(shaftStart, arrowBase, col, thickness);
                const ImVec2 pL(arrowBase.x + perp.x * kArrowHalfWidthPx,
                                arrowBase.y + perp.y * kArrowHalfWidthPx);
                const ImVec2 pR(arrowBase.x - perp.x * kArrowHalfWidthPx,
                                arrowBase.y - perp.y * kArrowHalfWidthPx);
                drawList->AddTriangleFilled(tip, pL, pR, col);
            } else {
                const ImVec2 shaftEnd(tip.x - dir.x * kScaleCapHalfPx,
                                      tip.y - dir.y * kScaleCapHalfPx);
                drawList->AddLine(shaftStart, shaftEnd, col, thickness);
                // Oriented square cube-cap aligned cleanly with the axis direction
                const glm::vec2 t{tip.x, tip.y};
                const glm::vec2 d = dir * kScaleCapHalfPx;
                const glm::vec2 p = perp * kScaleCapHalfPx;
                const std::array<ImVec2, 4> cap = {{
                    ImVec2(t.x - d.x - p.x, t.y - d.y - p.y),
                    ImVec2(t.x + d.x - p.x, t.y + d.y - p.y),
                    ImVec2(t.x + d.x + p.x, t.y + d.y + p.y),
                    ImVec2(t.x - d.x + p.x, t.y - d.y + p.y),
                }};
                drawList->AddConvexPolyFilled(cap.data(), 4, col);
            }
        }

        // 3. Draw crisp center handle (white circle for Move, white square for Scale)
        const bool centerAct = (activeHandle == HandleKind::Center);
        const ImU32 centerCol =
            centerAct ? kHighlight : (ctx.allowInteraction ? kWhite : kInactive);
        if (isTranslate) {
            drawList->AddCircleFilled(centerScreen, kCenterRadiusPx, centerCol, 24);
        } else {
            drawList->AddRectFilled(
                ImVec2(centerScreen.x - kCenterRadiusPx, centerScreen.y - kCenterRadiusPx),
                ImVec2(centerScreen.x + kCenterRadiusPx, centerScreen.y + kCenterRadiusPx),
                centerCol, 1.0f);
        }

        // 4. Crisp white-with-shadow numeric readout during active drag
        if (draggingThis) {
            char readout[80]{};
            if (isTranslate) {
                const glm::vec3 d = target.position - m_startPos;
                if (m_dragHandle == HandleKind::AxisX) {
                    std::snprintf(readout, sizeof(readout), "X: %+.2f", d.x);
                } else if (m_dragHandle == HandleKind::AxisY) {
                    std::snprintf(readout, sizeof(readout), "Y: %+.2f", d.y);
                } else if (m_dragHandle == HandleKind::AxisZ) {
                    std::snprintf(readout, sizeof(readout), "Z: %+.2f", d.z);
                } else if (m_dragHandle == HandleKind::PlaneYZ) {
                    std::snprintf(readout, sizeof(readout), "Y: %+.2f  Z: %+.2f", d.y, d.z);
                } else if (m_dragHandle == HandleKind::PlaneXZ) {
                    std::snprintf(readout, sizeof(readout), "X: %+.2f  Z: %+.2f", d.x, d.z);
                } else if (m_dragHandle == HandleKind::PlaneXY) {
                    std::snprintf(readout, sizeof(readout), "X: %+.2f  Y: %+.2f", d.x, d.y);
                } else {
                    std::snprintf(readout, sizeof(readout), "X: %+.2f  Y: %+.2f  Z: %+.2f", d.x,
                                  d.y, d.z);
                }
            } else {
                const glm::vec3 s =
                    !m_startObjects.empty()
                        ? multiScaleFactor
                        : (target.object
                               ? target.object->transform.scale
                               : (target.light ? target.light->transform.scale : glm::vec3{1.0f}));
                if (m_dragHandle == HandleKind::AxisX) {
                    std::snprintf(readout, sizeof(readout), "X: %.2f", s.x);
                } else if (m_dragHandle == HandleKind::AxisY) {
                    std::snprintf(readout, sizeof(readout), "Y: %.2f", s.y);
                } else if (m_dragHandle == HandleKind::AxisZ) {
                    std::snprintf(readout, sizeof(readout), "Z: %.2f", s.z);
                } else if (m_dragHandle == HandleKind::PlaneYZ) {
                    std::snprintf(readout, sizeof(readout), "Y: %.2f  Z: %.2f", s.y, s.z);
                } else if (m_dragHandle == HandleKind::PlaneXZ) {
                    std::snprintf(readout, sizeof(readout), "X: %.2f  Z: %.2f", s.x, s.z);
                } else if (m_dragHandle == HandleKind::PlaneXY) {
                    std::snprintf(readout, sizeof(readout), "X: %.2f  Y: %.2f", s.x, s.y);
                } else {
                    const float uniformFactor =
                        !m_startObjects.empty() ? multiScaleFactor.x : activeScaleFactor;
                    std::snprintf(readout, sizeof(readout), "XYZ: %.2fx", uniformFactor);
                }
            }
            drawShadowText(drawList, ImVec2(centerScreen.x + 14.0f, centerScreen.y + 14.0f),
                           readout);
        }

        drawList->PopClipRect();
        return changed;
    }

    // =========================================================================
    // ROTATE (Unified sharp rings in BOTH Perspective and Top/Front/Right Ortho!)
    // =========================================================================
    const bool orthoWorldRotate =
        ctx.isOrtho && (settings.space == GizmoSpace::World || target.isMultiObject());
    const float ringWorldRadius = worldRadius * 1.05f;
    const float outerScreenRingRadius = desiredScreenRadius * 1.15f;

    // Build exact 2D screen polylines for each visible ring so drawn geometry == hit geometry.
    struct RingGeometry {
        bool visible = false;
        int axisIndex = 0; // 0=X, 1=Y, 2=Z
        glm::vec3 axisWorld{0.0f, 1.0f, 0.0f};
        std::vector<std::vector<ImVec2>> runs; // Connected visible front-hemisphere polyline runs
    };
    std::array<RingGeometry, 3> rings{};

    if (orthoWorldRotate) {
        // Single full 360-degree in-plane ring matching the ortho view axis
        int inPlaneAxis = 1; // Top (XZ) -> Y
        if (ctx.gridPlane == gfx::GridPlane::XY) {
            inPlaneAxis = 2; // Front -> Z
        } else if (ctx.gridPlane == gfx::GridPlane::YZ) {
            inPlaneAxis = 0; // Right -> X
        }
        RingGeometry& rg = rings[static_cast<size_t>(inPlaneAxis)];
        rg.visible = true;
        rg.axisIndex = inPlaneAxis;
        rg.axisWorld = axes[static_cast<size_t>(inPlaneAxis)];
        constexpr int kSegs = 64;
        std::vector<ImVec2> pts;
        pts.reserve(kSegs + 1);
        for (int s = 0; s <= kSegs; ++s) {
            const float a = (2.0f * core::kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
            pts.emplace_back(centerScreen.x + std::cos(a) * desiredScreenRadius,
                             centerScreen.y + std::sin(a) * desiredScreenRadius);
        }
        rg.runs.push_back(std::move(pts));
    } else {
        // 3D X/Y/Z front-hemisphere arcs (Perspective or Ortho Local)
        constexpr int kSegs = 72;
        for (int i = 0; i < 3; ++i) {
            const glm::vec3 n = axes[static_cast<size_t>(i)];
            const glm::vec3 u = axes[static_cast<size_t>((i + 1) % 3)];
            const glm::vec3 v = axes[static_cast<size_t>((i + 2) % 3)];

            RingGeometry& rg = rings[static_cast<size_t>(i)];
            rg.axisIndex = i;
            rg.axisWorld = n;

            std::vector<ImVec2> currentRun;
            for (int s = 0; s <= kSegs; ++s) {
                const float a =
                    (2.0f * core::kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
                const glm::vec3 dir = u * std::cos(a) + v * std::sin(a);
                // Show front hemisphere facing camera (full circle when ring is face-on)
                const bool frontFacing = (std::abs(glm::dot(n, toCamera)) > 0.92f) ||
                                         (glm::dot(dir, toCamera) >= -0.05f);
                ImVec2 pt{};
                if (frontFacing && project(target.position + dir * ringWorldRadius, pt)) {
                    currentRun.push_back(pt);
                } else if (currentRun.size() >= 2u) {
                    rg.runs.push_back(std::move(currentRun));
                    currentRun.clear();
                } else {
                    currentRun.clear();
                }
            }
            if (currentRun.size() >= 2u) {
                rg.runs.push_back(std::move(currentRun));
            }
            rg.visible = !rg.runs.empty();
        }
    }

    // Hit-test exact drawn ring polylines (X/Y/Z first, then outer white screen-roll ring).
    HandleKind hovered = HandleKind::None;
    if (ctx.allowInteraction && !m_active) {
        float bestDist = orthoWorldRotate ? 12.0f : 10.0f;
        for (int i = 0; i < 3; ++i) {
            const auto& rg = rings[static_cast<size_t>(i)];
            if (!rg.visible) {
                continue;
            }
            for (const auto& run : rg.runs) {
                for (size_t k = 1; k < run.size(); ++k) {
                    const float d =
                        pointToSegmentDist(mousePos, glm::vec2{run[k - 1].x, run[k - 1].y},
                                           glm::vec2{run[k].x, run[k].y});
                    if (d <= bestDist) {
                        bestDist = d;
                        hovered = static_cast<HandleKind>(static_cast<int>(HandleKind::AxisX) + i);
                    }
                }
            }
        }
        if (hovered == HandleKind::None && !orthoWorldRotate) {
            const float distToCenter = glm::length(mousePos - centerVec);
            if (std::abs(distToCenter - outerScreenRingRadius) <= 9.0f) {
                hovered = HandleKind::Center; // Outer white screen-roll ring
            }
        }
    }

    outHovered = ownsDrag || (hovered != HandleKind::None);

    // Begin rotation drag (`ctx.allowInteraction` already guarantees clean viewport canvas hover).
    if (hovered != HandleKind::None && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        m_active = true;
        m_ownerSlot = ctx.slot;
        m_dragTool = GizmoTool::Rotate;
        m_dragHandle = hovered;
        m_preDragSnapshot = scene;
        captureStartObjects();
        m_startPos = target.position;
        m_startQuat = target.rotationQuat;
        m_startEulerDeg = target.eulerDeg;
        m_startScale = target.scale;
        m_startCamForward = target.camForward;
        m_startCamDist = target.camDist;
        m_dragAxes[0] = axes[0];
        m_dragAxes[1] = axes[1];
        m_dragAxes[2] = axes[2];
        m_dragCenterScreen = centerVec;
        m_rotAccumRad = 0.0f;

        if (hovered == HandleKind::Center) {
            m_rotAxisWorld = -camForward;
            m_rotUse3DPlane = false;
        } else {
            const int idx = static_cast<int>(hovered) - static_cast<int>(HandleKind::AxisX);
            m_rotAxisWorld = axes[static_cast<size_t>(idx)];
            // Use 3D ray-plane angle when ring isn't edge-on; fall back to clean 2D screen angle
            // in ortho-world or nearly edge-on perspectives so dragging never jumps.
            glm::vec3 hit{};
            if (!orthoWorldRotate && std::abs(glm::dot(m_rotAxisWorld, toCamera)) > 0.20f &&
                intersectRayPlaneSafe(mouseRay, m_startPos, m_rotAxisWorld, hit, 0.12f)) {
                const glm::vec3 radial = hit - m_startPos;
                const float rLen = glm::length(radial);
                if (rLen > 1e-4f) {
                    m_rotUse3DPlane = true;
                    m_rotStartVecWorld = radial / rLen;
                    m_rotPrevAngle = 0.0f;
                } else {
                    m_rotUse3DPlane = false;
                }
            } else {
                m_rotUse3DPlane = false;
            }
        }

        const float screenAng = std::atan2(mousePos.y - centerVec.y, mousePos.x - centerVec.x);
        m_rotStartScreenAngle = screenAng;
        if (!m_rotUse3DPlane) {
            m_rotPrevAngle = screenAng;
        }
        outHovered = true;
    }

    // Update active rotation drag
    float appliedWorldRad = 0.0f;
    if (m_active && m_ownerSlot == ctx.slot && m_dragTool == GizmoTool::Rotate) {
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            m_active = false;
            m_dragHandle = HandleKind::None;
            commitDragUndo(scene, undoStack);
        } else {
            if (m_rotUse3DPlane) {
                glm::vec3 hit{};
                if (intersectRayPlaneSafe(mouseRay, m_startPos, m_rotAxisWorld, hit, 0.04f)) {
                    const glm::vec3 radial = hit - m_startPos;
                    const float rLen = glm::length(radial);
                    if (rLen > 1e-4f) {
                        const glm::vec3 vNow = radial / rLen;
                        const glm::vec3 perp =
                            glm::normalize(glm::cross(m_rotAxisWorld, m_rotStartVecWorld));
                        const float ang =
                            std::atan2(glm::dot(vNow, perp), glm::dot(vNow, m_rotStartVecWorld));
                        const float step = wrapAnglePi(ang - m_rotPrevAngle);
                        m_rotAccumRad += step;
                        m_rotPrevAngle = ang;
                    }
                }
                float deg = snapValue(m_rotAccumRad * core::kRadToDeg, settings.rotateSnapDeg,
                                      settings.snapEnabled);
                appliedWorldRad = deg * core::kDegToRad;
            } else {
                const glm::vec2 rel = mousePos - m_dragCenterScreen;
                if (glm::dot(rel, rel) > 4.0f) {
                    const float curAng = std::atan2(rel.y, rel.x);
                    const float step = wrapAnglePi(curAng - m_rotPrevAngle);
                    m_rotAccumRad += step;
                    m_rotPrevAngle = curAng;
                }
                // Screen +Y is downward; match right-handed sign based on whether axis faces
                // camera.
                const float sign = (glm::dot(m_rotAxisWorld, toCamera) >= 0.0f) ? -1.0f : 1.0f;
                float deg = snapValue(sign * m_rotAccumRad * core::kRadToDeg,
                                      settings.rotateSnapDeg, settings.snapEnabled);
                appliedWorldRad = deg * core::kDegToRad;
            }

            if (std::abs(appliedWorldRad) > 1e-6f || settings.snapEnabled) {
                const glm::quat qDelta = glm::angleAxis(appliedWorldRad, m_rotAxisWorld);
                auto computeNextEuler = [&]() -> glm::vec3 {
                    const float worldDeg = appliedWorldRad * core::kRadToDeg;
                    if (settings.space == GizmoSpace::World) {
                        if (m_dragHandle == HandleKind::AxisY &&
                            std::abs(m_startEulerDeg.x) < 1e-3f &&
                            std::abs(m_startEulerDeg.z) < 1e-3f) {
                            return glm::vec3{0.0f, m_startEulerDeg.y + worldDeg, 0.0f};
                        }
                        if (m_dragHandle == HandleKind::AxisZ &&
                            std::abs(m_startEulerDeg.x) < 1e-3f &&
                            std::abs(m_startEulerDeg.y) < 1e-3f) {
                            return glm::vec3{0.0f, 0.0f, m_startEulerDeg.z + worldDeg};
                        }
                        if (m_dragHandle == HandleKind::AxisX &&
                            std::abs(m_startEulerDeg.y) < 1e-3f &&
                            std::abs(m_startEulerDeg.z) < 1e-3f) {
                            return glm::vec3{m_startEulerDeg.x + worldDeg, 0.0f, 0.0f};
                        }
                    }
                    const glm::quat qNew = glm::normalize(qDelta * m_startQuat);
                    return core::Transform::fromMatrix(glm::mat4_cast(qNew)).rotationDeg;
                };

                if (!m_startObjects.empty()) {
                    for (const StartObjectState& st : m_startObjects) {
                        if (auto* obj = scene.findObject(st.id)) {
                            core::Transform nextTf = st.transform;
                            if (std::abs(appliedWorldRad) > 1e-6f) {
                                const glm::vec3 nextPos =
                                    m_startPos + (qDelta * (st.transform.position - m_startPos));
                                const glm::quat nextQ =
                                    glm::normalize(qDelta * st.transform.rotationQuat());
                                const glm::mat4 nextM =
                                    glm::translate(glm::mat4{1.0f}, nextPos) *
                                    glm::mat4_cast(nextQ) *
                                    glm::scale(glm::mat4{1.0f}, st.transform.safeScale());
                                nextTf = core::Transform::fromMatrix(nextM);
                            }
                            if (obj->transform != nextTf) {
                                obj->transform = nextTf;
                                changed = true;
                            }
                        }
                    }
                } else if (target.object != nullptr) {
                    const glm::vec3 nextEuler = computeNextEuler();
                    if (target.object->transform.rotationDeg != nextEuler) {
                        target.object->transform.rotationDeg = nextEuler;
                        changed = true;
                    }
                } else if (target.light != nullptr) {
                    const glm::vec3 nextEuler = computeNextEuler();
                    if (target.light->transform.rotationDeg != nextEuler) {
                        target.light->transform.rotationDeg = nextEuler;
                        changed = true;
                    }
                } else if (target.isRenderCamera) {
                    scene::Camera& rc = scene.renderCamera();
                    const glm::vec3 newFwd = glm::normalize(qDelta * m_startCamForward);
                    const glm::vec3 newTarget = rc.position + newFwd * m_startCamDist;
                    if (rc.target != newTarget) {
                        rc.target = newTarget;
                        changed = true;
                    }
                }
            }
        }
    }

    const bool draggingThis = m_active && (m_ownerSlot == ctx.slot);
    const HandleKind activeHandle = draggingThis ? m_dragHandle : hovered;

    // 1. Draw translucent orange angle pie sector while actively rotating
    if (draggingThis && std::abs(appliedWorldRad) > 1e-4f) {
        constexpr int kPieSegs = 48;
        const float clampedSweep = std::clamp(appliedWorldRad, -2.0f * core::kPi, 2.0f * core::kPi);
        ImVec2 firstEdge{};
        ImVec2 prevEdge{};
        bool hasFirst = false;

        // Disable per-triangle AA fringes inside the fan so shared radial edges never double-blend
        // into visible spokes; the anti-aliased ring and start/end spokes cap the perimeter
        // cleanly.
        const ImDrawListFlags savedFlags = drawList->Flags;
        drawList->Flags &= ~ImDrawListFlags_AntiAliasedFill;

        if (m_rotUse3DPlane) {
            for (int s = 0; s <= kPieSegs; ++s) {
                const float frac = static_cast<float>(s) / static_cast<float>(kPieSegs);
                const glm::quat q = glm::angleAxis(clampedSweep * frac, m_rotAxisWorld);
                const glm::vec3 worldEdge = m_startPos + (q * m_rotStartVecWorld) * ringWorldRadius;
                ImVec2 edge{};
                if (!project(worldEdge, edge)) {
                    continue;
                }
                if (!hasFirst) {
                    firstEdge = edge;
                    hasFirst = true;
                } else {
                    drawList->AddTriangleFilled(centerScreen, prevEdge, edge, kHighlightFill);
                }
                prevEdge = edge;
            }
        } else {
            const float radiusPx =
                (m_dragHandle == HandleKind::Center) ? outerScreenRingRadius : desiredScreenRadius;
            const float sign = (glm::dot(m_rotAxisWorld, toCamera) >= 0.0f) ? -1.0f : 1.0f;
            const float screenSweep = sign * clampedSweep;
            for (int s = 0; s <= kPieSegs; ++s) {
                const float frac = static_cast<float>(s) / static_cast<float>(kPieSegs);
                const float ang = m_rotStartScreenAngle + screenSweep * frac;
                const ImVec2 edge(centerScreen.x + std::cos(ang) * radiusPx,
                                  centerScreen.y + std::sin(ang) * radiusPx);
                if (!hasFirst) {
                    firstEdge = edge;
                    hasFirst = true;
                } else {
                    drawList->AddTriangleFilled(centerScreen, prevEdge, edge, kHighlightFill);
                }
                prevEdge = edge;
            }
        }

        drawList->Flags = savedFlags;

        if (hasFirst) {
            drawList->AddLine(centerScreen, firstEdge, kHighlight, 1.8f);
            drawList->AddLine(centerScreen, prevEdge, kHighlight, 2.2f);
        }
    }

    // 2. Draw crisp rotation rings (NO bulky halos, matching Translate's clean vector look!)
    for (int i = 0; i < 3; ++i) {
        const auto& rg = rings[static_cast<size_t>(i)];
        if (!rg.visible) {
            continue;
        }
        const HandleKind hk = static_cast<HandleKind>(static_cast<int>(HandleKind::AxisX) + i);
        if (draggingThis && activeHandle != hk) {
            continue;
        }
        const bool isAct = (activeHandle == hk);
        const ImU32 col = axisColor(i, isAct, ctx.allowInteraction);
        const float thick = isAct ? kRingActiveThickness : kRingThickness;
        for (const auto& run : rg.runs) {
            if (run.size() >= 2u) {
                drawList->AddPolyline(run.data(), static_cast<int>(run.size()), col,
                                      ImDrawFlags_None, thick);
            }
        }
    }

    // 3. Draw crisp outer white screen-roll ring in 3D modes
    if (!orthoWorldRotate && (!draggingThis || activeHandle == HandleKind::Center)) {
        const bool isOuterAct = (activeHandle == HandleKind::Center);
        const ImU32 outerCol =
            isOuterAct ? kHighlight : (ctx.allowInteraction ? kWhite : kInactive);
        drawList->AddCircle(centerScreen, outerScreenRingRadius, outerCol, 64,
                            isOuterAct ? kRingActiveThickness : kOuterRingThickness);
    }

    // 4. Crisp white-with-shadow degree readout while actively rotating
    if (draggingThis) {
        const char* axisLabel = "Screen";
        if (m_dragHandle == HandleKind::AxisX) {
            axisLabel = "X";
        } else if (m_dragHandle == HandleKind::AxisY) {
            axisLabel = "Y";
        } else if (m_dragHandle == HandleKind::AxisZ) {
            axisLabel = "Z";
        }
        char readout[48]{};
        std::snprintf(readout, sizeof(readout), "%s: %+.1f deg", axisLabel,
                      appliedWorldRad * core::kRadToDeg);
        drawShadowText(drawList, ImVec2(centerScreen.x + 14.0f, centerScreen.y + 14.0f), readout);
    }

    drawList->PopClipRect();
    return changed;
}

} // namespace rs::editor
