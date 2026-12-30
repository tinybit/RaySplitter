#include "editor/quad_viewport.hpp"

#include "core/math.hpp"
#include "scene/camera.hpp"
#include "scene/light.hpp"
#include "scene/picking.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>

// ImGuizmo requires imgui.h to be included first.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ImGuizmo.h>
#include <utility>

namespace rs::editor {

namespace {

constexpr float kOrthoMinHalfHeight = 0.1f;
constexpr float kOrthoMaxHalfHeight = 200.0f;
constexpr float kOrbitMinDistance = 0.5f;
constexpr float kOrbitMaxDistance = 200.0f;
constexpr float kOrbitMaxPitchDeg = 89.0f;
constexpr float kOrbitSensitivityDegPerPx = 0.35f;
constexpr float kLeftPanDragThresholdPx = 4.0f;
constexpr float kPickMaxDragDistanceSq = kLeftPanDragThresholdPx * kLeftPanDragThresholdPx;

[[nodiscard]] const char* shadingModeLabel(gfx::ShadingMode mode) noexcept {
    switch (mode) {
    case gfx::ShadingMode::Shaded:
        return "Shaded";
    case gfx::ShadingMode::Wireframe:
        return "Wire";
    case gfx::ShadingMode::ShadedWireframe:
        return "Shaded+Wire";
    }
    return "Shaded";
}

[[nodiscard]] gfx::ShadingMode nextShadingMode(gfx::ShadingMode mode) noexcept {
    switch (mode) {
    case gfx::ShadingMode::Shaded:
        return gfx::ShadingMode::Wireframe;
    case gfx::ShadingMode::Wireframe:
        return gfx::ShadingMode::ShadedWireframe;
    case gfx::ShadingMode::ShadedWireframe:
        return gfx::ShadingMode::Shaded;
    }
    return gfx::ShadingMode::Shaded;
}

bool drawToggleButton(const char* label, bool active) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.90f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.18f, 0.40f, 0.74f, 1.0f));
    }
    const bool clicked = ImGui::Button(label);
    if (active) {
        ImGui::PopStyleColor(3);
    }
    return clicked;
}

void drawRenderCameraFramingGuides(ImDrawList* drawList, ImVec2 imageMin, float canvasW,
                                   float canvasH, float viewportAspect,
                                   const scene::RenderSettings& settings) {
    const float targetAspect = std::max(0.01f, settings.aspectRatio());
    float frameW = canvasW;
    float frameH = canvasH;
    if (viewportAspect > targetAspect) {
        frameW = canvasH * targetAspect;
    } else {
        frameH = canvasW / targetAspect;
    }

    const float padX = (canvasW - frameW) * 0.5f;
    const float padY = (canvasH - frameH) * 0.5f;
    const ImVec2 frameMin(imageMin.x + padX, imageMin.y + padY);
    const ImVec2 frameMax(frameMin.x + frameW, frameMin.y + frameH);
    const ImVec2 imageMax(imageMin.x + canvasW, imageMin.y + canvasH);

    // Subtle letterbox/pillarbox dimming outside the WYSIWYG render frame.
    const ImU32 maskCol = IM_COL32(0, 0, 0, 92);
    if (padX > 1.0f) {
        drawList->AddRectFilled(imageMin, ImVec2(frameMin.x, imageMax.y), maskCol);
        drawList->AddRectFilled(ImVec2(frameMax.x, imageMin.y), imageMax, maskCol);
    }
    if (padY > 1.0f) {
        drawList->AddRectFilled(imageMin, ImVec2(imageMax.x, frameMin.y), maskCol);
        drawList->AddRectFilled(ImVec2(frameMin.x, frameMax.y), imageMax, maskCol);
    }

    drawList->AddRect(frameMin, frameMax, IM_COL32(250, 204, 72, 185), 0.0f, 0, 1.5f);

    char resLabel[48]{};
    std::snprintf(resLabel, sizeof(resLabel), "%ux%u", settings.width, settings.height);
    drawList->AddText(ImVec2(frameMin.x + 6.0f, frameMin.y + 4.0f), IM_COL32(250, 214, 102, 220),
                      resLabel);
}

} // namespace

QuadViewport::QuadViewport() {
    resetCameras();
}

void QuadViewport::resetCameras() {
    // Slot 0: Top ortho looking down -Y; up = (0, 0, -1) avoids collinearity with the view axis.
    {
        auto& pane = m_panes[0];
        pane.label = "Top";
        pane.isOrtho = true;
        pane.gridPlane = gfx::GridPlane::XZ;
        pane.shadingMode = gfx::ShadingMode::Shaded;
        pane.showGrid = true;
        pane.lockToRenderCamera = false;
        pane.camera = scene::Camera{};
        pane.camera.projection = scene::ProjectionType::Orthographic;
        pane.camera.position = glm::vec3{0.0f, 50.0f, 0.0f};
        pane.camera.target = glm::vec3{0.0f, 0.0f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 0.0f, -1.0f};
        pane.camera.orthoHalfHeight = 6.0f;
    }

    // Slot 1: Front ortho looking along -Z.
    {
        auto& pane = m_panes[1];
        pane.label = "Front";
        pane.isOrtho = true;
        pane.gridPlane = gfx::GridPlane::XY;
        pane.shadingMode = gfx::ShadingMode::Shaded;
        pane.showGrid = true;
        pane.lockToRenderCamera = false;
        pane.camera = scene::Camera{};
        pane.camera.projection = scene::ProjectionType::Orthographic;
        pane.camera.position = glm::vec3{0.0f, 0.0f, 50.0f};
        pane.camera.target = glm::vec3{0.0f, 0.0f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        pane.camera.orthoHalfHeight = 6.0f;
    }

    // Slot 2: Right ortho looking along -X.
    {
        auto& pane = m_panes[2];
        pane.label = "Right";
        pane.isOrtho = true;
        pane.gridPlane = gfx::GridPlane::YZ;
        pane.shadingMode = gfx::ShadingMode::Shaded;
        pane.showGrid = true;
        pane.lockToRenderCamera = false;
        pane.camera = scene::Camera{};
        pane.camera.projection = scene::ProjectionType::Orthographic;
        pane.camera.position = glm::vec3{50.0f, 0.0f, 0.0f};
        pane.camera.target = glm::vec3{0.0f, 0.0f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        pane.camera.orthoHalfHeight = 6.0f;
    }

    // Slot 3: Free Perspective (toggleable to locked Render Camera).
    {
        auto& pane = m_panes[3];
        pane.label = "Perspective";
        pane.isOrtho = false;
        pane.gridPlane = gfx::GridPlane::XZ;
        pane.shadingMode = gfx::ShadingMode::Shaded;
        pane.showGrid = true;
        pane.lockToRenderCamera = false;
        pane.orbitYawDeg = 35.0f;
        pane.orbitPitchDeg = 25.0f;
        pane.orbitDistance = 9.5f;
        pane.camera = scene::Camera{};
        pane.camera.projection = scene::ProjectionType::Perspective;
        pane.camera.target = glm::vec3{0.0f, 0.6f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        pane.camera.fovYDeg = 45.0f;
        syncPerspectiveOrbitCamera(pane);
    }
}

void QuadViewport::frameSelection(const scene::Scene& scene, const scene::Selection& selection,
                                  bool allPanes) {
    glm::vec3 focus{0.0f, 0.5f, 0.0f};
    float radius = 3.2f;

    if (selection.kind == scene::SelectionKind::Object) {
        if (const auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            focus = obj->transform.position;
            const glm::vec3 scale = glm::abs(obj->transform.safeScale());
            radius = std::max(0.8f, glm::length(scale) * 0.75f);
        }
    } else if (selection.kind == scene::SelectionKind::Light) {
        if (const auto* light = scene.findLight(core::LightId{selection.id})) {
            focus = light->transform.position;
            radius = 1.5f;
        }
    } else if (selection.kind == scene::SelectionKind::RenderCamera) {
        focus = scene.renderCamera().position;
        radius = 2.0f;
    }

    auto framePane = [&](uint32_t slot) {
        auto& pane = m_panes[slot];
        if (pane.isOrtho) {
            const glm::vec3 viewOffset = pane.camera.position - pane.camera.target;
            pane.camera.target = focus;
            pane.camera.position = focus + viewOffset;
            pane.camera.orthoHalfHeight =
                std::clamp(radius * 1.8f, 0.6f, kOrthoMaxHalfHeight * 0.5f);
        } else {
            pane.camera.target = focus;
            pane.orbitDistance = std::clamp(radius * 3.0f, 1.5f, kOrbitMaxDistance * 0.5f);
            syncPerspectiveOrbitCamera(pane);
        }
    };

    if (allPanes) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
            framePane(slot);
        }
    } else if (m_activeSlot < 4) {
        framePane(m_activeSlot);
    }
}

void QuadViewport::toggleMaximizeActive() noexcept {
    if (m_maximizedSlot.has_value()) {
        m_maximizedSlot.reset();
    } else {
        m_maximizedSlot = m_activeSlot;
    }
}

void QuadViewport::toggleAllGrids() noexcept {
    bool anyVisible = false;
    for (const auto& pane : m_panes) {
        if (pane.showGrid) {
            anyVisible = true;
            break;
        }
    }
    const bool nextVisible = !anyVisible;
    for (auto& pane : m_panes) {
        pane.showGrid = nextVisible;
    }
}

void QuadViewport::cancelActiveInteractions() noexcept {
    if (m_gizmoWasUsing) {
        // Safely reset ImGuizmo's global mbUsing state on the owning viewport slot.
        ImGuizmo::PushID(static_cast<int>(m_gizmoOwnerSlot));
        ImGuizmo::Enable(false);
        ImGuizmo::PopID();
    }
    m_gizmoWasUsing = false;
    m_preDragSnapshot.reset();
    m_leftPanArmedSlot.reset();
    m_leftPanActive = false;
    m_pinchActive = false;
    m_pendingPinchScale = 1.0f;
    m_pinchUndoSnapshot.reset();
    m_renderCamDragging = false;
    m_renderCamDragSnapshot.reset();
}

void QuadViewport::onPinchBegin() noexcept {
    m_pinchActive = true;
    m_pendingPinchScale = 1.0f;
}

void QuadViewport::onPinchUpdate(float scale) noexcept {
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return;
    }
    const float clamped = std::clamp(scale, 0.25f, 4.0f);
    m_pendingPinchScale = std::clamp(m_pendingPinchScale * clamped, 0.1f, 10.0f);
}

void QuadViewport::onPinchEnd() noexcept {
    m_pinchActive = false;
}

void QuadViewport::syncPerspectiveOrbitCamera(ViewportPaneState& pane) const {
    const float yawRad = pane.orbitYawDeg * core::kDegToRad;
    const float pitchRad = pane.orbitPitchDeg * core::kDegToRad;
    const float cosPitch = std::cos(pitchRad);

    const glm::vec3 offset{
        pane.orbitDistance * cosPitch * std::sin(yawRad),
        pane.orbitDistance * std::sin(pitchRad),
        pane.orbitDistance * cosPitch * std::cos(yawRad),
    };
    pane.camera.position = pane.camera.target + offset;
    pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
}

bool QuadViewport::draw(scene::Scene& scene, scene::Selection& selection,
                        scene::UndoStack& undoStack, gfx::IViewportBackend& backend) {
    // Must be called once per frame outside any ImGui::Begin() window before Manipulate().
    ImGuizmo::BeginFrame();

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 4.0f));
    constexpr ImGuiWindowFlags windowFlags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    const bool open = ImGui::Begin("Viewports", nullptr, windowFlags);
    ImGui::PopStyleVar();

    if (!open) {
        ImGui::End();
        return false;
    }

    // Compact top viewport toolbar
    {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, 3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f, 4.0f));

        if (drawToggleButton("Select [Q]", m_tool == GizmoTool::Select)) {
            m_tool = GizmoTool::Select;
        }
        ImGui::SameLine();
        if (drawToggleButton("Move [W]", m_tool == GizmoTool::Translate)) {
            m_tool = GizmoTool::Translate;
        }
        ImGui::SameLine();
        if (drawToggleButton("Rotate [E]", m_tool == GizmoTool::Rotate)) {
            m_tool = GizmoTool::Rotate;
        }
        ImGui::SameLine();
        if (drawToggleButton("Scale [R]", m_tool == GizmoTool::Scale)) {
            m_tool = GizmoTool::Scale;
        }

        ImGui::SameLine(0.0f, 10.0f);
        const char* spaceLabel = (m_space == GizmoSpace::World) ? "World [X]" : "Local [X]";
        if (ImGui::Button(spaceLabel)) {
            toggleSpace();
        }

        ImGui::SameLine(0.0f, 8.0f);
        ImGui::Checkbox("Snap", &m_snapEnabled);

        ImGui::SameLine(0.0f, 10.0f);
        const char* maxLabel = m_maximizedSlot.has_value() ? "Quad [Alt+W]" : "Maximize [Alt+W]";
        if (ImGui::Button(maxLabel)) {
            toggleMaximizeActive();
        }

        ImGui::SameLine();
        if (ImGui::Button("Reset Views")) {
            resetCameras();
        }

        ImGui::PopStyleVar(2);
    }

    ImGui::Separator();

    bool sceneMutated = false;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (avail.x >= 8.0f && avail.y >= 8.0f) {
        if (m_maximizedSlot.has_value() && *m_maximizedSlot < 4) {
            sceneMutated |= drawSinglePane(*m_maximizedSlot, avail.x, avail.y, scene, selection,
                                           undoStack, backend);
        } else {
            constexpr float kGap = 4.0f;
            const float cellW = std::max(1.0f, (avail.x - kGap) * 0.5f);
            const float cellH = std::max(1.0f, (avail.y - kGap) * 0.5f);

            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(kGap, kGap));
            sceneMutated |= drawSinglePane(0, cellW, cellH, scene, selection, undoStack, backend);
            ImGui::SameLine(0.0f, kGap);
            sceneMutated |= drawSinglePane(1, cellW, cellH, scene, selection, undoStack, backend);

            sceneMutated |= drawSinglePane(2, cellW, cellH, scene, selection, undoStack, backend);
            ImGui::SameLine(0.0f, kGap);
            sceneMutated |= drawSinglePane(3, cellW, cellH, scene, selection, undoStack, backend);
            ImGui::PopStyleVar();
        }
    }

    // Safety cleanup if a gizmo drag ended when the owner pane was hidden, selection cleared,
    // or the mouse button was released outside the owner pane (preventing ImGuizmo mbUsing wedge).
    const bool leftMouseReleasedWhileDragging =
        m_gizmoWasUsing && !ImGui::IsMouseDown(ImGuiMouseButton_Left);
    if (m_gizmoWasUsing && (!ImGuizmo::IsUsingAny() || leftMouseReleasedWhileDragging)) {
        if (leftMouseReleasedWhileDragging && ImGuizmo::IsUsingAny()) {
            ImGuizmo::PushID(static_cast<int>(m_gizmoOwnerSlot));
            ImGuizmo::Enable(false);
            ImGuizmo::PopID();
        }
        m_gizmoWasUsing = false;
        if (m_preDragSnapshot.has_value()) {
            if (*m_preDragSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_preDragSnapshot), "Transform");
            }
            m_preDragSnapshot.reset();
        }
    }

    // Finalize coalesced locked Render Camera drag undo once all navigation mouse buttons release.
    const bool anyNavButtonDown = ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
                                  ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
                                  ImGui::IsMouseDown(ImGuiMouseButton_Left);
    if (m_renderCamDragging && !anyNavButtonDown) {
        m_renderCamDragging = false;
        if (m_renderCamDragSnapshot.has_value()) {
            if (*m_renderCamDragSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_renderCamDragSnapshot), "Move Render Camera");
            }
            m_renderCamDragSnapshot.reset();
        }
    }

    // Finalize coalesced locked Render Camera pinch undo once the multi-touch pinch ends.
    if (!m_pinchActive && m_pinchUndoSnapshot.has_value()) {
        if (*m_pinchUndoSnapshot != scene) {
            undoStack.pushUndoState(std::move(*m_pinchUndoSnapshot), "Zoom Render Camera");
        }
        m_pinchUndoSnapshot.reset();
    }

    // Clear 1-finger left-pan state once left mouse button is released anywhere.
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        m_leftPanArmedSlot.reset();
        m_leftPanActive = false;
    }

    // Consume accumulated per-frame pinch scale cleanly so it never replays on the next frame.
    m_pendingPinchScale = 1.0f;

    ImGui::End();
    return sceneMutated;
}

bool QuadViewport::drawSinglePane(uint32_t slot, float logicalWidth, float logicalHeight,
                                  scene::Scene& scene, scene::Selection& selection,
                                  scene::UndoStack& undoStack, gfx::IViewportBackend& backend) {
    auto& pane = m_panes[slot];
    const bool isActive = (slot == m_activeSlot);
    const bool viewingRenderCam = (slot == 3 && pane.lockToRenderCamera);

    char childId[32]{};
    std::snprintf(childId, sizeof(childId), "##ViewportPane%u", slot);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(3.0f, 3.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, isActive ? 2.0f : 1.0f);
    ImGui::PushStyleColor(ImGuiCol_Border, isActive ? ImVec4(0.28f, 0.56f, 0.96f, 1.0f)
                                                    : ImVec4(0.24f, 0.26f, 0.30f, 1.0f));

    constexpr ImGuiWindowFlags childFlags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    const bool childVisible = ImGui::BeginChild(childId, ImVec2(logicalWidth, logicalHeight),
                                                ImGuiChildFlags_Borders, childFlags);

    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);

    if (!childVisible) {
        ImGui::EndChild();
        return false;
    }

    // Sleek 1-line pane header bar
    {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f, 2.0f));

        if (viewingRenderCam) {
            ImGui::TextColored(ImVec4(0.98f, 0.80f, 0.32f, 1.0f), "Render Camera");
        } else if (pane.isOrtho) {
            ImGui::Text("%s (Ortho)", pane.label);
        } else {
            ImGui::TextUnformatted(pane.label);
        }

        ImGui::SameLine(0.0f, 8.0f);
        if (ImGui::SmallButton(shadingModeLabel(pane.shadingMode))) {
            pane.shadingMode = nextShadingMode(pane.shadingMode);
            m_activeSlot = slot;
        }

        ImGui::SameLine();
        if (pane.showGrid) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 0.85f));
        }
        if (ImGui::SmallButton("Grid")) {
            pane.showGrid = !pane.showGrid;
            m_activeSlot = slot;
        }
        if (pane.showGrid) {
            ImGui::PopStyleColor();
        }

        if (slot == 3) {
            ImGui::SameLine();
            if (pane.lockToRenderCamera) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.56f, 0.16f, 0.95f));
            }
            if (ImGui::SmallButton("Cam")) {
                pane.lockToRenderCamera = !pane.lockToRenderCamera;
                m_activeSlot = slot;
            }
            if (pane.lockToRenderCamera) {
                ImGui::PopStyleColor();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Lock viewport to Scene Render Camera (WYSIWYG framing)");
            }
        }

        ImGui::SameLine();
        const bool isPaneMax = m_maximizedSlot.has_value() && *m_maximizedSlot == slot;
        if (ImGui::SmallButton(isPaneMax ? "Quad" : "Max")) {
            m_activeSlot = slot;
            if (isPaneMax) {
                m_maximizedSlot.reset();
            } else {
                m_maximizedSlot = slot;
            }
        }

        ImGui::PopStyleVar(2);
    }

    const ImVec2 canvasAvail = ImGui::GetContentRegionAvail();
    const float canvasW = std::max(1.0f, canvasAvail.x);
    const float canvasH = std::max(1.0f, canvasAvail.y);
    const float aspect = canvasW / canvasH;

    // Scale logical ImGui points to physical HiDPI / Retina pixels for crisp offscreen rendering.
    const ImGuiIO& io = ImGui::GetIO();
    const float fbScaleX =
        io.DisplayFramebufferScale.x > 0.0f ? io.DisplayFramebufferScale.x : 1.0f;
    const float fbScaleY =
        io.DisplayFramebufferScale.y > 0.0f ? io.DisplayFramebufferScale.y : 1.0f;
    const uint32_t pixelW = std::max(1u, static_cast<uint32_t>(std::lround(canvasW * fbScaleX)));
    const uint32_t pixelH = std::max(1u, static_cast<uint32_t>(std::lround(canvasH * fbScaleY)));

    const scene::Camera& activeCam = viewingRenderCam ? scene.renderCamera() : pane.camera;

    gfx::ViewportRenderRequest req{};
    req.viewportSlot = slot;
    req.pixelWidth = pixelW;
    req.pixelHeight = pixelH;
    req.camera = activeCam;
    req.shadingMode = pane.shadingMode;
    req.showGrid = pane.showGrid;
    req.gridPlane = pane.gridPlane;
    req.showRenderCameraFrustum = !viewingRenderCam;
    req.showLightGizmos = true;
    req.renderCameraAspect = scene.renderSettings().aspectRatio();
    req.selection = selection;
    req.clearColor =
        viewingRenderCam ? scene.renderSettings().backgroundColor : glm::vec3{0.13f, 0.14f, 0.16f};

    const ImVec2 imageMin = ImGui::GetCursorScreenPos();
    const gfx::ViewportTexture tex = backend.renderViewport(scene, req);
    if (tex.valid()) {
        ImGui::Image(tex.textureId, ImVec2(canvasW, canvasH), ImVec2(tex.uv0.x, tex.uv0.y),
                     ImVec2(tex.uv1.x, tex.uv1.y));
    } else {
        ImGui::Dummy(ImVec2(canvasW, canvasH));
    }

    const bool imageHovered = ImGui::IsItemHovered();
    if (imageHovered && (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
                         ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                         ImGui::IsMouseClicked(ImGuiMouseButton_Middle))) {
        m_activeSlot = slot;
    }

    if (viewingRenderCam) {
        drawRenderCameraFramingGuides(ImGui::GetWindowDrawList(), imageMin, canvasW, canvasH,
                                      aspect, scene.renderSettings());
    }

    bool sceneMutated = false;

    const bool gizmoActiveBefore = m_gizmoWasUsing;
    const bool leftPanOwnsOtherPane =
        m_leftPanActive && m_leftPanArmedSlot.has_value() && (*m_leftPanArmedSlot != slot);
    const bool allowGizmoInteraction =
        !m_leftPanActive &&
        (m_gizmoWasUsing ? (slot == m_gizmoOwnerSlot) : (imageHovered || slot == m_activeSlot));

    const bool gizmoDrawn =
        (m_tool != GizmoTool::Select) && !selection.isEmpty() &&
        !(selection.kind == scene::SelectionKind::RenderCamera && viewingRenderCam) &&
        !(selection.kind == scene::SelectionKind::RenderCamera && m_tool != GizmoTool::Translate);

    if (gizmoDrawn) {
        sceneMutated |= drawGizmoForPane(slot, pane, activeCam, glm::vec2{imageMin.x, imageMin.y},
                                         glm::vec2{canvasW, canvasH}, scene, selection, undoStack,
                                         allowGizmoInteraction);
    }

    const bool gizmoOver = gizmoDrawn && ImGuizmo::IsOver();
    const bool gizmoUsing = gizmoDrawn && ImGuizmo::IsUsingAny();
    const bool gizmoActiveAfter = m_gizmoWasUsing;

    // Arm 1-finger Left-drag viewport pan when a clean click starts inside this pane outside any
    // gizmo handle. Short clicks (< 4 px) fall through to CPU ray-picking on release.
    if (imageHovered && !io.KeyAlt && !gizmoOver && !gizmoUsing && !gizmoActiveBefore &&
        !gizmoActiveAfter && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        m_leftPanArmedSlot = slot;
        m_leftPanActive = false;
    }

    const bool leftPanArmedForThisPane =
        m_leftPanArmedSlot.has_value() && (*m_leftPanArmedSlot == slot);
    if (leftPanArmedForThisPane && !gizmoUsing && !gizmoActiveBefore && !gizmoActiveAfter &&
        ImGui::IsMouseDragging(ImGuiMouseButton_Left, kLeftPanDragThresholdPx)) {
        m_leftPanActive = true;
    }

    const bool leftPanForThisPane = leftPanArmedForThisPane && m_leftPanActive;
    if (leftPanForThisPane) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    // Viewport navigation (skip when gizmo is active or another pane owns an active left-pan).
    if (!gizmoActiveBefore && !gizmoActiveAfter && !gizmoUsing && !leftPanOwnsOtherPane) {
        sceneMutated |=
            handlePaneNavigation(slot, pane, scene, undoStack, glm::vec2{imageMin.x, imageMin.y},
                                 canvasW, canvasH, imageHovered, leftPanForThisPane);
    }

    // CPU ray-picking on clean short left-click release inside this viewport.
    if (imageHovered && !io.KeyAlt && !gizmoOver && !gizmoUsing && !gizmoActiveBefore &&
        !gizmoActiveAfter && !m_leftPanActive && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        const ImVec2 clickPos = io.MouseClickedPos[ImGuiMouseButton_Left];
        const bool clickedInside = clickPos.x >= imageMin.x && clickPos.x <= imageMin.x + canvasW &&
                                   clickPos.y >= imageMin.y && clickPos.y <= imageMin.y + canvasH;
        const ImVec2 dragDelta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
        const float dragDistSq = dragDelta.x * dragDelta.x + dragDelta.y * dragDelta.y;

        if (clickedInside && dragDistSq < kPickMaxDragDistanceSq) {
            const glm::vec2 uv01{
                (io.MousePos.x - imageMin.x) / canvasW,
                (io.MousePos.y - imageMin.y) / canvasH,
            };
            if (uv01.x >= 0.0f && uv01.x <= 1.0f && uv01.y >= 0.0f && uv01.y <= 1.0f) {
                const core::Ray ray = activeCam.screenPointToRay(uv01, aspect);
                scene::PickOptions pickOpts{};
                pickOpts.includeLights = true;
                pickOpts.includeRenderCamera = !viewingRenderCam;
                const scene::PickResult pick = scene::pickScene(scene, ray, pickOpts);
                selection = pick.selection;
            }
        }
    }

    ImGui::EndChild();
    return sceneMutated;
}

bool QuadViewport::handlePaneNavigation(uint32_t slot, ViewportPaneState& pane, scene::Scene& scene,
                                        scene::UndoStack& undoStack, glm::vec2 imageMin,
                                        float logicalWidth, float logicalHeight, bool isHovered,
                                        bool leftPanActive) {
    if (!isHovered && !leftPanActive) {
        return false;
    }

    const ImGuiIO& io = ImGui::GetIO();
    const float safeWidth = std::max(1.0f, logicalWidth);
    const float safeHeight = std::max(1.0f, logicalHeight);
    const float aspect = safeWidth / safeHeight;

    const bool hasWheel = isHovered && (io.MouseWheel != 0.0f);
    const bool hasPinch = isHovered && (std::abs(m_pendingPinchScale - 1.0f) > 1e-5f);
    const bool hasZoom = hasWheel || hasPinch;

    // Combine mouse wheel / 2-finger scroll and native multi-touch pinch (scale > 1 zooms in).
    float zoomFactor = 1.0f;
    if (hasWheel) {
        zoomFactor *= std::pow(0.9f, io.MouseWheel);
    }
    if (hasPinch) {
        zoomFactor /= m_pendingPinchScale;
    }

    const glm::vec2 cursorUv{
        std::clamp((io.MousePos.x - imageMin.x) / safeWidth, 0.0f, 1.0f),
        std::clamp((io.MousePos.y - imageMin.y) / safeHeight, 0.0f, 1.0f),
    };

    // Orthographic panes (Top, Front, Right): 1-finger/Right/Middle pan + cursor-anchored zoom.
    if (pane.isOrtho) {
        const bool panDrag =
            leftPanActive || (isHovered && (ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.0f) ||
                                            ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f)));
        if (panDrag && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
            const float worldPerPixel = (2.0f * pane.camera.orthoHalfHeight) / safeHeight;
            const glm::vec3 move =
                (-pane.camera.right() * io.MouseDelta.x + pane.camera.orthoUp() * io.MouseDelta.y) *
                worldPerPixel;
            pane.camera.position += move;
            pane.camera.target += move;
        }

        if (hasZoom) {
            pane.camera.zoomOrthographicAt(zoomFactor, cursorUv, aspect, kOrthoMinHalfHeight,
                                           kOrthoMaxHalfHeight);
        }
        return false;
    }

    const bool altLeftDrag =
        isHovered && io.KeyAlt && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f);
    const bool rightDrag = isHovered && ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.0f);
    const bool middleDrag = isHovered && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f);
    const bool panDrag = leftPanActive || middleDrag || (io.KeyShift && rightDrag);
    const bool orbitDrag = !panDrag && (rightDrag || altLeftDrag);

    // Locked Render Camera navigation mutates the scene directly (with undo coalescing).
    if (slot == 3 && pane.lockToRenderCamera) {
        scene::Camera& cam = scene.renderCamera();
        const bool hasDragMotion =
            (panDrag || orbitDrag) && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f);

        if (!hasDragMotion && !hasZoom) {
            return false;
        }

        // Capture a single pre-drag snapshot when continuous drag or pinch navigation begins.
        if (hasDragMotion && !m_renderCamDragging) {
            m_renderCamDragging = true;
            m_renderCamDragSnapshot = scene;
        }
        if (hasPinch && !m_pinchUndoSnapshot.has_value()) {
            m_pinchUndoSnapshot = scene;
        }
        std::optional<scene::Scene> wheelBefore;
        if (hasWheel && !m_renderCamDragging && !m_pinchActive) {
            wheelBefore = scene;
        }

        bool mutated = false;
        if (cam.projection == scene::ProjectionType::Orthographic) {
            if (panDrag && hasDragMotion) {
                const float worldPerPixel = (2.0f * cam.orthoHalfHeight) / safeHeight;
                const glm::vec3 move =
                    (-cam.right() * io.MouseDelta.x + cam.orthoUp() * io.MouseDelta.y) *
                    worldPerPixel;
                cam.position += move;
                cam.target += move;
                mutated = true;
            } else if (orbitDrag && hasDragMotion) {
                glm::vec3 offset = cam.position - cam.target;
                float dist = glm::length(offset);
                if (dist < 0.05f) {
                    offset = glm::vec3{0.0f, 0.0f, 1.0f};
                    dist = 1.0f;
                }
                float yawDeg = std::atan2(offset.x, offset.z) * core::kRadToDeg;
                float pitchDeg =
                    std::asin(std::clamp(offset.y / dist, -1.0f, 1.0f)) * core::kRadToDeg;
                yawDeg -= io.MouseDelta.x * kOrbitSensitivityDegPerPx;
                pitchDeg = std::clamp(pitchDeg + io.MouseDelta.y * kOrbitSensitivityDegPerPx,
                                      -kOrbitMaxPitchDeg, kOrbitMaxPitchDeg);
                const float yawRad = yawDeg * core::kDegToRad;
                const float pitchRad = pitchDeg * core::kDegToRad;
                const float cosPitch = std::cos(pitchRad);
                cam.position = cam.target + glm::vec3{
                                                dist * cosPitch * std::sin(yawRad),
                                                dist * std::sin(pitchRad),
                                                dist * cosPitch * std::cos(yawRad),
                                            };
                mutated = true;
            }

            if (hasZoom) {
                cam.zoomOrthographicAt(zoomFactor, cursorUv, aspect, kOrthoMinHalfHeight,
                                       kOrthoMaxHalfHeight);
                mutated = true;
            }
        } else {
            glm::vec3 offset = cam.position - cam.target;
            float dist = glm::length(offset);
            if (dist < 0.05f) {
                offset = glm::vec3{0.0f, 0.0f, 1.0f};
                dist = 1.0f;
            }

            if (panDrag && hasDragMotion) {
                const float clampedFov = std::clamp(cam.fovYDeg, 1.0f, 179.0f);
                const float panScale =
                    (2.0f * dist * std::tan(clampedFov * 0.5f * core::kDegToRad)) / safeHeight;
                const glm::vec3 move =
                    (-cam.right() * io.MouseDelta.x + cam.orthoUp() * io.MouseDelta.y) * panScale;
                cam.position += move;
                cam.target += move;
                mutated = true;
            } else if (orbitDrag && hasDragMotion) {
                float yawDeg = std::atan2(offset.x, offset.z) * core::kRadToDeg;
                float pitchDeg =
                    std::asin(std::clamp(offset.y / dist, -1.0f, 1.0f)) * core::kRadToDeg;
                yawDeg -= io.MouseDelta.x * kOrbitSensitivityDegPerPx;
                pitchDeg = std::clamp(pitchDeg + io.MouseDelta.y * kOrbitSensitivityDegPerPx,
                                      -kOrbitMaxPitchDeg, kOrbitMaxPitchDeg);

                const float yawRad = yawDeg * core::kDegToRad;
                const float pitchRad = pitchDeg * core::kDegToRad;
                const float cosPitch = std::cos(pitchRad);
                cam.position = cam.target + glm::vec3{
                                                dist * cosPitch * std::sin(yawRad),
                                                dist * std::sin(pitchRad),
                                                dist * cosPitch * std::cos(yawRad),
                                            };
                mutated = true;
            }

            if (hasZoom) {
                // Recompute offset after any same-frame orbit so zoom never clobbers orbit.
                offset = cam.position - cam.target;
                dist = glm::length(offset);
                if (dist < 0.05f) {
                    offset = glm::vec3{0.0f, 0.0f, 1.0f};
                    dist = 1.0f;
                }
                const float newDist =
                    std::clamp(dist * zoomFactor, kOrbitMinDistance, kOrbitMaxDistance);
                cam.position = cam.target + (offset / dist) * newDist;
                mutated = true;
            }
        }

        if (mutated && wheelBefore.has_value() && *wheelBefore != scene) {
            undoStack.pushUndoState(std::move(*wheelBefore), "Zoom Render Camera");
        }
        return mutated;
    }

    // Free perspective orbit camera.
    if (panDrag && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
        const float panScale =
            (2.0f * pane.orbitDistance * std::tan(pane.camera.fovYDeg * 0.5f * core::kDegToRad)) /
            safeHeight;
        const glm::vec3 move =
            (-pane.camera.right() * io.MouseDelta.x + pane.camera.orthoUp() * io.MouseDelta.y) *
            panScale;
        pane.camera.target += move;
        syncPerspectiveOrbitCamera(pane);
    } else if (orbitDrag && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
        pane.orbitYawDeg -= io.MouseDelta.x * kOrbitSensitivityDegPerPx;
        pane.orbitPitchDeg =
            std::clamp(pane.orbitPitchDeg + io.MouseDelta.y * kOrbitSensitivityDegPerPx,
                       -kOrbitMaxPitchDeg, kOrbitMaxPitchDeg);
        syncPerspectiveOrbitCamera(pane);
    }

    if (hasZoom) {
        pane.orbitDistance =
            std::clamp(pane.orbitDistance * zoomFactor, kOrbitMinDistance, kOrbitMaxDistance);
        syncPerspectiveOrbitCamera(pane);
    }

    return false;
}

bool QuadViewport::drawGizmoForPane(uint32_t slot, const ViewportPaneState& pane,
                                    const scene::Camera& activeCam, glm::vec2 imageMin,
                                    glm::vec2 imageSize, scene::Scene& scene,
                                    const scene::Selection& selection, scene::UndoStack& undoStack,
                                    bool allowInteraction) {
    if (m_tool == GizmoTool::Select || selection.isEmpty()) {
        return false;
    }
    if (selection.kind == scene::SelectionKind::RenderCamera &&
        ((slot == 3 && pane.lockToRenderCamera) || m_tool != GizmoTool::Translate)) {
        return false;
    }

    scene::SceneObject* selectedObj = nullptr;
    scene::Light* selectedLight = nullptr;
    glm::mat4 model{1.0f};

    switch (selection.kind) {
    case scene::SelectionKind::Object:
        selectedObj = scene.findObject(core::ObjectId{selection.id});
        if (selectedObj == nullptr) {
            return false;
        }
        model = selectedObj->transform.modelMatrix();
        break;
    case scene::SelectionKind::Light:
        selectedLight = scene.findLight(core::LightId{selection.id});
        if (selectedLight == nullptr) {
            return false;
        }
        model = selectedLight->transform.modelMatrix();
        break;
    case scene::SelectionKind::RenderCamera:
        model = glm::translate(glm::mat4{1.0f}, scene.renderCamera().position);
        break;
    case scene::SelectionKind::None:
        return false;
    }

    ImGuizmo::OPERATION op = ImGuizmo::TRANSLATE;
    float snapValues[3] = {m_translateSnap, m_translateSnap, m_translateSnap};
    switch (m_tool) {
    case GizmoTool::Translate:
        op = ImGuizmo::TRANSLATE;
        snapValues[0] = snapValues[1] = snapValues[2] = m_translateSnap;
        break;
    case GizmoTool::Rotate:
        op = ImGuizmo::ROTATE;
        snapValues[0] = snapValues[1] = snapValues[2] = m_rotateSnapDeg;
        break;
    case GizmoTool::Scale:
        op = ImGuizmo::SCALE;
        snapValues[0] = snapValues[1] = snapValues[2] = m_scaleSnap;
        break;
    case GizmoTool::Select:
        return false;
    }

    // ImGuizmo scale operates in local space to avoid shearing rotated transforms.
    const ImGuizmo::MODE mode = (m_tool == GizmoTool::Scale || m_space == GizmoSpace::Local)
                                    ? ImGuizmo::LOCAL
                                    : ImGuizmo::WORLD;
    const float* snapPtr = m_snapEnabled ? snapValues : nullptr;

    const float aspect = imageSize.y > 0.0f ? (imageSize.x / imageSize.y) : 1.0f;
    const glm::mat4 view = activeCam.viewMatrix();
    const glm::mat4 projGL = activeCam.projectionMatrixGL(aspect);

    struct GizmoIdScope {
        explicit GizmoIdScope(int id) { ImGuizmo::PushID(id); }
        ~GizmoIdScope() { ImGuizmo::PopID(); }
    } gizmoIdScope(static_cast<int>(slot));

    ImGuizmo::SetOrthographic(activeCam.projection == scene::ProjectionType::Orthographic);
    ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
    ImGuizmo::SetRect(imageMin.x, imageMin.y, imageSize.x, imageSize.y);

    // Note: ImGuizmo::Enable(false) clears ImGuizmo's global mbUsing flag.
    // While another slot owns an active drag, keep Enable(true) and draw passively with a copy;
    // ImGuizmo gates interaction on mActualID == mEditingID so passive panes cannot interfere.
    const bool passiveDuringOtherDrag = m_gizmoWasUsing && (slot != m_gizmoOwnerSlot);
    ImGuizmo::Enable(passiveDuringOtherDrag ? true : allowInteraction);

    if (passiveDuringOtherDrag) {
        glm::mat4 passiveModel = model;
        ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projGL), op, mode,
                             glm::value_ptr(passiveModel), nullptr, snapPtr);
        return false;
    }

    std::optional<scene::Scene> candidateSnapshot;
    if (!m_gizmoWasUsing && allowInteraction) {
        candidateSnapshot = scene;
    }

    const bool changed = ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projGL), op,
                                              mode, glm::value_ptr(model), nullptr, snapPtr);

    const bool isUsingNow = ImGuizmo::IsUsing();
    if (isUsingNow && !m_gizmoWasUsing) {
        m_gizmoWasUsing = true;
        m_gizmoOwnerSlot = slot;
        m_preDragSnapshot = candidateSnapshot.has_value() ? std::move(candidateSnapshot) : scene;
    }

    if (changed) {
        if (selectedObj != nullptr) {
            core::Transform decomposed = core::Transform::fromMatrix(model);
            decomposed.scale = decomposed.safeScale();
            selectedObj->transform = decomposed;
        } else if (selectedLight != nullptr) {
            core::Transform decomposed = core::Transform::fromMatrix(model);
            decomposed.scale = decomposed.safeScale();
            selectedLight->transform = decomposed;
        } else if (selection.kind == scene::SelectionKind::RenderCamera) {
            const glm::vec3 newPos{model[3].x, model[3].y, model[3].z};
            const glm::vec3 delta = newPos - scene.renderCamera().position;
            scene.renderCamera().position = newPos;
            scene.renderCamera().target += delta;
        }
    }

    if (!isUsingNow && m_gizmoWasUsing && m_gizmoOwnerSlot == slot) {
        m_gizmoWasUsing = false;
        if (m_preDragSnapshot.has_value()) {
            if (*m_preDragSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_preDragSnapshot), "Transform");
            }
            m_preDragSnapshot.reset();
        }
    }

    return changed;
}

} // namespace rs::editor
