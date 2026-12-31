#include "editor/quad_viewport.hpp"

#include "core/math.hpp"
#include "scene/camera.hpp"
#include "scene/light.hpp"
#include "scene/picking.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_internal.h>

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
    m_orthoRotDragging = false;
    m_scaleDragging = false;
    m_scaleDragAxis = -1;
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
    // Pin ImGuizmo's hidden overlay window to the main viewport so multi-viewport mode never
    // spawns an independent invisible OS window, and configure comfortable handle proportions.
    if (ImGuiViewport* mainVp = ImGui::GetMainViewport()) {
        ImGui::SetNextWindowViewport(mainVp->ID);
    }
    ImGuizmo::BeginFrame();
    ImGuizmo::SetGizmoSizeClipSpace(0.16f);
    {
        ImGuizmo::Style& gs = ImGuizmo::GetStyle();
        gs.TranslationLineThickness = 4.0f;
        gs.TranslationLineArrowSize = 9.0f;
        gs.RotationLineThickness = 3.5f;
        gs.RotationOuterLineThickness = 2.8f;
        gs.ScaleLineThickness = 4.0f;
        gs.ScaleLineCircleSize = 7.0f;
        gs.CenterCircleSize = 7.0f;
    }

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

    if (m_orthoRotDragging && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        m_orthoRotDragging = false;
        if (m_preDragSnapshot.has_value()) {
            if (*m_preDragSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_preDragSnapshot), "Transform");
            }
            m_preDragSnapshot.reset();
        }
    }

    if (m_scaleDragging && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        m_scaleDragging = false;
        m_scaleDragAxis = -1;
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
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMove;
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

    const bool gizmoActiveBefore = m_gizmoWasUsing || m_orthoRotDragging || m_scaleDragging;
    const uint32_t activeGizmoOwner =
        m_scaleDragging ? m_scaleOwnerSlot
                        : (m_orthoRotDragging ? m_orthoRotOwnerSlot : m_gizmoOwnerSlot);
    const bool leftPanOwnsOtherPane =
        m_leftPanActive && m_leftPanArmedSlot.has_value() && (*m_leftPanArmedSlot != slot);
    // Strictly one pane owns gizmo interaction at a time (hovered pane when idle, or active drag
    // owner) so non-hovered panes never overwrite shared ImGuizmo hover / ring-radius state.
    const bool allowGizmoInteraction =
        !m_leftPanActive && (gizmoActiveBefore ? (slot == activeGizmoOwner) : imageHovered);

    const bool gizmoDrawn =
        (m_tool != GizmoTool::Select) && !selection.isEmpty() &&
        !(selection.kind == scene::SelectionKind::RenderCamera && viewingRenderCam) &&
        !(selection.kind == scene::SelectionKind::RenderCamera && m_tool == GizmoTool::Scale);

    bool gizmoOver = false;
    if (gizmoDrawn) {
        sceneMutated |= drawGizmoForPane(slot, pane, activeCam, glm::vec2{imageMin.x, imageMin.y},
                                         glm::vec2{canvasW, canvasH}, scene, selection, undoStack,
                                         allowGizmoInteraction, gizmoOver);
    }

    const bool gizmoUsing =
        gizmoDrawn && (ImGuizmo::IsUsingAny() || m_orthoRotDragging || m_scaleDragging);
    const bool gizmoActiveAfter = m_gizmoWasUsing || m_orthoRotDragging || m_scaleDragging;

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
                                    bool allowInteraction, bool& outGizmoHovered) {
    outGizmoHovered = false;
    if (m_tool == GizmoTool::Select || selection.isEmpty()) {
        return false;
    }
    if (selection.kind == scene::SelectionKind::RenderCamera &&
        ((slot == 3 && pane.lockToRenderCamera) || m_tool == GizmoTool::Scale)) {
        return false;
    }

    // Use our native fixed-size Scale gizmo across all viewports so handles stay a constant,
    // predictable screen length (never stretching off-screen or exploding when grabbed near
    // center).
    if (m_tool == GizmoTool::Scale) {
        return drawScaleGizmo(slot, pane, activeCam, imageMin, imageSize, scene, selection,
                              undoStack, allowInteraction, outGizmoHovered);
    }

    // Use our native 2D in-plane rotation ring for World-space Orthographic views (Top/Front/Right)
    // so the drawn circle and clickable hit band match pixel-for-pixel and never collide with
    // ImGuizmo's shared global mRadiusSquareCenter state from the Perspective viewport.
    if (pane.isOrtho && m_tool == GizmoTool::Rotate && m_space == GizmoSpace::World) {
        return drawOrthoRotationGizmo(slot, pane, activeCam, imageMin, imageSize, scene, selection,
                                      undoStack, allowInteraction, outGizmoHovered);
    }

    scene::SceneObject* selectedObj = nullptr;
    scene::Light* selectedLight = nullptr;
    glm::mat4 model{1.0f};
    float camTargetDist = 5.0f;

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
    case scene::SelectionKind::RenderCamera: {
        const scene::Camera& rc = scene.renderCamera();
        const glm::vec3 camRight = rc.right();
        const glm::vec3 camUp = rc.orthoUp();
        const glm::vec3 camBack = -rc.forward();
        camTargetDist = std::max(0.25f, glm::length(rc.target - rc.position));
        model = glm::mat4{1.0f};
        model[0] = glm::vec4{camRight, 0.0f};
        model[1] = glm::vec4{camUp, 0.0f};
        model[2] = glm::vec4{camBack, 0.0f};
        model[3] = glm::vec4{rc.position, 1.0f};
        break;
    }
    case scene::SelectionKind::None:
        return false;
    }

    // ImGuizmo scale operates in local space to avoid shearing rotated transforms.
    const bool orthoWorld = pane.isOrtho && (m_space == GizmoSpace::World);
    const ImGuizmo::MODE mode = (m_tool == GizmoTool::Scale || m_space == GizmoSpace::Local)
                                    ? ImGuizmo::LOCAL
                                    : ImGuizmo::WORLD;

    ImGuizmo::OPERATION op = ImGuizmo::TRANSLATE;
    float snapValues[3] = {m_translateSnap, m_translateSnap, m_translateSnap};
    switch (m_tool) {
    case GizmoTool::Translate:
        if (orthoWorld) {
            if (pane.gridPlane == gfx::GridPlane::XZ) {
                op =
                    static_cast<ImGuizmo::OPERATION>(ImGuizmo::TRANSLATE_X | ImGuizmo::TRANSLATE_Z);
            } else if (pane.gridPlane == gfx::GridPlane::XY) {
                op =
                    static_cast<ImGuizmo::OPERATION>(ImGuizmo::TRANSLATE_X | ImGuizmo::TRANSLATE_Y);
            } else {
                op =
                    static_cast<ImGuizmo::OPERATION>(ImGuizmo::TRANSLATE_Y | ImGuizmo::TRANSLATE_Z);
            }
        } else {
            op = ImGuizmo::TRANSLATE;
        }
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

    const float* snapPtr = m_snapEnabled ? snapValues : nullptr;

    const float aspect = imageSize.y > 0.0f ? (imageSize.x / imageSize.y) : 1.0f;
    const glm::mat4 view = activeCam.viewMatrix();
    // ImGuizmo::ComputeCameraRay unprojects NDC z = 0.0 (near) and z = 1.0 (far), so pass the
    // Zero-to-One projection matrix (prevents orthographic near-plane offset & inverted drags).
    const glm::mat4 projZO = activeCam.projectionMatrixZO(aspect);

    struct GizmoIdScope {
        explicit GizmoIdScope(int id) { ImGuizmo::PushID(id); }
        ~GizmoIdScope() { ImGuizmo::PopID(); }
    } gizmoIdScope(static_cast<int>(slot));

    ImGuizmo::SetOrthographic(activeCam.projection == scene::ProjectionType::Orthographic);
    ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
    ImGuizmo::SetRect(imageMin.x, imageMin.y, imageSize.x, imageSize.y);

    const bool passiveDuringOtherDrag = m_gizmoWasUsing && (slot != m_gizmoOwnerSlot);
    if (passiveDuringOtherDrag || !allowInteraction) {
        // ImGuizmo::Enable(false) preserves any ongoing drag owned by another pane ID while
        // skipping all input handling and drawing a clean passive reference gizmo.
        ImGuizmo::Enable(false);
        glm::mat4 passiveModel = model;
        ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projZO), op, mode,
                             glm::value_ptr(passiveModel), nullptr, snapPtr);
        return false;
    }

    ImGuizmo::Enable(true);

    // ImGuizmo's HandleRotation and HandleScale abort if the mouse leaves the pane window during
    // a drag (`!gContext.mbMouseOver`). While this pane owns an active drag, accept whichever
    // ImGui window the cursor passes over so wide circular rotation/scale sweeps never freeze.
    const bool ownsActiveDrag = m_gizmoWasUsing && (slot == m_gizmoOwnerSlot);
    if (ownsActiveDrag && ImGui::GetCurrentContext() != nullptr) {
        ImGuizmo::SetAlternativeWindow(ImGui::GetCurrentContext()->HoveredWindow);
    } else {
        ImGuizmo::SetAlternativeWindow(nullptr);
    }

    std::optional<scene::Scene> candidateSnapshot;
    if (!m_gizmoWasUsing) {
        candidateSnapshot = scene;
    }

    const bool changed = ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projZO), op,
                                              mode, glm::value_ptr(model), nullptr, snapPtr);
    ImGuizmo::SetAlternativeWindow(nullptr);

    const bool isUsingNow = ImGuizmo::IsUsing();
    outGizmoHovered = isUsingNow || (ImGuizmo::GetHoveredHandleType() != ImGuizmo::MT_NONE);

    if (isUsingNow && !m_gizmoWasUsing) {
        m_gizmoWasUsing = true;
        m_gizmoOwnerSlot = slot;
        m_preDragSnapshot = candidateSnapshot.has_value() ? std::move(candidateSnapshot) : scene;
    }

    if (changed) {
        auto applyToolToTransform = [&](core::Transform& dst) {
            if (m_tool == GizmoTool::Translate) {
                dst.position = glm::vec3{model[3].x, model[3].y, model[3].z};
            } else if (m_tool == GizmoTool::Rotate) {
                const core::Transform decomposed = core::Transform::fromMatrix(model);
                dst.rotationDeg = decomposed.rotationDeg;
            } else if (m_tool == GizmoTool::Scale) {
                const core::Transform decomposed = core::Transform::fromMatrix(model);
                dst.scale = decomposed.safeScale();
            }
        };

        if (selectedObj != nullptr) {
            applyToolToTransform(selectedObj->transform);
        } else if (selectedLight != nullptr) {
            applyToolToTransform(selectedLight->transform);
        } else if (selection.kind == scene::SelectionKind::RenderCamera) {
            scene::Camera& rc = scene.renderCamera();
            if (m_tool == GizmoTool::Translate) {
                const glm::vec3 newPos{model[3].x, model[3].y, model[3].z};
                const glm::vec3 delta = newPos - rc.position;
                rc.position = newPos;
                rc.target += delta;
            } else if (m_tool == GizmoTool::Rotate) {
                const glm::vec3 rotatedForward = -glm::normalize(glm::vec3{model[2]});
                rc.target = rc.position + rotatedForward * camTargetDist;
            }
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

bool QuadViewport::drawOrthoRotationGizmo(uint32_t slot, const ViewportPaneState& pane,
                                          const scene::Camera& activeCam, glm::vec2 imageMin,
                                          glm::vec2 imageSize, scene::Scene& scene,
                                          const scene::Selection& selection,
                                          scene::UndoStack& undoStack, bool allowInteraction,
                                          bool& outGizmoHovered) {
    outGizmoHovered = false;

    scene::SceneObject* selectedObj = nullptr;
    scene::Light* selectedLight = nullptr;
    glm::vec3 worldPos{0.0f};
    glm::quat currentQuat{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 currentEulerDeg{0.0f};
    glm::vec3 currentCamForward{0.0f, 0.0f, -1.0f};
    float currentCamDist = 5.0f;

    switch (selection.kind) {
    case scene::SelectionKind::Object:
        selectedObj = scene.findObject(core::ObjectId{selection.id});
        if (selectedObj == nullptr) {
            return false;
        }
        worldPos = selectedObj->transform.position;
        currentQuat = selectedObj->transform.rotationQuat();
        currentEulerDeg = selectedObj->transform.rotationDeg;
        break;
    case scene::SelectionKind::Light:
        selectedLight = scene.findLight(core::LightId{selection.id});
        if (selectedLight == nullptr) {
            return false;
        }
        worldPos = selectedLight->transform.position;
        currentQuat = selectedLight->transform.rotationQuat();
        currentEulerDeg = selectedLight->transform.rotationDeg;
        break;
    case scene::SelectionKind::RenderCamera: {
        const scene::Camera& rc = scene.renderCamera();
        worldPos = rc.position;
        currentCamForward = rc.forward();
        currentCamDist = std::max(0.25f, glm::length(rc.target - rc.position));
        break;
    }
    case scene::SelectionKind::None:
        return false;
    }

    // World rotation axis perpendicular to the orthographic plane (pointing toward the camera).
    glm::vec3 worldAxis{0.0f, 1.0f, 0.0f};
    ImU32 baseRingColor = IM_COL32(82, 208, 96, 235); // Green = Y (Top)
    const char* axisName = "Y";
    if (pane.gridPlane == gfx::GridPlane::XY) {
        worldAxis = glm::vec3{0.0f, 0.0f, 1.0f};
        baseRingColor = IM_COL32(82, 158, 250, 235); // Blue = Z (Front)
        axisName = "Z";
    } else if (pane.gridPlane == gfx::GridPlane::YZ) {
        worldAxis = glm::vec3{1.0f, 0.0f, 0.0f};
        baseRingColor = IM_COL32(236, 86, 86, 235); // Red = X (Right)
        axisName = "X";
    }

    const float aspect = imageSize.y > 0.0f ? (imageSize.x / imageSize.y) : 1.0f;
    const glm::mat4 vp = activeCam.projectionMatrixZO(aspect) * activeCam.viewMatrix();
    const glm::vec4 clip = vp * glm::vec4{worldPos, 1.0f};
    if (std::abs(clip.w) < 1e-6f) {
        return false;
    }
    const glm::vec3 ndc = glm::vec3{clip} / clip.w;
    const ImVec2 centerScreen(imageMin.x + (ndc.x * 0.5f + 0.5f) * imageSize.x,
                              imageMin.y + (0.5f - ndc.y * 0.5f) * imageSize.y);

    const float ringRadius = std::clamp(std::min(imageSize.x, imageSize.y) * 0.17f, 38.0f, 84.0f);
    constexpr float kRingHitHalfWidthPx = 12.0f;

    const ImGuiIO& io = ImGui::GetIO();
    const float dx = io.MousePos.x - centerScreen.x;
    const float dy = io.MousePos.y - centerScreen.y;
    const float mouseDist = std::sqrt(dx * dx + dy * dy);
    const bool overRing = allowInteraction && !m_orthoRotDragging && !m_gizmoWasUsing &&
                          (std::abs(mouseDist - ringRadius) <= kRingHitHalfWidthPx);

    const bool ownsDrag = m_orthoRotDragging && (m_orthoRotOwnerSlot == slot);
    outGizmoHovered = ownsDrag || overRing;

    bool changed = false;

    // Begin drag on left-click over the drawn ring.
    if (overRing && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsAnyItemHovered() &&
        !ImGui::IsAnyItemActive()) {
        m_orthoRotDragging = true;
        m_orthoRotOwnerSlot = slot;
        m_orthoRotCenterScreen = glm::vec2{centerScreen.x, centerScreen.y};
        const float startAngle = std::atan2(dy, dx);
        m_orthoRotStartMouseAngle = startAngle;
        m_orthoRotPrevMouseAngle = startAngle;
        m_orthoRotAccumRad = 0.0f;
        m_orthoRotStartQuat = currentQuat;
        m_orthoRotStartEulerDeg = currentEulerDeg;
        m_orthoRotStartCamForward = currentCamForward;
        m_orthoRotCamDist = currentCamDist;
        m_preDragSnapshot = scene;
        outGizmoHovered = true;
    }

    // Active drag update (continues smoothly even when cursor sweeps outside the 1/4 pane).
    float appliedWorldRad = 0.0f;
    if (m_orthoRotDragging && m_orthoRotOwnerSlot == slot) {
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            m_orthoRotDragging = false;
            if (m_preDragSnapshot.has_value()) {
                if (*m_preDragSnapshot != scene) {
                    undoStack.pushUndoState(std::move(*m_preDragSnapshot), "Transform");
                }
                m_preDragSnapshot.reset();
            }
        } else {
            const float curDx = io.MousePos.x - m_orthoRotCenterScreen.x;
            const float curDy = io.MousePos.y - m_orthoRotCenterScreen.y;
            if (curDx * curDx + curDy * curDy > 4.0f) {
                const float curAngle = std::atan2(curDy, curDx);
                float step = curAngle - m_orthoRotPrevMouseAngle;
                // Unwrap across +/-pi so multi-turn drags stay continuous.
                if (step > core::kPi) {
                    step -= 2.0f * core::kPi;
                } else if (step < -core::kPi) {
                    step += 2.0f * core::kPi;
                }
                m_orthoRotAccumRad += step;
                m_orthoRotPrevMouseAngle = curAngle;
            }

            // Screen +Y points downward, so counter-clockwise screen motion (negative screen delta)
            // corresponds to positive right-handed rotation around the camera-facing world axis.
            float worldDeg = -m_orthoRotAccumRad * core::kRadToDeg;
            if (m_snapEnabled && m_rotateSnapDeg > 1e-4f) {
                worldDeg = std::round(worldDeg / m_rotateSnapDeg) * m_rotateSnapDeg;
            }
            appliedWorldRad = worldDeg * core::kDegToRad;

            if (std::abs(appliedWorldRad) > 1e-6f || m_snapEnabled) {
                const glm::quat qDelta = glm::angleAxis(appliedWorldRad, worldAxis);
                auto computeNextEuler = [&]() -> glm::vec3 {
                    // Preserve clean single-axis Euler readouts past +/-90 deg when the other two
                    // axes are zero; otherwise compose exact world-space quaternions.
                    if (pane.gridPlane == gfx::GridPlane::XZ &&
                        std::abs(m_orthoRotStartEulerDeg.x) < 1e-3f &&
                        std::abs(m_orthoRotStartEulerDeg.z) < 1e-3f) {
                        return glm::vec3{0.0f, m_orthoRotStartEulerDeg.y + worldDeg, 0.0f};
                    }
                    if (pane.gridPlane == gfx::GridPlane::XY &&
                        std::abs(m_orthoRotStartEulerDeg.x) < 1e-3f &&
                        std::abs(m_orthoRotStartEulerDeg.y) < 1e-3f) {
                        return glm::vec3{0.0f, 0.0f, m_orthoRotStartEulerDeg.z + worldDeg};
                    }
                    if (pane.gridPlane == gfx::GridPlane::YZ &&
                        std::abs(m_orthoRotStartEulerDeg.y) < 1e-3f &&
                        std::abs(m_orthoRotStartEulerDeg.z) < 1e-3f) {
                        return glm::vec3{m_orthoRotStartEulerDeg.x + worldDeg, 0.0f, 0.0f};
                    }
                    const glm::quat qNew = glm::normalize(qDelta * m_orthoRotStartQuat);
                    return core::Transform::fromMatrix(glm::mat4_cast(qNew)).rotationDeg;
                };

                if (selectedObj != nullptr) {
                    const glm::vec3 nextEuler = computeNextEuler();
                    if (selectedObj->transform.rotationDeg != nextEuler) {
                        selectedObj->transform.rotationDeg = nextEuler;
                        changed = true;
                    }
                } else if (selectedLight != nullptr) {
                    const glm::vec3 nextEuler = computeNextEuler();
                    if (selectedLight->transform.rotationDeg != nextEuler) {
                        selectedLight->transform.rotationDeg = nextEuler;
                        changed = true;
                    }
                } else if (selection.kind == scene::SelectionKind::RenderCamera) {
                    scene::Camera& rc = scene.renderCamera();
                    const glm::vec3 newFwd = glm::normalize(qDelta * m_orthoRotStartCamForward);
                    const glm::vec3 newTarget = rc.position + newFwd * m_orthoRotCamDist;
                    if (rc.target != newTarget) {
                        rc.target = newTarget;
                        changed = true;
                    }
                }
            }
        }
    }

    // Draw crisp clipped 2D rotation ring + active angle pie sector + live degree readout.
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(ImVec2(imageMin.x, imageMin.y),
                           ImVec2(imageMin.x + imageSize.x, imageMin.y + imageSize.y), true);

    const bool isDraggingThis = m_orthoRotDragging && (m_orthoRotOwnerSlot == slot);
    const ImU32 activeHighlight = IM_COL32(252, 210, 68, 255);
    const ImU32 inactiveColor = IM_COL32(150, 155, 165, 120);
    const ImU32 ringColor = isDraggingThis || overRing
                                ? activeHighlight
                                : (allowInteraction ? baseRingColor : inactiveColor);
    const float ringThickness = (isDraggingThis || overRing) ? 4.5f : 3.2f;

    // Filled angle sector while actively dragging (triangle fan supports full +/-360 deg cleanly)
    if (isDraggingThis && std::abs(appliedWorldRad) > 1e-4f) {
        const float startScreenAng = m_orthoRotStartMouseAngle;
        const float sweepScreenRad = -appliedWorldRad; // Match screen clockwise sign
        const float clampedSweep = std::clamp(sweepScreenRad, -2.0f * core::kPi, 2.0f * core::kPi);
        constexpr int kPieSegments = 48;
        const ImU32 fillCol = IM_COL32(252, 210, 68, 60);
        ImVec2 firstEdge{};
        ImVec2 prevEdge{};
        for (int i = 0; i <= kPieSegments; ++i) {
            const float frac = static_cast<float>(i) / static_cast<float>(kPieSegments);
            const float ang = startScreenAng + clampedSweep * frac;
            const ImVec2 edge(centerScreen.x + std::cos(ang) * ringRadius,
                              centerScreen.y + std::sin(ang) * ringRadius);
            if (i == 0) {
                firstEdge = edge;
            } else {
                drawList->AddTriangleFilled(centerScreen, prevEdge, edge, fillCol);
            }
            prevEdge = edge;
        }
        drawList->AddLine(centerScreen, firstEdge, IM_COL32(255, 255, 255, 190), 1.5f);
        drawList->AddLine(centerScreen, prevEdge, activeHighlight, 2.5f);
    }

    // Main 360-degree circle + center pivot dot
    drawList->AddCircle(centerScreen, ringRadius, IM_COL32(0, 0, 0, 110), 64, ringThickness + 2.0f);
    drawList->AddCircle(centerScreen, ringRadius, ringColor, 64, ringThickness);
    drawList->AddCircleFilled(centerScreen, 4.0f, ringColor, 16);

    // Axis badge or live degree label
    char label[48]{};
    if (isDraggingThis) {
        std::snprintf(label, sizeof(label), "%s: %+.1f deg", axisName,
                      appliedWorldRad * core::kRadToDeg);
    } else {
        std::snprintf(label, sizeof(label), "%s", axisName);
    }
    const ImVec2 labelPos(centerScreen.x + ringRadius + 6.0f, centerScreen.y - 8.0f);
    drawList->AddText(ImVec2(labelPos.x + 1.0f, labelPos.y + 1.0f), IM_COL32(0, 0, 0, 200), label);
    drawList->AddText(labelPos, ringColor, label);

    drawList->PopClipRect();
    return changed;
}

bool QuadViewport::drawScaleGizmo(uint32_t slot, const ViewportPaneState& pane,
                                  const scene::Camera& activeCam, glm::vec2 imageMin,
                                  glm::vec2 imageSize, scene::Scene& scene,
                                  const scene::Selection& selection, scene::UndoStack& undoStack,
                                  bool allowInteraction, bool& outGizmoHovered) {
    outGizmoHovered = false;

    core::Transform* targetTransform = nullptr;
    if (selection.kind == scene::SelectionKind::Object) {
        if (auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            targetTransform = &obj->transform;
        }
    } else if (selection.kind == scene::SelectionKind::Light) {
        if (auto* light = scene.findLight(core::LightId{selection.id})) {
            targetTransform = &light->transform;
        }
    }
    if (targetTransform == nullptr) {
        return false;
    }

    const float aspect = imageSize.y > 0.0f ? (imageSize.x / imageSize.y) : 1.0f;
    const glm::mat4 vp = activeCam.projectionMatrixZO(aspect) * activeCam.viewMatrix();
    const glm::vec3 worldPos = targetTransform->position;

    auto projectToScreen = [&](const glm::vec3& p, ImVec2& outScreen) noexcept -> bool {
        const glm::vec4 clip = vp * glm::vec4{p, 1.0f};
        if (!pane.isOrtho && clip.w <= 1e-4f) {
            return false;
        }
        if (std::abs(clip.w) < 1e-6f) {
            return false;
        }
        const glm::vec3 ndc = glm::vec3{clip} / clip.w;
        outScreen = ImVec2(imageMin.x + (ndc.x * 0.5f + 0.5f) * imageSize.x,
                           imageMin.y + (0.5f - ndc.y * 0.5f) * imageSize.y);
        return true;
    };

    ImVec2 centerScreen{};
    if (!projectToScreen(worldPos, centerScreen)) {
        return false;
    }

    // Scale always operates in the object's local orthonormal basis to avoid shearing.
    const glm::mat3 localRot = glm::mat3_cast(targetTransform->rotationQuat());
    const std::array<glm::vec3, 3> localAxes = {
        glm::normalize(localRot[0]),
        glm::normalize(localRot[1]),
        glm::normalize(localRot[2]),
    };
    const glm::vec3 camForward = activeCam.forward();
    const float camDist = std::max(0.5f, glm::length(worldPos - activeCam.position));
    const float probeStep = pane.isOrtho ? 0.25f : (0.04f * camDist);
    const float axisLenPx = std::clamp(std::min(imageSize.x, imageSize.y) * 0.16f, 44.0f, 82.0f);

    struct AxisScreenInfo {
        bool visible = false;
        glm::vec2 dir2D{1.0f, 0.0f};
        ImVec2 tipScreen{};
    };
    std::array<AxisScreenInfo, 3> axisInfo{};
    for (int i = 0; i < 3; ++i) {
        if (pane.isOrtho &&
            std::abs(glm::dot(localAxes[static_cast<size_t>(i)], camForward)) > 0.96f) {
            continue;
        }
        ImVec2 probeScreen{};
        if (!projectToScreen(worldPos + localAxes[static_cast<size_t>(i)] * probeStep,
                             probeScreen)) {
            continue;
        }
        const glm::vec2 delta{probeScreen.x - centerScreen.x, probeScreen.y - centerScreen.y};
        const float len = glm::length(delta);
        if (len < 1.5f) {
            continue;
        }
        const glm::vec2 unitDir = delta / len;
        axisInfo[static_cast<size_t>(i)].visible = true;
        axisInfo[static_cast<size_t>(i)].dir2D = unitDir;
        axisInfo[static_cast<size_t>(i)].tipScreen =
            ImVec2(centerScreen.x + unitDir.x * axisLenPx, centerScreen.y + unitDir.y * axisLenPx);
    }

    // Hit-test center uniform square first, then closest visible axis shaft / tip cube.
    const ImGuiIO& io = ImGui::GetIO();
    const glm::vec2 mousePos{io.MousePos.x, io.MousePos.y};
    const glm::vec2 centerVec{centerScreen.x, centerScreen.y};
    int hoveredAxis = -1;

    if (allowInteraction && !m_scaleDragging && !m_gizmoWasUsing && !m_orthoRotDragging) {
        constexpr float kCenterHitHalfPx = 11.0f;
        if (std::abs(mousePos.x - centerVec.x) <= kCenterHitHalfPx &&
            std::abs(mousePos.y - centerVec.y) <= kCenterHitHalfPx) {
            hoveredAxis = 3; // Uniform XYZ scale
        } else {
            constexpr float kShaftHitPx = 10.0f;
            float bestDist = kShaftHitPx;
            for (int i = 0; i < 3; ++i) {
                const auto& info = axisInfo[static_cast<size_t>(i)];
                if (!info.visible) {
                    continue;
                }
                const glm::vec2 segStart = centerVec + info.dir2D * 10.0f;
                const glm::vec2 segEnd{info.tipScreen.x, info.tipScreen.y};
                const glm::vec2 seg = segEnd - segStart;
                const float segLenSq = glm::dot(seg, seg);
                const float t =
                    (segLenSq > 1e-4f)
                        ? std::clamp(glm::dot(mousePos - segStart, seg) / segLenSq, 0.0f, 1.0f)
                        : 0.0f;
                const glm::vec2 closest = segStart + seg * t;
                const float dist = glm::length(mousePos - closest);
                const float tipDist = glm::length(mousePos - segEnd);
                const float effectiveDist = std::min(dist, tipDist * 0.85f);
                if (effectiveDist <= bestDist) {
                    bestDist = effectiveDist;
                    hoveredAxis = i;
                }
            }
        }
    }

    const bool ownsDrag = m_scaleDragging && (m_scaleOwnerSlot == slot);
    outGizmoHovered = ownsDrag || (hoveredAxis >= 0);

    bool changed = false;

    // Begin scale drag on left-click over a handle.
    if (hoveredAxis >= 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        !ImGui::IsAnyItemHovered() && !ImGui::IsAnyItemActive()) {
        m_scaleDragging = true;
        m_scaleOwnerSlot = slot;
        m_scaleDragAxis = hoveredAxis;
        m_scaleDragStartMouse = mousePos;
        m_scaleDragAxisDir2D = (hoveredAxis < 3) ? axisInfo[static_cast<size_t>(hoveredAxis)].dir2D
                                                 : glm::vec2{0.70710678f, -0.70710678f};
        m_scaleDragAxisLenPx = axisLenPx;
        m_scaleDragStartScale = targetTransform->safeScale();
        m_preDragSnapshot = scene;
        outGizmoHovered = true;
    }

    float currentFactor = 1.0f;
    if (m_scaleDragging && m_scaleOwnerSlot == slot) {
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            m_scaleDragging = false;
            m_scaleDragAxis = -1;
            if (m_preDragSnapshot.has_value()) {
                if (*m_preDragSnapshot != scene) {
                    undoStack.pushUndoState(std::move(*m_preDragSnapshot), "Transform");
                }
                m_preDragSnapshot.reset();
            }
        } else {
            const glm::vec2 mouseDelta = mousePos - m_scaleDragStartMouse;
            const float projPx = glm::dot(mouseDelta, m_scaleDragAxisDir2D);
            const float normDelta = projPx / std::max(m_scaleDragAxisLenPx, 20.0f);
            // C^1-continuous across 1.0x: linear growth outward (+1 handle length = 2x), smooth
            // exponential shrink inward so pulling back never slams violently into zero/flip.
            currentFactor =
                (normDelta >= 0.0f) ? (1.0f + normDelta) : std::exp(std::max(normDelta, -6.0f));
            currentFactor = std::clamp(currentFactor, 0.01f, 100.0f);

            glm::vec3 nextScale = m_scaleDragStartScale;
            auto snapComp = [&](float v) noexcept -> float {
                if (m_snapEnabled && m_scaleSnap > 1e-4f) {
                    v = std::round(v / m_scaleSnap) * m_scaleSnap;
                }
                return v;
            };

            if (m_scaleDragAxis >= 0 && m_scaleDragAxis < 3) {
                nextScale[m_scaleDragAxis] =
                    snapComp(m_scaleDragStartScale[m_scaleDragAxis] * currentFactor);
            } else if (m_scaleDragAxis == 3) {
                nextScale = glm::vec3{
                    snapComp(m_scaleDragStartScale.x * currentFactor),
                    snapComp(m_scaleDragStartScale.y * currentFactor),
                    snapComp(m_scaleDragStartScale.z * currentFactor),
                };
            }

            core::Transform tmp = *targetTransform;
            tmp.scale = nextScale;
            nextScale = tmp.safeScale();
            if (targetTransform->scale != nextScale) {
                targetTransform->scale = nextScale;
                changed = true;
            }
        }
    }

    // Draw constant-size studio Scale gizmo (shafts + square cube caps + center uniform square).
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(ImVec2(imageMin.x, imageMin.y),
                           ImVec2(imageMin.x + imageSize.x, imageMin.y + imageSize.y), true);

    const bool isDraggingThis = m_scaleDragging && (m_scaleOwnerSlot == slot);
    const std::array<ImU32, 3> axisColors = {
        IM_COL32(236, 86, 86, 240),  // X = Red
        IM_COL32(82, 208, 96, 240),  // Y = Green
        IM_COL32(82, 158, 250, 240), // Z = Blue
    };
    const std::array<const char*, 3> axisNames = {"X", "Y", "Z"};
    const ImU32 activeHighlight = IM_COL32(252, 210, 68, 255);
    const ImU32 inactiveColor = IM_COL32(150, 155, 165, 120);
    const ImU32 outlineColor = IM_COL32(0, 0, 0, 165);

    for (int i = 0; i < 3; ++i) {
        const auto& info = axisInfo[static_cast<size_t>(i)];
        if (!info.visible) {
            continue;
        }
        const bool isActiveAxis =
            (isDraggingThis && (m_scaleDragAxis == i || m_scaleDragAxis == 3)) ||
            (!isDraggingThis && hoveredAxis == i);
        const ImU32 col =
            isActiveAxis ? activeHighlight
                         : (allowInteraction ? axisColors[static_cast<size_t>(i)] : inactiveColor);
        const float thickness = isActiveAxis ? 4.5f : 3.4f;
        const float capHalf = isActiveAxis ? 6.0f : 5.0f;

        // Subtle dark halo + colored fixed-length shaft
        drawList->AddLine(centerScreen, info.tipScreen, outlineColor, thickness + 2.0f);
        drawList->AddLine(centerScreen, info.tipScreen, col, thickness);

        // Square cube-cap handle at the tip
        const ImVec2 capMin(info.tipScreen.x - capHalf, info.tipScreen.y - capHalf);
        const ImVec2 capMax(info.tipScreen.x + capHalf, info.tipScreen.y + capHalf);
        drawList->AddRectFilled(ImVec2(capMin.x - 1.0f, capMin.y - 1.0f),
                                ImVec2(capMax.x + 1.0f, capMax.y + 1.0f), outlineColor, 1.5f);
        drawList->AddRectFilled(capMin, capMax, col, 1.5f);

        // Small axis letter beside tip when idle
        if (!isDraggingThis) {
            const ImVec2 txtPos(info.tipScreen.x + info.dir2D.x * 10.0f - 3.0f,
                                info.tipScreen.y + info.dir2D.y * 10.0f - 7.0f);
            drawList->AddText(ImVec2(txtPos.x + 1.0f, txtPos.y + 1.0f), outlineColor,
                              axisNames[static_cast<size_t>(i)]);
            drawList->AddText(txtPos, col, axisNames[static_cast<size_t>(i)]);
        }
    }

    // Center uniform XYZ scale square
    const bool centerActive =
        (isDraggingThis && m_scaleDragAxis == 3) || (!isDraggingThis && hoveredAxis == 3);
    const ImU32 centerCol = centerActive
                                ? activeHighlight
                                : (allowInteraction ? IM_COL32(242, 244, 248, 240) : inactiveColor);
    const float centerHalf = centerActive ? 7.0f : 6.0f;
    drawList->AddRectFilled(
        ImVec2(centerScreen.x - centerHalf - 1.5f, centerScreen.y - centerHalf - 1.5f),
        ImVec2(centerScreen.x + centerHalf + 1.5f, centerScreen.y + centerHalf + 1.5f),
        outlineColor, 2.0f);
    drawList->AddRectFilled(ImVec2(centerScreen.x - centerHalf, centerScreen.y - centerHalf),
                            ImVec2(centerScreen.x + centerHalf, centerScreen.y + centerHalf),
                            centerCol, 1.5f);

    // Live numeric readout while actively scaling
    if (isDraggingThis) {
        char readout[64]{};
        if (m_scaleDragAxis >= 0 && m_scaleDragAxis < 3) {
            std::snprintf(readout, sizeof(readout), "%s: %.2f (%.2fx)",
                          axisNames[static_cast<size_t>(m_scaleDragAxis)],
                          targetTransform->scale[m_scaleDragAxis], currentFactor);
        } else {
            std::snprintf(readout, sizeof(readout), "XYZ: %.2fx (%.2f, %.2f, %.2f)", currentFactor,
                          targetTransform->scale.x, targetTransform->scale.y,
                          targetTransform->scale.z);
        }
        const ImVec2 pillPos(centerScreen.x + 16.0f, centerScreen.y + 16.0f);
        const ImVec2 txtSz = ImGui::CalcTextSize(readout);
        drawList->AddRectFilled(ImVec2(pillPos.x - 5.0f, pillPos.y - 3.0f),
                                ImVec2(pillPos.x + txtSz.x + 5.0f, pillPos.y + txtSz.y + 3.0f),
                                IM_COL32(18, 20, 24, 215), 4.0f);
        drawList->AddText(pillPos, activeHighlight, readout);
    }

    drawList->PopClipRect();
    return changed;
}

} // namespace rs::editor
