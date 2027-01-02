#include "editor/quad_viewport.hpp"

#include "core/math.hpp"
#include "gfx/gizmo_math.hpp"
#include "render/denoiser.hpp"
#include "scene/camera.hpp"
#include "scene/light.hpp"
#include "scene/picking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>
#include <imgui_internal.h>
#include <SDL3/SDL.h>
#include <string>
#include <utility>

namespace rs::editor {

namespace {

constexpr float kOrthoMinHalfHeight = 0.02f;
constexpr float kOrthoMaxHalfHeight = 200.0f;
constexpr float kOrbitMinDistance = 0.08f;
constexpr float kOrbitMaxDistance = 200.0f;
constexpr float kOrbitMaxPitchDeg = 89.0f;
constexpr float kOrbitSensitivityDegPerPx = 0.35f;
constexpr float kFlyLookSensitivityDegPerPt = 0.18f;
constexpr float kFlyMinSpeed = 0.5f;
constexpr float kFlyMaxSpeed = 60.0f;
constexpr float kFlySprintMultiplier = 2.8f;
constexpr float kFlySlowMultiplier = 0.30f;
constexpr float kFlyMaxRawDeltaPerEvent = 500.0f;
constexpr float kLeftPanDragThresholdPx = 4.0f;
constexpr float kPickMaxDragDistanceSq = kLeftPanDragThresholdPx * kLeftPanDragThresholdPx;
constexpr int64_t kWheelZoomCoalesceMs = 250;

[[nodiscard]] float currentUiScale() noexcept {
    return std::max(ImGui::GetFontSize() / 15.0f, 1.0f);
}

[[nodiscard]] SDL_Window* sdlWindowFromImGuiViewport(const ImGuiViewport* viewport) noexcept {
    if (viewport == nullptr || viewport->PlatformHandle == nullptr) {
        return nullptr;
    }
    const auto windowId =
        static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(viewport->PlatformHandle));
    return (windowId != 0) ? SDL_GetWindowFromID(windowId) : nullptr;
}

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

[[nodiscard]] const char* viewModeLabel(ViewportViewMode mode) noexcept {
    switch (mode) {
    case ViewportViewMode::Perspective:
        return "Perspective";
    case ViewportViewMode::RenderCamera:
        return "Render Camera";
    case ViewportViewMode::Top:
        return "Top";
    case ViewportViewMode::Bottom:
        return "Bottom";
    case ViewportViewMode::Front:
        return "Front";
    case ViewportViewMode::Back:
        return "Back";
    case ViewportViewMode::Right:
        return "Right";
    case ViewportViewMode::Left:
        return "Left";
    }
    return "Perspective";
}

enum class PaneIcon {
    Shaded,
    Wireframe,
    ShadedWireframe,
    Grid,
    Maximize,
    Quad,
};

bool drawPaneIconButton(const char* id, PaneIcon icon, bool active, const char* tooltip) {
    const float uiScale = currentUiScale();
    const ImVec2 btnSize(std::round(22.0f * uiScale),
                         std::max(ImGui::GetFrameHeight(), std::round(18.0f * uiScale)));
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 0.90f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.90f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.18f, 0.40f, 0.74f, 1.0f));
    }

    const bool clicked = ImGui::Button(id, btnSize);
    const ImVec2 rMin = ImGui::GetItemRectMin();
    const ImVec2 rMax = ImGui::GetItemRectMax();
    const float cx = std::floor((rMin.x + rMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((rMin.y + rMax.y) * 0.5f) + 0.5f;

    const ImU32 col = active ? IM_COL32(255, 255, 255, 255) : ImGui::GetColorU32(ImGuiCol_Text);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    switch (icon) {
    case PaneIcon::Shaded: {
        // Solid shaded sphere icon with subtle specular crescent
        const float r = 4.6f * uiScale;
        const float cOff = 1.4f * uiScale;
        dl->AddCircleFilled(ImVec2(cx, cy), r, col, 20);
        dl->AddCircleFilled(ImVec2(cx - cOff, cy - cOff), cOff, IM_COL32(40, 44, 52, 90), 12);
        break;
    }
    case PaneIcon::Wireframe: {
        // Wireframe sphere icon (circle + equator + vertical meridian)
        const float r = 4.6f * uiScale;
        dl->AddCircle(ImVec2(cx, cy), r, col, 20, 1.2f * uiScale);
        dl->AddLine(ImVec2(cx - r, cy), ImVec2(cx + r, cy), col, 1.0f * uiScale);
        dl->AddLine(ImVec2(cx, cy - r), ImVec2(cx, cy + r), col, 1.0f * uiScale);
        break;
    }
    case PaneIcon::ShadedWireframe: {
        // Shaded + Wireframe sphere (soft translucent fill + crisp wireframe cross)
        const float r = 4.6f * uiScale;
        dl->AddCircleFilled(ImVec2(cx, cy), r, IM_COL32(220, 226, 236, 95), 20);
        dl->AddCircle(ImVec2(cx, cy), r, col, 20, 1.2f * uiScale);
        dl->AddLine(ImVec2(cx - r, cy), ImVec2(cx + r, cy), col, 1.0f * uiScale);
        dl->AddLine(ImVec2(cx, cy - r), ImVec2(cx, cy + r), col, 1.0f * uiScale);
        break;
    }
    case PaneIcon::Grid: {
        // Crisp 3x3 grid icon
        const float hw = 4.8f * uiScale;
        const float hh = 4.2f * uiScale;
        const float sx = 1.6f * uiScale;
        const float sy = 1.4f * uiScale;
        dl->AddRect(ImVec2(cx - hw, cy - hh), ImVec2(cx + hw, cy + hh), col, 0.5f * uiScale, 0,
                    1.1f * uiScale);
        dl->AddLine(ImVec2(cx - sx, cy - hh), ImVec2(cx - sx, cy + hh), col, 1.0f * uiScale);
        dl->AddLine(ImVec2(cx + sx, cy - hh), ImVec2(cx + sx, cy + hh), col, 1.0f * uiScale);
        dl->AddLine(ImVec2(cx - hw, cy - sy), ImVec2(cx + hw, cy - sy), col, 1.0f * uiScale);
        dl->AddLine(ImVec2(cx - hw, cy + sy), ImVec2(cx + hw, cy + sy), col, 1.0f * uiScale);
        break;
    }
    case PaneIcon::Maximize: {
        // Single full-frame expand icon
        const float hw = 4.8f * uiScale;
        const float hh = 4.0f * uiScale;
        const float ix = 2.6f * uiScale;
        const float iy = 1.8f * uiScale;
        const float tx = 0.9f * uiScale;
        const float ty = 0.1f * uiScale;
        dl->AddRect(ImVec2(cx - hw, cy - hh), ImVec2(cx + hw, cy + hh), col, 0.5f * uiScale, 0,
                    1.2f * uiScale);
        dl->AddLine(ImVec2(cx - ix, cy - iy), ImVec2(cx - ix, cy - ty), col, 1.1f * uiScale);
        dl->AddLine(ImVec2(cx - ix, cy - iy), ImVec2(cx - tx, cy - iy), col, 1.1f * uiScale);
        dl->AddLine(ImVec2(cx + ix, cy + iy), ImVec2(cx + ix, cy + ty), col, 1.1f * uiScale);
        dl->AddLine(ImVec2(cx + ix, cy + iy), ImVec2(cx + tx, cy + iy), col, 1.1f * uiScale);
        break;
    }
    case PaneIcon::Quad: {
        // Crisp 2x2 quad-view icon
        const float hw = 4.8f * uiScale;
        const float hh = 4.0f * uiScale;
        const float gx = 0.7f * uiScale;
        const float gy = 0.6f * uiScale;
        const float rnd = 0.5f * uiScale;
        const float st = 1.1f * uiScale;
        dl->AddRect(ImVec2(cx - hw, cy - hh), ImVec2(cx - gx, cy - gy), col, rnd, 0, st);
        dl->AddRect(ImVec2(cx + gx, cy - hh), ImVec2(cx + hw, cy - gy), col, rnd, 0, st);
        dl->AddRect(ImVec2(cx - hw, cy + gy), ImVec2(cx - gx, cy + hh), col, rnd, 0, st);
        dl->AddRect(ImVec2(cx + gx, cy + gy), ImVec2(cx + hw, cy + hh), col, rnd, 0, st);
        break;
    }
    }

    if (active) {
        ImGui::PopStyleColor(3);
    }

    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

struct RenderCameraFrameRect {
    ImVec2 min{0.0f, 0.0f};
    ImVec2 max{0.0f, 0.0f};
    float width = 1.0f;
    float height = 1.0f;
    float padX = 0.0f;
    float padY = 0.0f;
};

[[nodiscard]] RenderCameraFrameRect
computeRenderCameraFrameRect(ImVec2 imageMin, float canvasW, float canvasH, float viewportAspect,
                             const scene::RenderSettings& settings) noexcept {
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
    return RenderCameraFrameRect{frameMin, frameMax, frameW, frameH, padX, padY};
}

/// Adjusts the Render Camera's vertical extent when the viewport is narrower than the render
/// aspect ratio (`viewportAspect < targetAspect`) so the OpenGL projection, TransformGizmo, and
/// CPU picking match the ray-traced image inside `[frameMin, frameMax]` pixel-for-pixel.
[[nodiscard]] scene::Camera makeAspectMatchedRenderCamera(const scene::Camera& renderCam,
                                                          float viewportAspect,
                                                          float targetAspect) noexcept {
    scene::Camera adjusted = renderCam;
    const float safeTarget = std::max(0.01f, targetAspect);
    if (viewportAspect > 1e-4f && viewportAspect < safeTarget) {
        const float scale = safeTarget / viewportAspect;
        if (adjusted.projection == scene::ProjectionType::Perspective) {
            const float halfRad =
                std::clamp(adjusted.fovYDeg, 1.0f, 179.0f) * 0.5f * core::kDegToRad;
            const float adjustedHalfRad = std::atan(std::tan(halfRad) * scale);
            adjusted.fovYDeg = std::clamp(adjustedHalfRad * 2.0f * core::kRadToDeg, 1.0f, 179.0f);
        } else {
            adjusted.orthoHalfHeight *= scale;
        }
    }
    return adjusted;
}

[[nodiscard]] bool drawRenderPreviewToggleButton(bool active, bool isRendering, bool compact,
                                                 bool subtleStudioStyle = false) {
    const float uiScale = currentUiScale();
    const char* label = subtleStudioStyle
                            ? "Preview"
                            : (compact ? "Preview" : (active ? "Live Preview" : "Render Preview"));
    const ImVec2 textSz = ImGui::CalcTextSize(label);
    const float padLeft = std::round(7.0f * uiScale);
    const float iconW = std::round(10.0f * uiScale);
    const float iconGap = std::round(5.0f * uiScale);
    const float padRight = std::round(8.0f * uiScale);
    const float btnW = padLeft + iconW + iconGap + textSz.x + padRight;
    const float btnH = ImGui::GetFrameHeight();
    const float rounding = 3.0f * uiScale;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
    if (subtleStudioStyle) {
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.24f, 0.22f, 0.96f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.32f, 0.28f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.13f, 0.20f, 0.18f, 1.0f));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.17f, 0.19f, 0.23f, 0.95f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.23f, 0.26f, 0.32f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.14f, 0.16f, 0.20f, 1.0f));
        }
    } else if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.11f, 0.68f, 0.37f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.15f, 0.78f, 0.44f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.09f, 0.56f, 0.30f, 1.0f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.10f, 0.58f, 0.32f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.14f, 0.70f, 0.39f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.08f, 0.48f, 0.26f, 1.0f));
    }

    const bool clicked = ImGui::Button("##PaneRenderPreview", ImVec2(btnW, btnH));

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    if (subtleStudioStyle) {
        dl->AddRect(bMin, bMax, active ? IM_COL32(58, 206, 128, 175) : IM_COL32(82, 90, 104, 130),
                    rounding, 0, 1.0f * uiScale);
    } else if (active) {
        dl->AddRect(bMin, bMax, IM_COL32(150, 255, 200, 230), rounding, 0, 1.25f * uiScale);
    } else {
        dl->AddRect(bMin, bMax, IM_COL32(95, 235, 155, 145), rounding, 0, 1.0f * uiScale);
    }

    const float iconCx = std::floor(bMin.x + padLeft + iconW * 0.5f) + 0.5f;
    const float iconCy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;
    if (active) {
        const ImU32 haloCol =
            subtleStudioStyle
                ? (isRendering ? IM_COL32(72, 238, 146, 110) : IM_COL32(56, 224, 132, 70))
                : (isRendering ? IM_COL32(255, 255, 255, 125) : IM_COL32(215, 255, 230, 85));
        const ImU32 dotCol =
            subtleStudioStyle ? IM_COL32(62, 232, 138, 250) : IM_COL32(255, 255, 255, 250);
        dl->AddCircleFilled(ImVec2(iconCx, iconCy), 4.6f * uiScale, haloCol, 14);
        dl->AddCircleFilled(ImVec2(iconCx, iconCy), 2.8f * uiScale, dotCol, 12);
    } else {
        // Crisp right-pointing play triangle
        dl->AddTriangleFilled(ImVec2(iconCx - 2.6f * uiScale, iconCy - 3.6f * uiScale),
                              ImVec2(iconCx - 2.6f * uiScale, iconCy + 3.6f * uiScale),
                              ImVec2(iconCx + 3.6f * uiScale, iconCy),
                              subtleStudioStyle ? IM_COL32(190, 200, 214, 230)
                                                : IM_COL32(255, 255, 255, 248));
    }

    const float textX = bMin.x + padLeft + iconW + iconGap;
    const float textY = std::floor((bMin.y + bMax.y - textSz.y) * 0.5f);
    dl->AddText(ImVec2(textX, textY),
                (subtleStudioStyle && !active) ? IM_COL32(196, 204, 216, 235)
                                               : IM_COL32(246, 250, 255, 252),
                label);

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip(
            "%s", active
                      ? "Live ray-traced preview active (click to return to interactive viewport)"
                      : "Render live ray-traced preview directly over this viewport");
    }
    return clicked;
}

[[nodiscard]] bool drawPreviewSettingsGearButton(bool popupOpen, bool previewActive) {
    const float uiScale = currentUiScale();
    const float btnH = ImGui::GetFrameHeight();
    const float btnW = std::max(std::round(20.0f * uiScale), btnH);
    const float rounding = 3.0f * uiScale;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
    if (popupOpen) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.56f, 0.34f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.64f, 0.39f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.12f, 0.46f, 0.28f, 1.0f));
    } else if (previewActive) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.10f, 0.44f, 0.26f, 0.95f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.14f, 0.58f, 0.34f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.08f, 0.38f, 0.22f, 1.0f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.24f, 0.20f, 0.92f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.40f, 0.28f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.10f, 0.32f, 0.22f, 1.0f));
    }

    const bool clicked = ImGui::Button("##PanePreviewSettings", ImVec2(btnW, btnH));

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddRect(bMin, bMax, popupOpen ? IM_COL32(150, 255, 200, 235) : IM_COL32(95, 225, 155, 125),
                rounding, 0, 1.0f * uiScale);

    // Crisp 6-tooth studio gear vector glyph
    const float cx = std::floor((bMin.x + bMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;
    const ImU32 col =
        (popupOpen || previewActive) ? IM_COL32(250, 255, 252, 250) : IM_COL32(205, 236, 218, 235);
    constexpr float kTwoPi = 6.28318530717958647692f;
    dl->AddCircle(ImVec2(cx, cy), 3.1f * uiScale, col, 14, 1.25f * uiScale);
    dl->AddCircleFilled(ImVec2(cx, cy), 1.15f * uiScale, col, 10);
    for (int i = 0; i < 6; ++i) {
        const float a = static_cast<float>(i) * (kTwoPi / 6.0f);
        const float ca = std::cos(a);
        const float sa = std::sin(a);
        dl->AddLine(ImVec2(cx + ca * 3.4f * uiScale, cy + sa * 3.4f * uiScale),
                    ImVec2(cx + ca * 5.2f * uiScale, cy + sa * 5.2f * uiScale), col,
                    1.6f * uiScale);
    }

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("Live Preview Settings");
    }
    return clicked;
}

void drawPreviewSettingsPopover(ViewportPreviewSettings& settings,
                                const std::vector<render::RenderEngineInfo>& engines,
                                ViewportRenderStudioBar* studioBar) {
    const float uiScale = currentUiScale();
    const bool hideEngineSelector = (studioBar != nullptr && studioBar->active);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(std::round(11.0f * uiScale), std::round(10.0f * uiScale)));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                        ImVec2(std::round(6.0f * uiScale), std::round(7.0f * uiScale)));
    if (ImGui::BeginPopup("##PanePreviewSettingsPopup")) {
        const float kLabelW = std::round(88.0f * uiScale);
        const float kControlW = std::round(206.0f * uiScale);
        const float kTotalW = kLabelW + kControlW;

        ImGui::TextUnformatted("Live Preview");
        ImGui::Separator();

        const float rowStartX = ImGui::GetCursorPosX();

        // Engine selector (omitted in Render Studio where the header bar hosts the unified picker)
        if (!hideEngineSelector) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Engine");
            ImGui::SameLine(rowStartX + kLabelW);
            ImGui::SetNextItemWidth(kControlW);

            const char* curEngineLabel = "Default";
            for (const auto& info : engines) {
                if (info.id == settings.engineId) {
                    curEngineLabel = info.displayName.c_str();
                    break;
                }
            }
            if (ImGui::BeginCombo("##PreviewEngine", curEngineLabel)) {
                for (const auto& info : engines) {
                    const bool selected = (info.id == settings.engineId);
                    if (ImGui::Selectable(info.displayName.c_str(), selected)) {
                        settings.engineId = info.id;
                        const uint32_t engineMaxBounces =
                            settings.engineId.starts_with("pathtracer_") ? 16u : 12u;
                        settings.maxBounces = std::clamp(settings.maxBounces, 1u, engineMaxBounces);
                        if (studioBar != nullptr) {
                            studioBar->selectedEngineId = info.id;
                            studioBar->engineChanged = true;
                        }
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) &&
                        !info.details.empty()) {
                        ImGui::SetTooltip("%s", info.details.c_str());
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }
        }

        // Quality presets (preserve selected Engine)
        const PreviewQualityPreset curPreset = settings.matchingPreset();
        auto drawPresetBtn = [&](const char* label, PreviewQualityPreset preset, float btnW) {
            const bool active = (curPreset == preset);
            if (active) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.11f, 0.64f, 0.36f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.15f, 0.74f, 0.42f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.09f, 0.54f, 0.30f, 1.0f));
            }
            if (ImGui::Button(label, ImVec2(btnW, 0.0f))) {
                settings.applyPreset(preset);
            }
            if (active) {
                ImGui::PopStyleColor(3);
            }
        };

        const float presetGap = std::round(4.0f * uiScale);
        const float presetBtnW = (kTotalW - 2.0f * presetGap) / 3.0f;
        drawPresetBtn("Fast", PreviewQualityPreset::Fast, presetBtnW);
        ImGui::SameLine(0.0f, presetGap);
        drawPresetBtn("Balanced", PreviewQualityPreset::Balanced, presetBtnW);
        ImGui::SameLine(0.0f, presetGap);
        drawPresetBtn("High", PreviewQualityPreset::High, presetBtnW);

        // Compute budget sliders
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Samples");
        ImGui::SameLine(rowStartX + kLabelW);
        ImGui::SetNextItemWidth(kControlW);
        int spp = static_cast<int>(std::clamp(settings.samplesPerPixel, 1u, 256u));
        if (ImGui::SliderInt("##PreviewSamples", &spp, 1, 256, "%d",
                             ImGuiSliderFlags_AlwaysClamp)) {
            settings.samplesPerPixel = static_cast<uint32_t>(std::clamp(spp, 1, 256));
        }

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Max Bounces");
        ImGui::SameLine(rowStartX + kLabelW);
        ImGui::SetNextItemWidth(kControlW);
        const int maxBouncesCap = settings.engineId.starts_with("pathtracer_") ? 16 : 12;
        settings.maxBounces =
            std::clamp(settings.maxBounces, 1u, static_cast<uint32_t>(maxBouncesCap));
        int bounces = static_cast<int>(settings.maxBounces);
        if (ImGui::SliderInt("##PreviewBounces", &bounces, 1, maxBouncesCap, "%d",
                             ImGuiSliderFlags_AlwaysClamp)) {
            settings.maxBounces = static_cast<uint32_t>(std::clamp(bounces, 1, maxBouncesCap));
        }

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Resolution");
        ImGui::SameLine(rowStartX + kLabelW);
        ImGui::SetNextItemWidth(kControlW);
        int resPct =
            std::clamp(static_cast<int>(std::lround(settings.resolutionScale * 100.0f)), 25, 100);
        if (ImGui::SliderInt("##PreviewResolution", &resPct, 25, 100, "%d%%",
                             ImGuiSliderFlags_AlwaysClamp)) {
            resPct = std::clamp(resPct, 25, 100);
            resPct = std::clamp(((resPct + 2) / 5) * 5, 25, 100);
            settings.resolutionScale = static_cast<float>(resPct) * 0.01f;
        }

        if (settings.engineId.starts_with("pathtracer_")) {
            ImGui::Checkbox("Denoise", &settings.enableDenoise);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("Smooth path-tracing noise in the live preview");
            }
            if (settings.enableDenoise) {
                constexpr std::array<scene::DenoiserBackend, 3> kPreviewDenoisers = {
                    scene::DenoiserBackend::Svgf,
                    scene::DenoiserBackend::MetalFx,
                    scene::DenoiserBackend::Oidn,
                };
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Denoiser");
                ImGui::SameLine(rowStartX + kLabelW);
                ImGui::SetNextItemWidth(kControlW);
                const char* curLabel =
                    settings.denoiserBackend.has_value()
                        ? render::denoiserBackendDisplayName(*settings.denoiserBackend).data()
                        : "Scene Default";
                if (ImGui::BeginCombo("##PreviewDenoiser", curLabel)) {
                    {
                        const bool isDefault = !settings.denoiserBackend.has_value();
                        if (ImGui::Selectable("Scene Default", isDefault)) {
                            settings.denoiserBackend.reset();
                        }
                        if (isDefault) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    for (const scene::DenoiserBackend b : kPreviewDenoisers) {
                        const bool avail = render::isDenoiserBackendAvailable(b);
                        const bool selected =
                            settings.denoiserBackend.has_value() && *settings.denoiserBackend == b;
                        char itemLabel[96]{};
                        if (avail) {
                            std::snprintf(itemLabel, sizeof(itemLabel), "%s",
                                          render::denoiserBackendDisplayName(b).data());
                        } else {
                            std::snprintf(itemLabel, sizeof(itemLabel), "%s (fallback SVGF)",
                                          render::denoiserBackendDisplayName(b).data());
                        }
                        if (ImGui::Selectable(itemLabel, selected)) {
                            settings.denoiserBackend = b;
                        }
                        if (selected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
            }
        }

        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2);
}

[[nodiscard]] bool drawFlyModeToggleButton(bool active, bool compact) {
    const float uiScale = currentUiScale();
    const char* label =
        active ? (compact ? "Esc" : "Flying (Esc)") : (compact ? "Fly" : "Fly Mode");
    const ImVec2 textSz = ImGui::CalcTextSize(label);
    const float padLeft = std::round(6.0f * uiScale);
    const float iconW = std::round(11.0f * uiScale);
    const float iconGap = std::round(5.0f * uiScale);
    const float padRight = std::round(8.0f * uiScale);
    const float btnW = padLeft + iconW + iconGap + textSz.x + padRight;
    const float btnH = ImGui::GetFrameHeight();
    const float rounding = 3.0f * uiScale;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.46f, 0.86f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.54f, 0.94f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.15f, 0.38f, 0.74f, 1.0f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.23f, 0.31f, 0.95f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.32f, 0.44f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.15f, 0.20f, 0.28f, 1.0f));
    }

    const bool clicked = ImGui::Button("##PaneFlyMode", ImVec2(btnW, btnH));

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddRect(bMin, bMax, active ? IM_COL32(145, 208, 255, 235) : IM_COL32(110, 145, 195, 120),
                rounding, 0, (active ? 1.25f : 1.0f) * uiScale);

    // Crisp first-person reticle / crosshair vector icon
    const float cx = std::floor(bMin.x + padLeft + iconW * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;
    const ImU32 iconCol = active ? IM_COL32(255, 255, 255, 252) : IM_COL32(195, 222, 255, 240);
    const float stroke = 1.15f * uiScale;
    const float outer = 5.2f * uiScale;
    const float inner = 2.3f * uiScale;
    dl->AddCircle(ImVec2(cx, cy), 3.2f * uiScale, iconCol, 14, stroke);
    dl->AddLine(ImVec2(cx - outer, cy), ImVec2(cx - inner, cy), iconCol, stroke);
    dl->AddLine(ImVec2(cx + inner, cy), ImVec2(cx + outer, cy), iconCol, stroke);
    dl->AddLine(ImVec2(cx, cy - outer), ImVec2(cx, cy - inner), iconCol, stroke);
    dl->AddLine(ImVec2(cx, cy + inner), ImVec2(cx, cy + outer), iconCol, stroke);

    const float textX = bMin.x + padLeft + iconW + iconGap;
    const float textY = std::floor((bMin.y + bMax.y - textSz.y) * 0.5f);
    dl->AddText(ImVec2(textX, textY),
                active ? IM_COL32(255, 255, 255, 252) : IM_COL32(226, 236, 248, 245), label);

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip(
            "%s",
            active ? "Fly Mode active — press Esc to exit"
                   : "First-person Fly Mode (WASD walk, E/Space up, Q/C down, Trackpad/Mouse look, "
                     "Scroll speed, Esc exit)");
    }
    return clicked;
}

/// Consistent 2-state `[ Live | Final ]` segmented pill at the far left of the Render Studio
/// viewport header (matching the identical pill in RenderPanel's embedded Final viewer).
void drawStudioLiveFinalSwitcher(bool hasFinal, bool isFinalRendering, bool& outClickFinal) {
    outClickFinal = false;
    const float uiScale = currentUiScale();
    const float btnH = ImGui::GetFrameHeight();
    const float rounding = 3.0f * uiScale;
    const float liveW = std::round(48.0f * uiScale);
    const float finalW = std::round(50.0f * uiScale);
    const float segGap = std::round(2.0f * uiScale);

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
    // Live (active in this 3D Render Camera view)
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.46f, 0.78f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.52f, 0.86f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.15f, 0.40f, 0.70f, 1.0f));
    ImGui::Button("Live##StudioLiveTab", ImVec2(liveW, btnH));
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("Interactive 3D Render Camera — orbit, select & drag gizmos live");
    }

    ImGui::SameLine(0.0f, segGap);
    const bool finalAvailable = hasFinal || isFinalRendering;
    ImGui::BeginDisabled(!finalAvailable);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.19f, 0.24f, 0.95f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.23f, 0.28f, 0.36f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.14f, 0.17f, 0.22f, 1.0f));
    if (ImGui::Button("Final##StudioFinalTab", ImVec2(finalW, btnH))) {
        outClickFinal = true;
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s",
                          finalAvailable
                              ? "Switch to your latest Final Render to inspect pixels or save PNG"
                              : "No Final Render yet — click Render (F9) to generate one");
    }
    ImGui::PopStyleVar();
}

/// THE single primary emerald-green Render action button inside Render Studio.
[[nodiscard]] bool drawPrimaryStudioRenderButton() {
    const float uiScale = currentUiScale();
    const char* label = "Render";
    const ImVec2 textSz = ImGui::CalcTextSize(label);
    const float padLeft = std::round(8.0f * uiScale);
    const float iconW = std::round(9.0f * uiScale);
    const float iconGap = std::round(5.0f * uiScale);
    const float padRight = std::round(9.0f * uiScale);
    const float btnW = padLeft + iconW + iconGap + textSz.x + padRight;
    const float btnH = ImGui::GetFrameHeight();
    const float rounding = 3.0f * uiScale;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.11f, 0.64f, 0.36f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.15f, 0.74f, 0.43f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.09f, 0.54f, 0.30f, 1.0f));

    const bool clicked = ImGui::Button("##StudioRenderFinal", ImVec2(btnW, btnH));

    const ImVec2 bMin = ImGui::GetItemRectMin();
    const ImVec2 bMax = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRect(bMin, bMax, IM_COL32(138, 250, 188, 210), rounding, 0, 1.15f * uiScale);

    // Crisp play triangle glyph
    const float cx = std::floor(bMin.x + padLeft + iconW * 0.5f) + 0.5f;
    const float cy = std::floor((bMin.y + bMax.y) * 0.5f) + 0.5f;
    dl->AddTriangleFilled(ImVec2(cx - 2.6f * uiScale, cy - 3.6f * uiScale),
                          ImVec2(cx - 2.6f * uiScale, cy + 3.6f * uiScale),
                          ImVec2(cx + 3.6f * uiScale, cy), IM_COL32(255, 255, 255, 252));

    const float textX = bMin.x + padLeft + iconW + iconGap;
    const float textY = std::floor((bMin.y + bMax.y - textSz.y) * 0.5f);
    dl->AddText(ImVec2(textX, textY), IM_COL32(255, 255, 255, 252), label);

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("Render full-resolution Final image in-place (F9)");
    }
    return clicked;
}

void drawFlyModeOverlayHud(ImDrawList* drawList, ImVec2 imageMin, float canvasW, float canvasH,
                           float flySpeed) {
    const float uiScale = currentUiScale();
    // Minimal unobtrusive center crosshair reticle
    const float cx = std::floor(imageMin.x + canvasW * 0.5f) + 0.5f;
    const float cy = std::floor(imageMin.y + canvasH * 0.5f) + 0.5f;
    const float gap = 3.5f * uiScale;
    const float len = 8.5f * uiScale;
    const ImU32 shadowCol = IM_COL32(0, 0, 0, 145);
    const ImU32 retCol = IM_COL32(255, 255, 255, 190);
    const float shadowOff = 1.0f * uiScale;
    auto drawTick = [&](ImVec2 a, ImVec2 b) {
        drawList->AddLine(ImVec2(a.x + shadowOff, a.y + shadowOff),
                          ImVec2(b.x + shadowOff, b.y + shadowOff), shadowCol, 1.4f * uiScale);
        drawList->AddLine(a, b, retCol, 1.2f * uiScale);
    };
    drawTick(ImVec2(cx - len, cy), ImVec2(cx - gap, cy));
    drawTick(ImVec2(cx + gap, cy), ImVec2(cx + len, cy));
    drawTick(ImVec2(cx, cy - len), ImVec2(cx, cy - gap));
    drawTick(ImVec2(cx, cy + gap), ImVec2(cx, cy + len));
    drawList->AddCircleFilled(ImVec2(cx, cy), 1.3f * uiScale, retCol, 8);

    // Bottom-center floating keybind + speed HUD pill
    char hintBuf[160]{};
    if (canvasW >= 540.0f * uiScale) {
        std::snprintf(hintBuf, sizeof(hintBuf),
                      "FLY MODE  |  WASD Walk  |  E/Space Up  |  Q/C Down  |  Shift Sprint  |  "
                      "%.1f m/s (Scroll)  |  Esc Exit",
                      flySpeed);
    } else {
        std::snprintf(hintBuf, sizeof(hintBuf), "FLY  |  WASD  |  E/Q  |  %.1f m/s  |  Esc Exit",
                      flySpeed);
    }
    const ImVec2 txtSz = ImGui::CalcTextSize(hintBuf);
    const float padX = std::round(11.0f * uiScale);
    const float padY = std::round(4.0f * uiScale);
    const float pillW = txtSz.x + padX * 2.0f;
    const float pillH = txtSz.y + padY * 2.0f;
    const float bottomMargin = std::round(10.0f * uiScale);
    const float px = std::floor(imageMin.x + (canvasW - pillW) * 0.5f);
    const float py = std::floor(imageMin.y + canvasH - pillH - bottomMargin);
    const ImVec2 pMin(px, py);
    const ImVec2 pMax(px + pillW, py + pillH);
    const float rounding = 5.0f * uiScale;
    drawList->AddRectFilled(pMin, pMax, IM_COL32(12, 18, 28, 205), rounding);
    drawList->AddRect(pMin, pMax, IM_COL32(72, 156, 252, 195), rounding, 0, 1.2f * uiScale);
    drawList->AddText(ImVec2(px + padX, py + padY), IM_COL32(226, 238, 255, 245), hintBuf);
}

void drawRenderCameraFramingGuides(ImDrawList* drawList, ImVec2 imageMin, float canvasW,
                                   float canvasH, const RenderCameraFrameRect& frame,
                                   const scene::RenderSettings& settings, bool previewActive,
                                   const ViewportPreviewStatus& previewStatus) {
    const float uiScale = currentUiScale();
    const ImVec2 imageMax(imageMin.x + canvasW, imageMin.y + canvasH);

    // Subtle letterbox/pillarbox dimming outside the WYSIWYG render frame.
    const ImU32 maskCol = IM_COL32(0, 0, 0, 96);
    if (frame.padX > 1.0f) {
        drawList->AddRectFilled(imageMin, ImVec2(frame.min.x, imageMax.y), maskCol);
        drawList->AddRectFilled(ImVec2(frame.max.x, imageMin.y), imageMax, maskCol);
    }
    if (frame.padY > 1.0f) {
        drawList->AddRectFilled(imageMin, ImVec2(imageMax.x, frame.min.y), maskCol);
        drawList->AddRectFilled(ImVec2(frame.min.x, frame.max.y), imageMax, maskCol);
    }

    ImU32 borderCol = IM_COL32(250, 204, 72, 185);
    if (previewActive) {
        if (previewStatus.isPaused) {
            borderCol = IM_COL32(246, 186, 60, 225);
        } else if (previewStatus.hasError) {
            borderCol = IM_COL32(236, 82, 82, 225);
        } else {
            borderCol = IM_COL32(46, 224, 128, 225);
        }
    }
    drawList->AddRect(frame.min, frame.max, borderCol, 0.0f, 0, 1.5f * uiScale);

    if (previewActive && !previewStatus.isPaused && !previewStatus.hasError &&
        previewStatus.isRendering && !previewStatus.isDraft && previewStatus.progress > 0.0f &&
        previewStatus.progress < 0.999f) {
        const float barW = std::clamp(previewStatus.progress, 0.0f, 1.0f) * frame.width;
        drawList->AddRectFilled(ImVec2(frame.min.x, frame.min.y),
                                ImVec2(frame.min.x + barW, frame.min.y + 2.5f * uiScale),
                                IM_COL32(46, 232, 134, 240));
    }

    if (previewActive) {
        // Top-right live ray-trace telemetry pill
        char liveBuf[96]{};
        ImU32 pillBgCol = IM_COL32(10, 24, 17, 195);
        ImU32 pillBorderCol = IM_COL32(46, 224, 128, 165);
        ImU32 dotCol = IM_COL32(46, 236, 136, 250);
        ImU32 textCol = IM_COL32(215, 252, 230, 245);

        if (previewStatus.isPaused) {
            std::snprintf(liveBuf, sizeof(liveBuf), "PAUSED  %s",
                          previewStatus.engineShortName.c_str());
            pillBgCol = IM_COL32(30, 24, 10, 200);
            pillBorderCol = IM_COL32(246, 186, 60, 185);
            dotCol = IM_COL32(250, 196, 72, 250);
            textCol = IM_COL32(255, 238, 196, 245);
        } else if (previewStatus.hasError) {
            std::snprintf(liveBuf, sizeof(liveBuf), "ERROR  %s",
                          previewStatus.engineShortName.c_str());
            pillBgCol = IM_COL32(32, 12, 14, 205);
            pillBorderCol = IM_COL32(236, 82, 82, 185);
            dotCol = IM_COL32(246, 92, 92, 250);
            textCol = IM_COL32(255, 214, 214, 245);
        } else if (previewStatus.isRendering && !previewStatus.isDraft) {
            const int pct =
                std::clamp(static_cast<int>(std::lround(previewStatus.progress * 100.0f)), 0, 100);
            std::snprintf(liveBuf, sizeof(liveBuf), "LIVE  %s  %d%%",
                          previewStatus.engineShortName.c_str(), pct);
        } else if (previewStatus.lastRenderMs > 0.0) {
            std::snprintf(liveBuf, sizeof(liveBuf), "LIVE  %s  %.1f ms",
                          previewStatus.engineShortName.c_str(), previewStatus.lastRenderMs);
        } else {
            std::snprintf(liveBuf, sizeof(liveBuf), "LIVE  %s",
                          previewStatus.engineShortName.c_str());
        }
        const ImVec2 liveSz = ImGui::CalcTextSize(liveBuf);
        const float dotR = 3.0f * uiScale;
        const float padLeft = std::round(8.0f * uiScale);
        const float dotGap = std::round(6.0f * uiScale);
        const float padRight = std::round(7.0f * uiScale);
        const float padY = std::round(2.0f * uiScale);
        const float marginX = std::round(5.0f * uiScale);
        const float marginY = std::round(4.0f * uiScale);
        const float pillW = padLeft + dotR * 2.0f + dotGap + liveSz.x + padRight;
        const float pillH = liveSz.y + padY * 2.0f;
        const ImVec2 lpMax(frame.max.x - marginX, frame.min.y + marginY + pillH);
        const ImVec2 lpMin(lpMax.x - pillW, frame.min.y + marginY);
        const float rounding = 3.0f * uiScale;
        if (lpMin.x > frame.min.x + marginX) {
            drawList->AddRectFilled(lpMin, lpMax, pillBgCol, rounding);
            drawList->AddRect(lpMin, lpMax, pillBorderCol, rounding, 0, 1.0f * uiScale);
            drawList->AddCircleFilled(ImVec2(lpMin.x + padLeft + dotR, (lpMin.y + lpMax.y) * 0.5f),
                                      dotR, dotCol, 12);
            drawList->AddText(ImVec2(lpMin.x + padLeft + dotR * 2.0f + dotGap, lpMin.y + padY),
                              textCol, liveBuf);
        }
    } else {
        char resLabel[48]{};
        std::snprintf(resLabel, sizeof(resLabel), "%ux%u", settings.width, settings.height);
        drawList->AddText(ImVec2(frame.min.x + std::round(6.0f * uiScale),
                                 frame.min.y + std::round(4.0f * uiScale)),
                          IM_COL32(250, 214, 102, 220), resLabel);
    }
}

} // namespace

QuadViewport::QuadViewport() {
    m_previewEngines = render::availableRenderEngines();
    // Prefer hardware-accelerated Path Tracer GPU on macOS for photorealistic live PBR preview,
    // falling back to Whitted GPU or the first compiled CPU engine on other platforms.
    auto hasEngine = [&](std::string_view id) {
        return std::any_of(m_previewEngines.begin(), m_previewEngines.end(),
                           [&](const auto& info) { return info.id == id; });
    };
    if (hasEngine("pathtracer_metal_gpu")) {
        m_previewSettings.engineId = "pathtracer_metal_gpu";
    } else if (hasEngine("whitted_metal_gpu")) {
        m_previewSettings.engineId = "whitted_metal_gpu";
    } else if (!m_previewEngines.empty()) {
        m_previewSettings.engineId = m_previewEngines.front().id;
    }
    resetCameras();
}

QuadViewport::~QuadViewport() {
    shutdown();
}

void QuadViewport::shutdown() {
    m_viewportPreview.shutdown();
    m_previewStatus = {};
}

void QuadViewport::stopAllPreviews() noexcept {
    for (auto& pane : m_panes) {
        pane.showRenderPreview = false;
    }
    m_viewportPreview.deactivate();
    m_previewStatus = {};
}

void QuadViewport::invalidatePreview() noexcept {
    m_viewportPreview.invalidateTexture();
    m_previewStatus = {};
}

void QuadViewport::pausePreviewForFinalRender() {
    m_viewportPreview.cancelAndWait();
    m_previewStatus.isRendering = false;
    m_previewStatus.isPaused = true;
    m_previewStatus.isUpToDate = false;
}

void QuadViewport::enterRenderStudio() noexcept {
    if (m_renderStudioActive) {
        if (m_studioSlot >= 4) {
            m_studioSlot = 3;
        }
        auto& studioPane = m_panes[m_studioSlot];
        if (!studioPane.lockToRenderCamera ||
            studioPane.viewMode != ViewportViewMode::RenderCamera) {
            applyViewMode(studioPane, ViewportViewMode::RenderCamera, false);
        }
        studioPane.showRenderPreview = true;
        m_maximizedSlot = m_studioSlot;
        m_activeSlot = m_studioSlot;
        return;
    }

    m_savedEditActiveSlot = m_activeSlot;
    m_savedEditMaximizedSlot = m_maximizedSlot;

    uint32_t chosenSlot = 3;
    if (m_activeSlot < 4 && m_panes[m_activeSlot].lockToRenderCamera) {
        chosenSlot = m_activeSlot;
    } else {
        for (uint32_t i = 0; i < 4; ++i) {
            if (m_panes[i].lockToRenderCamera) {
                chosenSlot = i;
                break;
            }
        }
    }
    m_studioSlot = chosenSlot;

    auto& studioPane = m_panes[m_studioSlot];
    m_savedStudioPaneMode = studioPane.viewMode;
    m_savedStudioPanePreview = studioPane.showRenderPreview;

    if (!studioPane.lockToRenderCamera || studioPane.viewMode != ViewportViewMode::RenderCamera) {
        applyViewMode(studioPane, ViewportViewMode::RenderCamera, false);
    }
    studioPane.showRenderPreview = true;
    m_maximizedSlot = m_studioSlot;
    m_activeSlot = m_studioSlot;
    m_renderStudioActive = true;
}

void QuadViewport::exitRenderStudio() noexcept {
    if (!m_renderStudioActive) {
        return;
    }
    if (m_studioSlot < 4) {
        auto& studioPane = m_panes[m_studioSlot];
        if (studioPane.viewMode != m_savedStudioPaneMode) {
            applyViewMode(studioPane, m_savedStudioPaneMode, false);
        }
        studioPane.showRenderPreview = studioPane.lockToRenderCamera && m_savedStudioPanePreview;
    }
    m_activeSlot = (m_savedEditActiveSlot < 4) ? m_savedEditActiveSlot : 3;
    m_maximizedSlot = m_savedEditMaximizedSlot;
    m_renderStudioActive = false;
    if (!hasAnyActivePreviewPane()) {
        m_viewportPreview.deactivate();
        m_previewStatus = {};
    }
}

bool QuadViewport::hasAnyActivePreviewPane() const noexcept {
    if (m_maximizedSlot.has_value() && *m_maximizedSlot < 4) {
        const auto& pane = m_panes[*m_maximizedSlot];
        return pane.lockToRenderCamera && pane.showRenderPreview;
    }
    for (const auto& pane : m_panes) {
        if (pane.lockToRenderCamera && pane.showRenderPreview) {
            return true;
        }
    }
    return false;
}

bool QuadViewport::isPreviewInteracting() const noexcept {
    if (m_flySlot.has_value()) {
        return m_flyMovedThisFrame;
    }
    const bool wheelActive = m_wheelUndoSnapshot.has_value() ||
                             (m_lastWheelZoomTime != std::chrono::steady_clock::time_point{} &&
                              std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - m_lastWheelZoomTime)
                                      .count() < kWheelZoomCoalesceMs);
    return m_gizmo.isActive() || m_renderCamDragging || m_pinchActive || wheelActive ||
           ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
           ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
           ImGui::IsMouseDown(ImGuiMouseButton_Middle);
}

void QuadViewport::flushWheelUndoIfSettled(const scene::Scene& scene, scene::UndoStack& undoStack,
                                           bool forceCommit) {
    if (!m_wheelUndoSnapshot.has_value()) {
        return;
    }
    if (!forceCommit) {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastWheelZoomTime)
                .count();
        if (elapsedMs < kWheelZoomCoalesceMs) {
            return;
        }
    }
    if (*m_wheelUndoSnapshot != scene) {
        undoStack.pushUndoState(std::move(*m_wheelUndoSnapshot), "Zoom Render Camera");
    }
    m_wheelUndoSnapshot.reset();
}

void QuadViewport::applyViewMode(ViewportPaneState& pane, ViewportViewMode mode,
                                 bool resetTarget) const {
    const glm::vec3 savedTarget = pane.camera.target;
    const float savedOrthoHalfH =
        std::clamp(pane.camera.orthoHalfHeight, kOrthoMinHalfHeight, kOrthoMaxHalfHeight);

    pane.viewMode = mode;
    pane.lockToRenderCamera = (mode == ViewportViewMode::RenderCamera);
    if (!pane.lockToRenderCamera) {
        pane.showRenderPreview = false;
    }

    if (mode == ViewportViewMode::Perspective || mode == ViewportViewMode::RenderCamera) {
        pane.isOrtho = false;
        pane.gridPlane = gfx::GridPlane::XZ;
        pane.camera = scene::Camera{};
        pane.camera.projection = scene::ProjectionType::Perspective;
        pane.camera.fovYDeg = 45.0f;
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        if (resetTarget) {
            pane.orbitYawDeg = 35.0f;
            pane.orbitPitchDeg = 25.0f;
            pane.orbitDistance = 9.5f;
            pane.camera.target = glm::vec3{0.0f, 0.6f, 0.0f};
        } else {
            pane.camera.target = savedTarget;
        }
        syncPerspectiveOrbitCamera(pane);
        return;
    }

    // Canonical orthographic directions (preserve focus target & zoom when switching via dropdown).
    pane.isOrtho = true;
    pane.camera = scene::Camera{};
    pane.camera.projection = scene::ProjectionType::Orthographic;
    pane.camera.target = resetTarget ? glm::vec3{0.0f} : savedTarget;
    pane.camera.orthoHalfHeight = resetTarget ? 6.0f : savedOrthoHalfH;

    constexpr float kOrthoOffset = 50.0f;
    switch (mode) {
    case ViewportViewMode::Top:
        pane.gridPlane = gfx::GridPlane::XZ;
        pane.camera.position = pane.camera.target + glm::vec3{0.0f, kOrthoOffset, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 0.0f, -1.0f};
        break;
    case ViewportViewMode::Bottom:
        pane.gridPlane = gfx::GridPlane::XZ;
        pane.camera.position = pane.camera.target + glm::vec3{0.0f, -kOrthoOffset, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 0.0f, 1.0f};
        break;
    case ViewportViewMode::Front:
        pane.gridPlane = gfx::GridPlane::XY;
        pane.camera.position = pane.camera.target + glm::vec3{0.0f, 0.0f, kOrthoOffset};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        break;
    case ViewportViewMode::Back:
        pane.gridPlane = gfx::GridPlane::XY;
        pane.camera.position = pane.camera.target + glm::vec3{0.0f, 0.0f, -kOrthoOffset};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        break;
    case ViewportViewMode::Right:
        pane.gridPlane = gfx::GridPlane::YZ;
        pane.camera.position = pane.camera.target + glm::vec3{kOrthoOffset, 0.0f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        break;
    case ViewportViewMode::Left:
        pane.gridPlane = gfx::GridPlane::YZ;
        pane.camera.position = pane.camera.target + glm::vec3{-kOrthoOffset, 0.0f, 0.0f};
        pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};
        break;
    case ViewportViewMode::Perspective:
    case ViewportViewMode::RenderCamera:
        break;
    }
}

void QuadViewport::resetCameras() {
    constexpr std::array<ViewportViewMode, 4> kDefaultModes = {
        ViewportViewMode::Top,
        ViewportViewMode::Front,
        ViewportViewMode::Right,
        ViewportViewMode::Perspective,
    };
    const bool wasStudioPreview =
        m_renderStudioActive && m_studioSlot < 4 && m_panes[m_studioSlot].showRenderPreview;
    for (uint32_t i = 0; i < 4; ++i) {
        auto& pane = m_panes[i];
        pane.shadingMode = gfx::ShadingMode::Shaded;
        pane.showGrid = true;
        applyViewMode(pane, kDefaultModes[i], true);
    }
    if (m_renderStudioActive && m_studioSlot < 4) {
        m_savedStudioPaneMode = kDefaultModes[m_studioSlot];
        m_savedStudioPanePreview = false;
        applyViewMode(m_panes[m_studioSlot], ViewportViewMode::RenderCamera, false);
        m_panes[m_studioSlot].showRenderPreview = wasStudioPreview;
        m_maximizedSlot = m_studioSlot;
        m_activeSlot = m_studioSlot;
    }
}

bool QuadViewport::frameSelection(scene::Scene& scene, const scene::Selection& selection,
                                  bool allPanes, scene::UndoStack* undoStack) {
    glm::vec3 focus{0.0f, 0.5f, 0.0f};
    float radius = 3.2f;
    bool hasExplicitFocus = false;

    if (selection.kind == scene::SelectionKind::Object) {
        core::Aabb combinedBounds{};
        glm::vec3 sumPos{0.0f};
        size_t foundCount = 0;
        for (const core::ObjectId oid : selection.selectedObjectIds()) {
            if (const auto* obj = scene.findObject(oid)) {
                combinedBounds.expand(scene::computeObjectWorldBounds(scene, *obj));
                sumPos += obj->transform.position;
                ++foundCount;
            }
        }
        if (combinedBounds.valid()) {
            focus = combinedBounds.center();
            radius = std::max(0.08f, glm::length(combinedBounds.extents()) * 0.65f);
            hasExplicitFocus = true;
        } else if (foundCount > 0u) {
            focus = sumPos / static_cast<float>(foundCount);
            radius = 1.5f;
            hasExplicitFocus = true;
        }
    } else if (selection.kind == scene::SelectionKind::Light) {
        if (const auto* light = scene.findLight(core::LightId{selection.id})) {
            focus = light->transform.position;
            radius = 1.5f;
            hasExplicitFocus = true;
        }
    } else if (selection.kind == scene::SelectionKind::RenderCamera) {
        focus = scene.renderCamera().position;
        radius = 2.0f;
        hasExplicitFocus = true;
    }

    if (!hasExplicitFocus) {
        core::Aabb sceneBounds{};
        for (const auto& obj : scene.objects()) {
            if (obj.visible) {
                sceneBounds.expand(scene::computeObjectWorldBounds(scene, obj));
            }
        }
        if (sceneBounds.valid()) {
            focus = sceneBounds.center();
            radius = std::max(0.08f, glm::length(sceneBounds.extents()) * 0.65f);
        }
    }

    bool framedRenderCamOnce = false;
    std::optional<scene::Scene> renderCamBefore;

    auto framePane = [&](uint32_t slot) {
        auto& pane = m_panes[slot];
        const float paneAspect = (std::isfinite(m_paneAspects[slot]) && m_paneAspects[slot] > 0.05f)
                                     ? m_paneAspects[slot]
                                     : 1.0f;

        if (pane.lockToRenderCamera) {
            if (undoStack == nullptr || selection.kind == scene::SelectionKind::RenderCamera ||
                framedRenderCamOnce) {
                return;
            }
            framedRenderCamOnce = true;
            if (!renderCamBefore.has_value()) {
                renderCamBefore = scene;
            }
            scene::Camera& cam = scene.renderCamera();
            const glm::vec3 fwd = cam.forward();
            const float renderAspect = std::max(0.05f, scene.renderSettings().aspectRatio());
            if (cam.projection == scene::ProjectionType::Orthographic) {
                const float origDist = glm::length(cam.target - cam.position);
                const float safeDist =
                    (std::isfinite(origDist) && origDist > 0.05f) ? origDist : 10.0f;
                cam.target = focus;
                cam.position = focus - fwd * safeDist;
                cam.orthoHalfHeight = gfx::computeAspectAwareOrthoHalfHeight(
                    radius, renderAspect, kOrthoMinHalfHeight * 2.0f, kOrthoMaxHalfHeight * 0.5f);
            } else {
                const float dist = gfx::computeAspectAwareFrameDistance(
                    radius, cam.fovYDeg, renderAspect, kOrbitMinDistance * 2.0f,
                    kOrbitMaxDistance * 0.5f);
                cam.target = focus;
                cam.position = focus - fwd * dist;
            }
            return;
        }

        if (pane.isOrtho) {
            const glm::vec3 viewOffset = pane.camera.position - pane.camera.target;
            pane.camera.target = focus;
            pane.camera.position = focus + viewOffset;
            pane.camera.orthoHalfHeight = gfx::computeAspectAwareOrthoHalfHeight(
                radius, paneAspect, kOrthoMinHalfHeight * 2.0f, kOrthoMaxHalfHeight * 0.5f);
        } else {
            pane.camera.target = focus;
            pane.orbitDistance = gfx::computeAspectAwareFrameDistance(
                radius, pane.camera.fovYDeg, paneAspect, kOrbitMinDistance * 2.0f,
                kOrbitMaxDistance * 0.5f);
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

    if (renderCamBefore.has_value() && *renderCamBefore != scene) {
        undoStack->pushUndoState(std::move(*renderCamBefore), "Frame Render Camera");
        return true;
    }
    return false;
}

void QuadViewport::toggleMaximizeActive() noexcept {
    if (m_renderStudioActive) {
        return;
    }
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

bool QuadViewport::cancelActiveDragAndRevert(scene::Scene& scene) {
    return m_gizmo.cancelAndRevert(scene);
}

void QuadViewport::commitActiveInteractions(scene::Scene& scene, scene::UndoStack& undoStack) {
    exitFlyMode(scene, undoStack);
    m_gizmo.commitAndEnd(scene, undoStack);

    m_renderCamDragging = false;
    if (m_renderCamDragSnapshot.has_value()) {
        if (*m_renderCamDragSnapshot != scene) {
            undoStack.pushUndoState(std::move(*m_renderCamDragSnapshot), "Move Render Camera");
        }
        m_renderCamDragSnapshot.reset();
    }

    m_pinchActive = false;
    m_pendingPinchScale = 1.0f;
    if (m_pinchUndoSnapshot.has_value()) {
        if (*m_pinchUndoSnapshot != scene) {
            undoStack.pushUndoState(std::move(*m_pinchUndoSnapshot), "Zoom Render Camera");
        }
        m_pinchUndoSnapshot.reset();
    }

    flushWheelUndoIfSettled(scene, undoStack, true);
    m_lastWheelZoomTime = {};

    m_marqueeArmedSlot.reset();
    m_marqueeStartScreen = glm::vec2{0.0f};
    m_marqueeActive = false;
    m_spacePanSlot.reset();
    m_spacePanStartedThisFrame = false;
    m_navDragSlot.reset();
    m_navDragButton = -1;
    m_navDragStartedThisFrame = false;
}

void QuadViewport::cancelActiveInteractions() noexcept {
    m_gizmo.cancel();
    m_marqueeArmedSlot.reset();
    m_marqueeStartScreen = glm::vec2{0.0f};
    m_marqueeActive = false;
    m_spacePanSlot.reset();
    m_spacePanStartedThisFrame = false;
    m_navDragSlot.reset();
    m_navDragButton = -1;
    m_navDragStartedThisFrame = false;
    m_pinchActive = false;
    m_pendingPinchScale = 1.0f;
    m_pinchUndoSnapshot.reset();
    m_wheelUndoSnapshot.reset();
    m_lastWheelZoomTime = {};
    m_renderCamDragging = false;
    m_renderCamDragSnapshot.reset();
    m_flyTargetWindow = nullptr;
    m_flySlot.reset();
    m_flyPendingDeltaX = 0.0f;
    m_flyPendingDeltaY = 0.0f;
    m_flySkipFirstMotionFrame = false;
    m_flyMovedThisFrame = false;
    m_flyUndoSnapshot.reset();
}

void QuadViewport::enterFlyMode(uint32_t slot, const scene::Scene& scene) {
    if (slot >= 4) {
        return;
    }
    auto& pane = m_panes[slot];
    if (pane.isOrtho || (pane.lockToRenderCamera &&
                         scene.renderCamera().projection == scene::ProjectionType::Orthographic)) {
        return;
    }

    // Clear any in-progress mouse/gizmo drags cleanly before capturing relative mouse.
    m_gizmo.cancel();
    m_marqueeArmedSlot.reset();
    m_marqueeStartScreen = glm::vec2{0.0f};
    m_marqueeActive = false;
    m_spacePanSlot.reset();
    m_spacePanStartedThisFrame = false;
    m_navDragSlot.reset();
    m_navDragButton = -1;
    m_navDragStartedThisFrame = false;

    const scene::Camera& cam = pane.lockToRenderCamera ? scene.renderCamera() : pane.camera;
    glm::vec3 look = cam.target - cam.position;
    float dist = glm::length(look);
    if (!std::isfinite(dist) || dist < 0.05f) {
        look = glm::vec3{0.0f, 0.0f, -1.0f};
        dist = 8.0f;
    }
    const glm::vec3 fwd = look / dist;

    m_activeSlot = slot;
    m_flySlot = slot;
    m_flyTargetWindow = m_viewportWindow;
    m_flyYawRad = std::atan2(fwd.x, fwd.z);
    m_flyPitchRad =
        std::clamp(std::asin(std::clamp(fwd.y, -1.0f, 1.0f)), -kOrbitMaxPitchDeg * core::kDegToRad,
                   kOrbitMaxPitchDeg * core::kDegToRad);
    m_flyFocusDist = std::max(dist, 0.05f);
    m_flyStartUp = cam.orthoUp();
    m_flyPendingDeltaX = 0.0f;
    m_flyPendingDeltaY = 0.0f;
    m_flySkipFirstMotionFrame = true;
    m_flyMovedThisFrame = false;
    if (pane.lockToRenderCamera) {
        m_flyUndoSnapshot = scene;
    } else {
        m_flyUndoSnapshot.reset();
    }
}

void QuadViewport::exitFlyMode(scene::Scene& scene, scene::UndoStack& undoStack) {
    if (!m_flySlot.has_value()) {
        m_flyTargetWindow = nullptr;
        return;
    }
    if (m_flyUndoSnapshot.has_value()) {
        if (*m_flyUndoSnapshot != scene) {
            undoStack.pushUndoState(std::move(*m_flyUndoSnapshot), "Fly Render Camera");
        }
        m_flyUndoSnapshot.reset();
    }
    m_flySlot.reset();
    m_flyTargetWindow = nullptr;
    m_flyPendingDeltaX = 0.0f;
    m_flyPendingDeltaY = 0.0f;
    m_flySkipFirstMotionFrame = false;
    m_flyMovedThisFrame = false;
}

void QuadViewport::onFlyMouseMotion(float relX, float relY) noexcept {
    if (!m_flySlot.has_value()) {
        return;
    }
    if (!std::isfinite(relX) || !std::isfinite(relY)) {
        return;
    }
    // Discard any warp spike emitted by the OS immediately upon enabling relative mouse mode.
    if (m_flySkipFirstMotionFrame || std::abs(relX) > kFlyMaxRawDeltaPerEvent ||
        std::abs(relY) > kFlyMaxRawDeltaPerEvent) {
        return;
    }
    m_flyPendingDeltaX += relX;
    m_flyPendingDeltaY += relY;
}

void QuadViewport::onFlyScroll(float wheelY) noexcept {
    if (!m_flySlot.has_value() || !std::isfinite(wheelY) || std::abs(wheelY) < 1e-5f) {
        return;
    }
    m_flySpeed = std::clamp(m_flySpeed * std::pow(1.12f, wheelY), kFlyMinSpeed, kFlyMaxSpeed);
}

bool QuadViewport::updateFlyMode(scene::Scene& scene) {
    m_flyMovedThisFrame = false;
    if (!m_flySlot.has_value() || *m_flySlot >= 4) {
        return false;
    }

    const uint32_t slot = *m_flySlot;
    auto& pane = m_panes[slot];
    if (pane.isOrtho ||
        (pane.lockToRenderCamera &&
         scene.renderCamera().projection == scene::ProjectionType::Orthographic) ||
        (m_maximizedSlot.has_value() && *m_maximizedSlot != slot)) {
        return false;
    }

    if (m_flySkipFirstMotionFrame) {
        m_flySkipFirstMotionFrame = false;
        m_flyPendingDeltaX = 0.0f;
        m_flyPendingDeltaY = 0.0f;
    }

    const float dx = m_flyPendingDeltaX;
    const float dy = m_flyPendingDeltaY;
    m_flyPendingDeltaX = 0.0f;
    m_flyPendingDeltaY = 0.0f;

    bool looked = false;
    if (dx != 0.0f || dy != 0.0f) {
        const float sensRad = kFlyLookSensitivityDegPerPt * core::kDegToRad;
        m_flyYawRad -= dx * sensRad;
        const float maxPitchRad = kOrbitMaxPitchDeg * core::kDegToRad;
        m_flyPitchRad = std::clamp(m_flyPitchRad - dy * sensRad, -maxPitchRad, maxPitchRad);
        looked = true;
    }

    // Physical-scancode continuous WASD movement (grounded XZ FPS walk + E/Space up, Q/C down).
    int numKeys = 0;
    const bool* keys = SDL_GetKeyboardState(&numKeys);
    auto keyDown = [&](SDL_Scancode sc) noexcept -> bool {
        return keys != nullptr && static_cast<int>(sc) < numKeys && keys[sc];
    };

    const bool cmdOrCtrl = keyDown(SDL_SCANCODE_LGUI) || keyDown(SDL_SCANCODE_RGUI) ||
                           keyDown(SDL_SCANCODE_LCTRL) || keyDown(SDL_SCANCODE_RCTRL);

    glm::vec3 moveH{0.0f};
    float moveV = 0.0f;
    if (!cmdOrCtrl) {
        const glm::vec3 flatForward{std::sin(m_flyYawRad), 0.0f, std::cos(m_flyYawRad)};
        const glm::vec3 flatRight{-flatForward.z, 0.0f, flatForward.x};

        if (keyDown(SDL_SCANCODE_W) || keyDown(SDL_SCANCODE_UP)) {
            moveH += flatForward;
        }
        if (keyDown(SDL_SCANCODE_S) || keyDown(SDL_SCANCODE_DOWN)) {
            moveH -= flatForward;
        }
        if (keyDown(SDL_SCANCODE_D) || keyDown(SDL_SCANCODE_RIGHT)) {
            moveH += flatRight;
        }
        if (keyDown(SDL_SCANCODE_A) || keyDown(SDL_SCANCODE_LEFT)) {
            moveH -= flatRight;
        }
        const float hLen = glm::length(moveH);
        if (hLen > 1e-4f) {
            moveH /= hLen;
        }

        if (keyDown(SDL_SCANCODE_E) || keyDown(SDL_SCANCODE_SPACE)) {
            moveV += 1.0f;
        }
        if (keyDown(SDL_SCANCODE_Q) || keyDown(SDL_SCANCODE_C)) {
            moveV -= 1.0f;
        }
    }

    const bool moved = (glm::length(moveH) > 1e-4f) || (std::abs(moveV) > 1e-4f);
    if (!looked && !moved) {
        return false;
    }

    m_flyMovedThisFrame = true;

    float speed = m_flySpeed;
    if (keyDown(SDL_SCANCODE_LSHIFT) || keyDown(SDL_SCANCODE_RSHIFT)) {
        speed *= kFlySprintMultiplier;
    } else if (keyDown(SDL_SCANCODE_LALT) || keyDown(SDL_SCANCODE_RALT)) {
        speed *= kFlySlowMultiplier;
    }

    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0f, 0.05f);
    const glm::vec3 deltaPos = (moveH + glm::vec3{0.0f, moveV, 0.0f}) * (speed * dt);

    const float cosPitch = std::cos(m_flyPitchRad);
    const glm::vec3 fwd{
        cosPitch * std::sin(m_flyYawRad),
        std::sin(m_flyPitchRad),
        cosPitch * std::cos(m_flyYawRad),
    };

    if (pane.lockToRenderCamera) {
        scene::Camera& cam = scene.renderCamera();
        cam.position += deltaPos;
        if (looked) {
            cam.target = cam.position + fwd * m_flyFocusDist;
            cam.up = glm::vec3{0.0f, 1.0f, 0.0f};
            m_flyStartUp = cam.orthoUp();
        } else {
            cam.target += deltaPos;
            cam.up = m_flyStartUp;
        }
        return true;
    }

    // Free Perspective pane: keep orbit parameters perfectly in sync for seamless exit.
    pane.camera.position += deltaPos;
    pane.camera.target = pane.camera.position + fwd * m_flyFocusDist;
    pane.camera.up = glm::vec3{0.0f, 1.0f, 0.0f};

    const glm::vec3 offset = pane.camera.position - pane.camera.target;
    pane.orbitDistance = m_flyFocusDist;
    pane.orbitYawDeg = std::atan2(offset.x, offset.z) * core::kRadToDeg;
    pane.orbitPitchDeg =
        std::asin(std::clamp(offset.y / m_flyFocusDist, -1.0f, 1.0f)) * core::kRadToDeg;
    return false;
}

void QuadViewport::onPinchBegin() noexcept {
    m_pinchActive = true;
    m_pendingPinchScale = 1.0f;
}

void QuadViewport::onPinchUpdate(float scale) noexcept {
    if (!m_pinchActive || !std::isfinite(scale) || scale <= 0.0f) {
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
                        scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                        uint64_t& sceneVersion, std::string_view preferredEngineId,
                        bool pausePreview, ViewportRenderStudioBar* studioBar) {
    if (studioBar != nullptr) {
        studioBar->requestRenderFinal = false;
        studioBar->requestViewFinal = false;
        studioBar->engineChanged = false;
    }

    // Single Engine source of truth: keep Live Preview engine synced with Render Settings / Studio.
    const std::string_view incomingEngineId =
        !preferredEngineId.empty() ? preferredEngineId
                                   : ((studioBar != nullptr && !studioBar->selectedEngineId.empty())
                                          ? std::string_view{studioBar->selectedEngineId}
                                          : std::string_view{});
    if (!incomingEngineId.empty() && m_previewSettings.engineId != incomingEngineId) {
        m_previewSettings.engineId = std::string{incomingEngineId};
        const uint32_t engineMaxBounces =
            m_previewSettings.engineId.starts_with("pathtracer_") ? 16u : 12u;
        m_previewSettings.maxBounces =
            std::clamp(m_previewSettings.maxBounces, 1u, engineMaxBounces);
    }

    // Permanently hide the Viewports dock tab bar (with no corner unhide triangle).
    ImGuiWindowClass viewportWindowClass{};
    viewportWindowClass.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoTabBar;
    ImGui::SetNextWindowClass(&viewportWindowClass);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 4.0f));
    constexpr ImGuiWindowFlags windowFlags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    const bool open = ImGui::Begin("Viewports", nullptr, windowFlags);
    ImGui::PopStyleVar();

    if (!open) {
        commitActiveInteractions(scene, undoStack);
        m_viewportPreview.deactivate();
        ImGui::End();
        return false;
    }

    m_viewportWindow = sdlWindowFromImGuiViewport(ImGui::GetWindowViewport());

    bool sceneMutated = false;

    // Auto-exit Fly Mode cleanly if its owner pane became hidden (e.g. another pane maximized) or
    // switched to an orthographic mode (including Orthographic Render Camera).
    if (m_flySlot.has_value()) {
        const uint32_t flySlot = *m_flySlot;
        const bool flyPaneIsOrtho =
            (flySlot < 4) &&
            (m_panes[flySlot].isOrtho ||
             (m_panes[flySlot].lockToRenderCamera &&
              scene.renderCamera().projection == scene::ProjectionType::Orthographic));
        if (flySlot >= 4 || flyPaneIsOrtho ||
            (m_maximizedSlot.has_value() && *m_maximizedSlot != flySlot)) {
            exitFlyMode(scene, undoStack);
        } else if (updateFlyMode(scene)) {
            sceneMutated = true;
            ++sceneVersion;
        }
    }

    // Harvest any preview texture that finished between frames (read-only poll: never launches or
    // cancels with stale dimensions — the single authoritative update() runs once below).
    if (hasAnyActivePreviewPane()) {
        m_previewStatus = m_viewportPreview.pollStatus(backend, pausePreview);
    }

    bool paneMutated = false;
    uint32_t maxPreviewFrameW = 0;
    uint32_t maxPreviewFrameH = 0;
    auto accumulatePreviewDim = [&](uint32_t w, uint32_t h) {
        maxPreviewFrameW = std::max(maxPreviewFrameW, w);
        maxPreviewFrameH = std::max(maxPreviewFrameH, h);
    };

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (avail.x >= 8.0f && avail.y >= 8.0f) {
        if (m_maximizedSlot.has_value() && *m_maximizedSlot < 4) {
            uint32_t pw = 0;
            uint32_t ph = 0;
            paneMutated |= drawSinglePane(*m_maximizedSlot, avail.x, avail.y, scene, selection,
                                          undoStack, backend, pw, ph, studioBar);
            accumulatePreviewDim(pw, ph);
        } else {
            constexpr float kGap = 4.0f;
            const float cellW = std::max(1.0f, (avail.x - kGap) * 0.5f);
            const float cellH = std::max(1.0f, (avail.y - kGap) * 0.5f);

            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(kGap, kGap));
            for (uint32_t slot = 0; slot < 4; ++slot) {
                if (slot == 1 || slot == 3) {
                    ImGui::SameLine(0.0f, kGap);
                }
                uint32_t pw = 0;
                uint32_t ph = 0;
                paneMutated |= drawSinglePane(slot, cellW, cellH, scene, selection, undoStack,
                                              backend, pw, ph, studioBar);
                accumulatePreviewDim(pw, ph);
            }
            ImGui::PopStyleVar();
        }
    }

    // Finalize any gizmo drag if mouse released outside owner pane or selection cleared.
    m_gizmo.finishFrame(scene, undoStack);

    // Clear marquee & space-pan state once left mouse button is released anywhere.
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        m_marqueeArmedSlot.reset();
        m_marqueeActive = false;
        m_spacePanSlot.reset();
    }

    // Clear Right / Middle / Alt+Left navigation drag owner once its button releases.
    if (m_navDragSlot.has_value() &&
        (m_navDragButton < 0 || !ImGui::IsMouseDown(m_navDragButton))) {
        m_navDragSlot.reset();
        m_navDragButton = -1;
    }

    // Finalize coalesced locked Render Camera drag undo once the active drag gesture finishes.
    if (m_renderCamDragging && !m_spacePanSlot.has_value() && !m_navDragSlot.has_value()) {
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

    // Finalize coalesced inertial trackpad / mouse-wheel zoom undo once scrolling settles.
    flushWheelUndoIfSettled(scene, undoStack, false);

    // Clear single-frame click-down delta suppression flags after all panes finish processing.
    m_spacePanStartedThisFrame = false;
    m_navDragStartedThisFrame = false;

    // Consume accumulated per-frame pinch scale cleanly so it never replays on the next frame.
    m_pendingPinchScale = 1.0f;

    if (paneMutated) {
        sceneMutated = true;
        ++sceneVersion;
    }

    const bool hasPreviewNow =
        hasAnyActivePreviewPane() && maxPreviewFrameW > 0 && maxPreviewFrameH > 0;
    if (!hasPreviewNow) {
        m_viewportPreview.deactivate();
        m_previewStatus = {};
    } else {
        // Single authoritative preview state-machine step per frame using the exact current-frame
        // dimensions and detached preview compute budget.
        const std::string_view effectivePreferredEngine =
            (studioBar != nullptr && studioBar->engineChanged &&
             !studioBar->selectedEngineId.empty())
                ? std::string_view{studioBar->selectedEngineId}
                : preferredEngineId;
        m_previewStatus = m_viewportPreview.update(
            scene, sceneVersion, effectivePreferredEngine, m_previewSettings, maxPreviewFrameW,
            maxPreviewFrameH, isPreviewInteracting(), pausePreview, backend);
    }

    ImGui::End();
    return sceneMutated;
}

bool QuadViewport::drawSinglePane(uint32_t slot, float logicalWidth, float logicalHeight,
                                  scene::Scene& scene, scene::Selection& selection,
                                  scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                                  uint32_t& outPreviewFrameW, uint32_t& outPreviewFrameH,
                                  ViewportRenderStudioBar* studioBar) {
    outPreviewFrameW = 0;
    outPreviewFrameH = 0;
    auto& pane = m_panes[slot];
    const bool isActive = (slot == m_activeSlot);
    const bool viewingRenderCam = pane.lockToRenderCamera;
    const float uiScale = currentUiScale();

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

    // Sleek 1-line pane header bar (Unified Render Studio controls when active; standard 2x2
    // Quad Viewport view selector dropdown + vector icons otherwise)
    {
        const bool isRenderStudioPane = studioBar != nullptr && studioBar->active &&
                                        m_renderStudioActive && (slot == m_studioSlot);
        const float btnW = std::round(22.0f * uiScale);
        const float btnGap = std::round(3.0f * uiScale);
        const float groupGap = std::round(6.0f * uiScale);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(std::round(5.0f * uiScale), std::round(1.0f * uiScale)));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(btnGap, std::round(2.0f * uiScale)));

        const int rightButtonCount = isRenderStudioPane ? 2 : 3;
        const float groupW = static_cast<float>(rightButtonCount) * btnW +
                             static_cast<float>(rightButtonCount - 1) * btnGap;
        const float rightX = ImGui::GetWindowContentRegionMax().x - groupW;
        const float winPosX = ImGui::GetWindowPos().x;
        const bool supportsFlyMode =
            !pane.isOrtho && !(pane.lockToRenderCamera && scene.renderCamera().projection ==
                                                              scene::ProjectionType::Orthographic);
        float leftEndX = 0.0f;

        if (isRenderStudioPane) {
            const float headerAvailW = rightX - ImGui::GetCursorPosX() - groupGap;
            const bool compactSecondary = headerAvailW < 460.0f * uiScale;

            // Consistent 2-state [ Live | Final ] switcher matching the embedded Final viewer
            bool clickFinal = false;
            drawStudioLiveFinalSwitcher(studioBar->hasFinalRender, studioBar->isFinalRendering,
                                        clickFinal);
            if (clickFinal) {
                studioBar->requestViewFinal = true;
                m_activeSlot = slot;
            }

            // Subtle Live Preview toggle + IPR quality gear
            ImGui::SameLine(0.0f, groupGap);
            if (drawRenderPreviewToggleButton(pane.showRenderPreview, m_previewStatus.isRendering,
                                              compactSecondary, /*subtleStudioStyle=*/true)) {
                pane.showRenderPreview = !pane.showRenderPreview;
                m_activeSlot = slot;
            }
            ImGui::SameLine(0.0f, btnGap);
            const bool settingsPopupOpen = ImGui::IsPopupOpen("##PanePreviewSettingsPopup");
            if (drawPreviewSettingsGearButton(settingsPopupOpen, pane.showRenderPreview)) {
                m_activeSlot = slot;
                ImGui::OpenPopup("##PanePreviewSettingsPopup");
            }
            drawPreviewSettingsPopover(m_previewSettings, m_previewEngines, studioBar);

            // First-person Fly Mode button (when Render Camera is Perspective)
            if (supportsFlyMode) {
                ImGui::SameLine(0.0f, std::round(5.0f * uiScale));
                const bool isFlyPane = m_flySlot.has_value() && (*m_flySlot == slot);
                if (drawFlyModeToggleButton(isFlyPane, compactSecondary)) {
                    if (isFlyPane) {
                        exitFlyMode(scene, undoStack);
                    } else {
                        flushWheelUndoIfSettled(scene, undoStack, true);
                        enterFlyMode(slot, scene);
                    }
                }
            }

            // Single primary emerald-green Render action button (Engine lives once in Render
            // Settings)
            ImGui::SameLine(0.0f, groupGap);
            ImGui::BeginDisabled(m_previewEngines.empty());
            if (drawPrimaryStudioRenderButton()) {
                studioBar->requestRenderFinal = true;
                m_activeSlot = slot;
            }
            leftEndX = ImGui::GetItemRectMax().x - winPosX;
            ImGui::EndDisabled();
        } else {
            // Compact view-mode selector dropdown (Perspective, Render Camera,
            // Top/Bottom/Front/Back/Right/Left)
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.14f, 0.16f, 0.19f, 0.70f));
            ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.20f, 0.23f, 0.28f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.16f, 0.19f, 0.70f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.23f, 0.28f, 1.0f));
            if (viewingRenderCam) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.98f, 0.80f, 0.32f, 1.0f));
            }
            const bool viewComboOpen = ImGui::BeginCombo(
                "##PaneViewMode", viewModeLabel(pane.viewMode), ImGuiComboFlags_WidthFitPreview);
            if (viewingRenderCam) {
                ImGui::PopStyleColor();
            }
            ImGui::PopStyleColor(4);
            leftEndX = ImGui::GetItemRectMax().x - winPosX;

            if (viewComboOpen) {
                constexpr std::array<ViewportViewMode, 2> kCameraModes = {
                    ViewportViewMode::Perspective,
                    ViewportViewMode::RenderCamera,
                };
                constexpr std::array<ViewportViewMode, 6> kOrthoModes = {
                    ViewportViewMode::Top,  ViewportViewMode::Bottom, ViewportViewMode::Front,
                    ViewportViewMode::Back, ViewportViewMode::Right,  ViewportViewMode::Left,
                };
                auto drawModeOption = [&](ViewportViewMode m) {
                    const bool selected = (pane.viewMode == m);
                    if (ImGui::Selectable(viewModeLabel(m), selected)) {
                        m_activeSlot = slot;
                        if (pane.viewMode != m) {
                            applyViewMode(pane, m, false);
                        }
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                };
                for (const auto m : kCameraModes) {
                    drawModeOption(m);
                }
                ImGui::Separator();
                for (const auto m : kOrthoModes) {
                    drawModeOption(m);
                }
                ImGui::EndCombo();
            }

            if (pane.lockToRenderCamera) {
                ImGui::SameLine(0.0f, groupGap);
                const float availForButtons = rightX - ImGui::GetCursorPosX() - groupGap;
                const bool compactPreview = (availForButtons < 252.0f * uiScale);
                if (drawRenderPreviewToggleButton(pane.showRenderPreview,
                                                  m_previewStatus.isRendering, compactPreview)) {
                    pane.showRenderPreview = !pane.showRenderPreview;
                    m_activeSlot = slot;
                }
                ImGui::SameLine(0.0f, btnGap);
                const bool settingsPopupOpen = ImGui::IsPopupOpen("##PanePreviewSettingsPopup");
                if (drawPreviewSettingsGearButton(settingsPopupOpen, pane.showRenderPreview)) {
                    m_activeSlot = slot;
                    ImGui::OpenPopup("##PanePreviewSettingsPopup");
                }
                leftEndX = ImGui::GetItemRectMax().x - winPosX;
                drawPreviewSettingsPopover(m_previewSettings, m_previewEngines, studioBar);
            }

            if (supportsFlyMode) {
                ImGui::SameLine(0.0f, std::round(5.0f * uiScale));
                const bool isFlyPane = m_flySlot.has_value() && (*m_flySlot == slot);
                const float availForFly = rightX - ImGui::GetCursorPosX() - groupGap;
                const bool compactFly = (availForFly < 96.0f * uiScale);
                if (drawFlyModeToggleButton(isFlyPane, compactFly)) {
                    if (isFlyPane) {
                        exitFlyMode(scene, undoStack);
                    } else {
                        flushWheelUndoIfSettled(scene, undoStack, true);
                        enterFlyMode(slot, scene);
                    }
                }
                leftEndX = ImGui::GetItemRectMax().x - winPosX;
            }
        }

        if (rightX > leftEndX + groupGap) {
            ImGui::SameLine(rightX);
        } else {
            ImGui::SameLine(0.0f, groupGap);
        }

        const PaneIcon shadeIcon =
            (pane.shadingMode == gfx::ShadingMode::Shaded)
                ? PaneIcon::Shaded
                : (pane.shadingMode == gfx::ShadingMode::Wireframe ? PaneIcon::Wireframe
                                                                   : PaneIcon::ShadedWireframe);
        char shadeTip[64]{};
        std::snprintf(shadeTip, sizeof(shadeTip), "Shading: %s (click to cycle)",
                      shadingModeLabel(pane.shadingMode));
        if (drawPaneIconButton("##PaneShade", shadeIcon, false, shadeTip)) {
            pane.shadingMode = nextShadingMode(pane.shadingMode);
            m_activeSlot = slot;
        }

        ImGui::SameLine();
        if (drawPaneIconButton("##PaneGrid", PaneIcon::Grid, pane.showGrid,
                               pane.showGrid ? "Hide Grid" : "Show Grid")) {
            pane.showGrid = !pane.showGrid;
            m_activeSlot = slot;
        }

        if (!isRenderStudioPane) {
            ImGui::SameLine();
            const bool isPaneMax = m_maximizedSlot.has_value() && *m_maximizedSlot == slot;
            if (drawPaneIconButton("##PaneMax", isPaneMax ? PaneIcon::Quad : PaneIcon::Maximize,
                                   isPaneMax,
                                   isPaneMax ? "Return to Quad View" : "Maximize Viewport")) {
                m_activeSlot = slot;
                if (isPaneMax) {
                    m_maximizedSlot.reset();
                } else {
                    m_maximizedSlot = slot;
                }
            }
        }

        ImGui::PopStyleVar(2);
    }

    const bool isRenderCam = pane.lockToRenderCamera;
    const ImVec2 canvasAvail = ImGui::GetContentRegionAvail();
    const float canvasW = std::max(1.0f, canvasAvail.x);
    const float canvasH = std::max(1.0f, canvasAvail.y);
    const float aspect = canvasW / canvasH;
    m_paneAspects[slot] = aspect;

    // Scale logical ImGui points to physical HiDPI / Retina pixels for crisp offscreen rendering
    // using the host window's actual monitor pixel density (handles multi-monitor undocked panels).
    const ImGuiIO& io = ImGui::GetIO();
    float fbScaleX = io.DisplayFramebufferScale.x > 0.0f ? io.DisplayFramebufferScale.x : 1.0f;
    float fbScaleY = io.DisplayFramebufferScale.y > 0.0f ? io.DisplayFramebufferScale.y : 1.0f;
    if (m_viewportWindow != nullptr) {
        const float pixelDensity = SDL_GetWindowPixelDensity(m_viewportWindow);
        if (std::isfinite(pixelDensity) && pixelDensity > 0.0f) {
            fbScaleX = pixelDensity;
            fbScaleY = pixelDensity;
        }
    }
    const uint32_t pixelW = std::max(1u, static_cast<uint32_t>(std::lround(canvasW * fbScaleX)));
    const uint32_t pixelH = std::max(1u, static_cast<uint32_t>(std::lround(canvasH * fbScaleY)));

    const ImVec2 imageMin = ImGui::GetCursorScreenPos();
    const RenderCameraFrameRect renderFrame =
        computeRenderCameraFrameRect(imageMin, canvasW, canvasH, aspect, scene.renderSettings());
    const scene::Camera adjustedRenderCam = makeAspectMatchedRenderCamera(
        scene.renderCamera(), aspect, scene.renderSettings().aspectRatio());
    const scene::Camera& activeCam = isRenderCam ? adjustedRenderCam : pane.camera;

    if (isRenderCam && pane.showRenderPreview) {
        outPreviewFrameW =
            std::max(1u, static_cast<uint32_t>(std::lround(renderFrame.width * fbScaleX)));
        outPreviewFrameH =
            std::max(1u, static_cast<uint32_t>(std::lround(renderFrame.height * fbScaleY)));
    }

    gfx::ViewportRenderRequest req{};
    req.viewportSlot = slot;
    req.pixelWidth = pixelW;
    req.pixelHeight = pixelH;
    req.camera = activeCam;
    req.shadingMode = pane.shadingMode;
    req.showGrid = pane.showGrid;
    req.gridPlane = pane.gridPlane;
    req.showRenderCameraFrustum = !isRenderCam;
    req.showLightGizmos = true;
    req.renderCameraAspect = scene.renderSettings().aspectRatio();
    req.selection = selection;
    req.clearColor =
        isRenderCam ? scene.renderSettings().backgroundColor : glm::vec3{0.13f, 0.14f, 0.16f};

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

    if (isRenderCam) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        if (pane.showRenderPreview && m_previewStatus.hasTexture &&
            m_previewStatus.texture.valid()) {
            drawList->AddImage(
                m_previewStatus.texture.textureId, renderFrame.min, renderFrame.max,
                ImVec2(m_previewStatus.texture.uv0.x, m_previewStatus.texture.uv0.y),
                ImVec2(m_previewStatus.texture.uv1.x, m_previewStatus.texture.uv1.y));
        }
        drawRenderCameraFramingGuides(drawList, imageMin, canvasW, canvasH, renderFrame,
                                      scene.renderSettings(), pane.showRenderPreview,
                                      m_previewStatus);
    }

    const bool isFlyPane = m_flySlot.has_value() && (*m_flySlot == slot);
    if (isFlyPane) {
        drawFlyModeOverlayHud(ImGui::GetWindowDrawList(), imageMin, canvasW, canvasH, m_flySpeed);
    }

    // Subtle bottom-left selected-entity HUD tag on the active viewport (hidden during Fly Mode
    // so the viewport stays clean like a game view).
    if (isActive && !selection.isEmpty() && !isFlyPane) {
        std::string selName;
        if (selection.kind == scene::SelectionKind::Object) {
            if (selection.isMultiObject()) {
                selName = std::to_string(selection.selectedObjectCount()) + " Objects Selected";
            } else if (const auto* obj = scene.findObject(core::ObjectId{selection.id})) {
                selName = obj->name;
            }
        } else if (selection.kind == scene::SelectionKind::Light) {
            if (const auto* light = scene.findLight(core::LightId{selection.id})) {
                selName = light->name;
            }
        } else if (selection.kind == scene::SelectionKind::RenderCamera) {
            selName = scene.renderCameraName().empty() ? "Render Camera" : scene.renderCameraName();
        }
        if (!selName.empty()) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImVec2 txtSz = ImGui::CalcTextSize(selName.c_str());
            const float padX = std::round(8.0f * uiScale);
            const float padY = std::round(3.0f * uiScale);
            const float dotR = 3.5f * uiScale;
            const float dotGap = std::round(6.0f * uiScale);
            const float margin = std::round(8.0f * uiScale);
            const float rounding = 4.0f * uiScale;
            const float pillW = padX * 2.0f + dotR * 2.0f + dotGap + txtSz.x;
            const float pillH = txtSz.y + padY * 2.0f;
            const ImVec2 pillMin(imageMin.x + margin, imageMin.y + canvasH - pillH - margin);
            const ImVec2 pillMax(pillMin.x + pillW, pillMin.y + pillH);
            dl->AddRectFilled(pillMin, pillMax, IM_COL32(16, 18, 22, 185), rounding);
            dl->AddRect(pillMin, pillMax, IM_COL32(26, 220, 118, 120), rounding, 0, 1.0f * uiScale);
            dl->AddCircleFilled(ImVec2(pillMin.x + padX + dotR, pillMin.y + pillH * 0.5f), dotR,
                                IM_COL32(26, 220, 118, 240), 12);
            dl->AddText(ImVec2(pillMin.x + padX + dotR * 2.0f + dotGap, pillMin.y + padY),
                        IM_COL32(232, 236, 242, 240), selName.c_str());
        }
    }

    bool sceneMutated = false;

    // While Fly Mode owns the window's relative mouse capture, hide the TransformGizmo on the
    // flying pane and skip normal mouse orbit/pan/picking across all panes.
    if (m_flySlot.has_value()) {
        ImGui::EndChild();
        return false;
    }

    const bool gizmoActiveBefore = m_gizmo.isActive();
    const bool marqueeOwnsOtherPane =
        m_marqueeArmedSlot.has_value() && (*m_marqueeArmedSlot != slot);
    const bool spacePanOwnsOtherPane = m_spacePanSlot.has_value() && (*m_spacePanSlot != slot);
    const bool navDragOwnsOtherPane = m_navDragSlot.has_value() && (*m_navDragSlot != slot);
    const bool allowGizmoInteraction =
        !m_marqueeActive && !m_spacePanSlot.has_value() && !m_navDragSlot.has_value() &&
        (gizmoActiveBefore ? (slot == m_gizmo.ownerSlot())
                           : (imageHovered && !io.KeyAlt && !ImGui::IsKeyDown(ImGuiKey_Space)));

    bool gizmoOver = false;
    {
        GizmoPaneContext gctx{};
        gctx.slot = slot;
        gctx.isOrtho = (activeCam.projection == scene::ProjectionType::Orthographic);
        gctx.gridPlane = pane.gridPlane;
        gctx.lockToRenderCamera = pane.lockToRenderCamera;
        gctx.camera = activeCam;
        gctx.imageMin = glm::vec2{imageMin.x, imageMin.y};
        gctx.imageSize = glm::vec2{canvasW, canvasH};
        gctx.allowInteraction = allowGizmoInteraction;
        sceneMutated |=
            m_gizmo.drawForPane(gctx, m_gizmoSettings, scene, selection, undoStack, gizmoOver);
    }

    const bool gizmoUsing = m_gizmo.isActive();
    const bool gizmoActiveAfter = m_gizmo.isActive();

    // Left-click-down outside any gizmo handle (without Alt):
    // - Holding Space arms universal Space+Left-drag pan across all viewports.
    // - Without Space arms Left-drag marquee box selection (short click < 4 px ray-picks).
    if (imageHovered && !io.KeyAlt && !gizmoOver && !gizmoUsing && !gizmoActiveBefore &&
        !gizmoActiveAfter && !m_navDragSlot.has_value() && !m_spacePanSlot.has_value() &&
        ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        if (ImGui::IsKeyDown(ImGuiKey_Space)) {
            m_spacePanSlot = slot;
            m_spacePanStartedThisFrame = true;
            m_marqueeArmedSlot.reset();
            m_marqueeActive = false;
        } else {
            m_marqueeArmedSlot = slot;
            m_marqueeStartScreen = glm::vec2{io.MousePos.x, io.MousePos.y};
            m_marqueeActive = false;
            m_spacePanSlot.reset();
            m_spacePanStartedThisFrame = false;
        }
    }

    // Unified navigation drag ownership across all viewports:
    // - Option (Alt) + Left-drag -> Pan / Translate (ALL views: Ortho & Perspective/Render Camera).
    // - Plain Right-drag (2-finger click-drag) or Middle-drag -> Orbit / Rotate (3D views ONLY;
    //   locked Ortho panes stay flat, and Option + Right-drag is ignored to prevent confusion).
    if (imageHovered && !gizmoActiveBefore && !gizmoActiveAfter && !gizmoUsing &&
        !m_marqueeActive && !m_spacePanSlot.has_value() && !m_navDragSlot.has_value()) {
        if (io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            m_navDragSlot = slot;
            m_navDragButton = ImGuiMouseButton_Left;
            m_navDragStartedThisFrame = true;
        } else if (!io.KeyAlt && !pane.isOrtho && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            m_navDragSlot = slot;
            m_navDragButton = ImGuiMouseButton_Right;
            m_navDragStartedThisFrame = true;
        } else if (!io.KeyAlt && !pane.isOrtho && ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
            m_navDragSlot = slot;
            m_navDragButton = ImGuiMouseButton_Middle;
            m_navDragStartedThisFrame = true;
        }
    }

    const bool marqueeArmedForThisPane =
        m_marqueeArmedSlot.has_value() && (*m_marqueeArmedSlot == slot);
    if (marqueeArmedForThisPane && !gizmoUsing && !gizmoActiveBefore && !gizmoActiveAfter &&
        ImGui::IsMouseDragging(ImGuiMouseButton_Left, kLeftPanDragThresholdPx)) {
        m_marqueeActive = true;
    }

    const bool spacePanForThisPane = m_spacePanSlot.has_value() && (*m_spacePanSlot == slot) &&
                                     (ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
                                      ImGui::IsMouseReleased(ImGuiMouseButton_Left));
    const bool navDragForThisPane =
        m_navDragSlot.has_value() && (*m_navDragSlot == slot) && (m_navDragButton >= 0) &&
        (ImGui::IsMouseDown(m_navDragButton) || ImGui::IsMouseReleased(m_navDragButton));
    const bool altPanForThisPane = navDragForThisPane && (m_navDragButton == ImGuiMouseButton_Left);

    if (spacePanForThisPane || altPanForThisPane ||
        (imageHovered && (io.KeyAlt || ImGui::IsKeyDown(ImGuiKey_Space)) && !io.WantTextInput &&
         !gizmoOver && !gizmoUsing && !m_marqueeActive)) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    // Viewport navigation (skip when gizmo or marquee is active, or another pane owns a drag).
    if (!gizmoActiveBefore && !gizmoActiveAfter && !gizmoUsing && !m_marqueeActive &&
        !marqueeOwnsOtherPane && !spacePanOwnsOtherPane && !navDragOwnsOtherPane) {
        sceneMutated |= handlePaneNavigation(
            slot, pane, scene, undoStack, glm::vec2{imageMin.x, imageMin.y}, canvasW, canvasH,
            glm::vec2{renderFrame.min.x, renderFrame.min.y},
            glm::vec2{renderFrame.width, renderFrame.height}, adjustedRenderCam, imageHovered,
            spacePanForThisPane, navDragForThisPane);
    }

    const ImVec2 imageMax(imageMin.x + canvasW, imageMin.y + canvasH);
    auto clampToCanvas = [&](glm::vec2 p) noexcept -> ImVec2 {
        return ImVec2(std::clamp(p.x, imageMin.x, imageMax.x),
                      std::clamp(p.y, imageMin.y, imageMax.y));
    };

    // Finalize Left-drag marquee box selection or short-click CPU ray-pick on Left release.
    if (marqueeArmedForThisPane && !gizmoUsing && !gizmoActiveBefore && !gizmoActiveAfter &&
        ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        const glm::vec2 mouseNow{io.MousePos.x, io.MousePos.y};
        const glm::vec2 dragVec = mouseNow - m_marqueeStartScreen;
        const float dragDistSq = glm::dot(dragVec, dragVec);
        const bool wasMarqueeDrag = m_marqueeActive || (dragDistSq >= kPickMaxDragDistanceSq);
        const bool primaryMod = io.KeyCtrl;

        if (wasMarqueeDrag) {
            const ImVec2 p0 = clampToCanvas(m_marqueeStartScreen);
            const ImVec2 p1 = clampToCanvas(mouseNow);
            const glm::vec2 uv0{(p0.x - imageMin.x) / canvasW, (p0.y - imageMin.y) / canvasH};
            const glm::vec2 uv1{(p1.x - imageMin.x) / canvasW, (p1.y - imageMin.y) / canvasH};
            const glm::vec2 uvMin{std::min(uv0.x, uv1.x), std::min(uv0.y, uv1.y)};
            const glm::vec2 uvMax{std::max(uv0.x, uv1.x), std::max(uv0.y, uv1.y)};

            const auto hits =
                scene::pickObjectsInScreenRect(scene, activeCam, aspect, uvMin, uvMax);
            if (io.KeyShift) {
                for (const core::ObjectId oid : hits) {
                    selection.addObject(oid);
                }
            } else if (primaryMod) {
                for (const core::ObjectId oid : hits) {
                    selection.toggleObject(oid);
                }
            } else {
                selection.setObjects(hits);
            }
        } else if (imageHovered && !io.KeyAlt) {
            const ImVec2 clickPos = io.MouseClickedPos[ImGuiMouseButton_Left];
            const bool clickedInside = clickPos.x >= imageMin.x && clickPos.x <= imageMax.x &&
                                       clickPos.y >= imageMin.y && clickPos.y <= imageMax.y;
            if (clickedInside) {
                const glm::vec2 uv01{
                    (io.MousePos.x - imageMin.x) / canvasW,
                    (io.MousePos.y - imageMin.y) / canvasH,
                };
                if (uv01.x >= 0.0f && uv01.x <= 1.0f && uv01.y >= 0.0f && uv01.y <= 1.0f) {
                    const core::Ray ray = activeCam.screenPointToRay(uv01, aspect);
                    scene::PickOptions pickOpts{};
                    pickOpts.includeLights =
                        !(isRenderCam && pane.showRenderPreview && m_previewStatus.hasTexture);
                    pickOpts.includeRenderCamera = !isRenderCam;
                    const scene::PickResult pick = scene::pickScene(scene, ray, pickOpts);
                    if (pick.selection.kind == scene::SelectionKind::Object && io.KeyShift) {
                        selection.addObject(core::ObjectId{pick.selection.id});
                    } else if (pick.selection.kind == scene::SelectionKind::Object && primaryMod) {
                        selection.toggleObject(core::ObjectId{pick.selection.id});
                    } else if (pick.hit() || (!io.KeyShift && !primaryMod)) {
                        selection = pick.selection;
                    }
                }
            }
        }

        m_marqueeArmedSlot.reset();
        m_marqueeActive = false;
    }

    // Draw translucent studio-blue marquee box while actively box-selecting in this pane.
    if (m_marqueeActive && m_marqueeArmedSlot.has_value() && (*m_marqueeArmedSlot == slot) &&
        ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const ImVec2 p0 = clampToCanvas(m_marqueeStartScreen);
        const ImVec2 p1 = clampToCanvas(glm::vec2{io.MousePos.x, io.MousePos.y});
        const ImVec2 rMin(std::min(p0.x, p1.x), std::min(p0.y, p1.y));
        const ImVec2 rMax(std::max(p0.x, p1.x), std::max(p0.y, p1.y));
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(rMin, rMax, IM_COL32(56, 138, 252, 42));
        dl->AddRect(rMin, rMax, IM_COL32(88, 166, 255, 225), 0.0f, 0, 1.25f);
    }

    ImGui::EndChild();
    return sceneMutated;
}

bool QuadViewport::handlePaneNavigation(uint32_t slot, ViewportPaneState& pane, scene::Scene& scene,
                                        scene::UndoStack& undoStack, glm::vec2 imageMin,
                                        float logicalWidth, float logicalHeight, glm::vec2 frameMin,
                                        glm::vec2 frameSize, const scene::Camera& adjustedRenderCam,
                                        bool isHovered, bool spacePanActive, bool navDragActive) {
    (void)slot;
    (void)undoStack;
    (void)frameMin;
    (void)frameSize;
    if (!isHovered && !spacePanActive && !navDragActive) {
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

    // Unified Option (Alt) + Left-drag (or Space + Left-drag) Pan across ALL viewports.
    // Suppress delta on the initial click-down frame (avoiding pre-press cursor jump) and keep
    // active on the release frame so the final pointer delta lands before drag teardown / Undo.
    const bool spacePanDragging = spacePanActive && !m_spacePanStartedThisFrame;
    const bool altLeftPanDrag =
        navDragActive && !m_navDragStartedThisFrame && (m_navDragButton == ImGuiMouseButton_Left);

    // Orthographic panes (Top, Bottom, Front, Back, Right, Left): Option+Left-drag pan +
    // cursor-anchored zoom; Right/Middle-drag does nothing so locked Ortho stays flat.
    if (pane.isOrtho) {
        const bool panDrag = spacePanDragging || altLeftPanDrag;
        if (panDrag) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
        if (panDrag && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
            const float worldPerPixel = (2.0f * pane.camera.orthoHalfHeight) / safeHeight;
            const glm::vec3 move =
                (-pane.camera.right() * io.MouseDelta.x + pane.camera.orthoUp() * io.MouseDelta.y) *
                worldPerPixel;
            pane.camera.position += move;
            pane.camera.target += move;
        }

        if (hasZoom) {
            const float curHalfH = std::max(pane.camera.orthoHalfHeight, core::kMinScale);
            const float effMin = std::min(kOrthoMinHalfHeight, curHalfH);
            const float effMax = std::max(kOrthoMaxHalfHeight, curHalfH);
            pane.camera.zoomOrthographicAt(zoomFactor, cursorUv, aspect, effMin, effMax);
        }
        return false;
    }

    // 3D panes (Perspective & Render Camera):
    // - Option (Alt) + Left-drag (or Space + Left-drag) -> Pan / Translate.
    // - Plain Right-drag (2-finger click-drag) or Middle-drag -> Orbit / Rotate.
    const bool rightOrbitDrag =
        navDragActive && !m_navDragStartedThisFrame && (m_navDragButton == ImGuiMouseButton_Right);
    const bool middleOrbitDrag =
        navDragActive && !m_navDragStartedThisFrame && (m_navDragButton == ImGuiMouseButton_Middle);
    const bool panDrag = spacePanDragging || altLeftPanDrag;
    const bool orbitDrag = !panDrag && (rightOrbitDrag || middleOrbitDrag);
    if (panDrag) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    // Locked Render Camera navigation mutates the scene directly (with coalesced undo snapshots).
    if (pane.lockToRenderCamera) {
        scene::Camera& cam = scene.renderCamera();
        const bool hasDragMotion =
            (panDrag || orbitDrag) && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f);

        if (!hasDragMotion && !hasZoom) {
            return false;
        }

        // Capture / hand off a single non-interleaving pre-navigation snapshot so overlapping
        // drag, pinch, and inertial wheel gestures never emit duplicate or out-of-order Undo.
        if (hasDragMotion && !m_renderCamDragging) {
            m_renderCamDragging = true;
            if (m_pinchUndoSnapshot.has_value()) {
                m_renderCamDragSnapshot = std::move(m_pinchUndoSnapshot);
                m_pinchUndoSnapshot.reset();
            } else if (m_wheelUndoSnapshot.has_value()) {
                m_renderCamDragSnapshot = std::move(m_wheelUndoSnapshot);
                m_wheelUndoSnapshot.reset();
            } else {
                m_renderCamDragSnapshot = scene;
            }
        }
        if ((hasPinch || (hasWheel && m_pinchActive)) && !m_renderCamDragging &&
            !m_pinchUndoSnapshot.has_value()) {
            if (m_wheelUndoSnapshot.has_value()) {
                m_pinchUndoSnapshot = std::move(m_wheelUndoSnapshot);
                m_wheelUndoSnapshot.reset();
            } else {
                m_pinchUndoSnapshot = scene;
            }
        }
        bool capturedWheelSnapshotThisFrame = false;
        if (hasWheel && !m_renderCamDragging && !m_pinchActive &&
            !m_pinchUndoSnapshot.has_value() && !m_wheelUndoSnapshot.has_value()) {
            m_wheelUndoSnapshot = scene;
            capturedWheelSnapshotThisFrame = true;
        }

        bool mutated = false;
        if (cam.projection == scene::ProjectionType::Orthographic) {
            if (panDrag && hasDragMotion) {
                const float worldPerPixel = (2.0f * adjustedRenderCam.orthoHalfHeight) / safeHeight;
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
                const float oldHalfH = std::max(cam.orthoHalfHeight, core::kMinScale);
                const float adjScale = std::max(adjustedRenderCam.orthoHalfHeight / oldHalfH, 1.0f);
                scene::Camera zoomedAdj = cam;
                zoomedAdj.orthoHalfHeight = oldHalfH * adjScale;
                const float effMin = std::min(kOrthoMinHalfHeight, oldHalfH) * adjScale;
                const float effMax = std::max(kOrthoMaxHalfHeight, oldHalfH) * adjScale;
                zoomedAdj.zoomOrthographicAt(zoomFactor, cursorUv, aspect, effMin, effMax);
                const float newHalfH = zoomedAdj.orthoHalfHeight / adjScale;
                if (std::abs(newHalfH - oldHalfH) > 1e-6f ||
                    glm::length(zoomedAdj.position - cam.position) > 1e-6f) {
                    cam.position = zoomedAdj.position;
                    cam.target = zoomedAdj.target;
                    cam.orthoHalfHeight = newHalfH;
                    mutated = true;
                }
            }
        } else {
            glm::vec3 offset = cam.position - cam.target;
            float dist = glm::length(offset);
            if (dist < 0.05f) {
                offset = glm::vec3{0.0f, 0.0f, 1.0f};
                dist = 1.0f;
            }

            if (panDrag && hasDragMotion) {
                const float clampedFov = std::clamp(adjustedRenderCam.fovYDeg, 1.0f, 179.0f);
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
                const glm::vec3 oldPos = cam.position;
                const float newDist = gfx::clampZoomDistancePreservingOutOfRange(
                    dist, zoomFactor, kOrbitMinDistance, kOrbitMaxDistance);
                const glm::vec3 newPos = cam.target + (offset / dist) * newDist;
                if (glm::length(newPos - oldPos) > 1e-6f) {
                    cam.position = newPos;
                    mutated = true;
                }
            }
        }

        if (mutated) {
            if (hasWheel) {
                m_lastWheelZoomTime = std::chrono::steady_clock::now();
            }
        } else if (capturedWheelSnapshotThisFrame) {
            m_wheelUndoSnapshot.reset();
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
        pane.orbitDistance = gfx::clampZoomDistancePreservingOutOfRange(
            pane.orbitDistance, zoomFactor, kOrbitMinDistance, kOrbitMaxDistance);
        syncPerspectiveOrbitCamera(pane);
    }

    return false;
}

} // namespace rs::editor
