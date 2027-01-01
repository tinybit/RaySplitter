#include "editor/render_panel.hpp"

#include "core/log.hpp"
#include "editor/render_settings_ui.hpp"
#include "io/image_io.hpp"
#include "scene/texture.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <new>
#include <optional>
#include <SDL3/SDL.h>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

constexpr float kMinZoom = 0.02f;
constexpr float kMinFitScale = 0.005f;
constexpr float kMaxZoom = 16.0f;
constexpr float kZoomStepBase = 1.15f;
constexpr float kCanvasPaddingPx = 16.0f;
constexpr float kMinVisibleImageMarginPx = 32.0f;
constexpr float kPixelHighlightMinScale = 4.0f;
constexpr int kMinRenderWindowWidth = 680;
constexpr int kMinRenderWindowHeight = 420;
constexpr int kMinSettingsWindowWidth = 320;
constexpr int kMinSettingsWindowHeight = 420;
constexpr float kSplitterWidth = 6.0f;
constexpr float kMinSidebarWidth = 285.0f;
constexpr float kMaxSidebarWidth = 460.0f;
constexpr float kMinViewerWidth = 260.0f;
constexpr float kPropertyLabelWidth = 108.0f;
constexpr int kMinRenderDim = 16;
constexpr int kMaxRenderDim = 16384;
constexpr int64_t kLiveUploadIntervalMs = 65;

struct ResolutionPreset {
    const char* label;
    uint32_t width;
    uint32_t height;
};

constexpr std::array<ResolutionPreset, 10> kResolutionPresets = {{
    {"16K UHD (15360x8640)", 15360u, 8640u},
    {"8K UHD (7680x4320)", 7680u, 4320u},
    {"6K XDR (6016x3384)", 6016u, 3384u},
    {"5K Studio (5120x2880)", 5120u, 2880u},
    {"4K UHD (3840x2160)", 3840u, 2160u},
    {"QHD (2560x1440)", 2560u, 1440u},
    {"1080p (1920x1080)", 1920u, 1080u},
    {"720p (1280x720)", 1280u, 720u},
    {"VGA (640x480)", 640u, 480u},
    {"320x240", 320u, 240u},
}};

[[nodiscard]] float currentUiScale() noexcept {
    return std::max(ImGui::GetFontSize() / 15.0f, 1.0f);
}

[[nodiscard]] glm::vec3 sanitizeColorRgb(const glm::vec3& color,
                                         const glm::vec3& fallback) noexcept {
    return glm::vec3{
        sanitizeRenderSettingFloat(color.r, 0.0f, 1.0f, fallback.r),
        sanitizeRenderSettingFloat(color.g, 0.0f, 1.0f, fallback.g),
        sanitizeRenderSettingFloat(color.b, 0.0f, 1.0f, fallback.b),
    };
}

[[nodiscard]] uint32_t roundClampDim(double value) noexcept {
    if (!std::isfinite(value)) {
        return static_cast<uint32_t>(kMinRenderDim);
    }
    const double clamped =
        std::clamp(value, static_cast<double>(kMinRenderDim), static_cast<double>(kMaxRenderDim));
    return static_cast<uint32_t>(std::llround(clamped));
}

[[nodiscard]] std::pair<uint32_t, uint32_t> solveLockedResolutionFromWidth(int requestedWidth,
                                                                           double aspect) noexcept {
    const double safeAspect = (std::isfinite(aspect) && aspect > 0.0) ? aspect : (16.0 / 9.0);
    uint32_t newW = static_cast<uint32_t>(std::clamp(requestedWidth, kMinRenderDim, kMaxRenderDim));
    const double computedH = static_cast<double>(newW) / safeAspect;
    if (!std::isfinite(computedH) || computedH > static_cast<double>(kMaxRenderDim)) {
        const uint32_t newH = static_cast<uint32_t>(kMaxRenderDim);
        newW = roundClampDim(static_cast<double>(newH) * safeAspect);
        return {newW, newH};
    }
    if (computedH < static_cast<double>(kMinRenderDim)) {
        const uint32_t newH = static_cast<uint32_t>(kMinRenderDim);
        newW = roundClampDim(static_cast<double>(newH) * safeAspect);
        return {newW, newH};
    }
    return {newW, roundClampDim(computedH)};
}

[[nodiscard]] std::pair<uint32_t, uint32_t>
solveLockedResolutionFromHeight(int requestedHeight, double aspect) noexcept {
    const double safeAspect = (std::isfinite(aspect) && aspect > 0.0) ? aspect : (16.0 / 9.0);
    uint32_t newH =
        static_cast<uint32_t>(std::clamp(requestedHeight, kMinRenderDim, kMaxRenderDim));
    const double computedW = static_cast<double>(newH) * safeAspect;
    if (!std::isfinite(computedW) || computedW > static_cast<double>(kMaxRenderDim)) {
        const uint32_t newW = static_cast<uint32_t>(kMaxRenderDim);
        newH = roundClampDim(static_cast<double>(newW) / safeAspect);
        return {newW, newH};
    }
    if (computedW < static_cast<double>(kMinRenderDim)) {
        const uint32_t newW = static_cast<uint32_t>(kMinRenderDim);
        newH = roundClampDim(static_cast<double>(newW) / safeAspect);
        return {newW, newH};
    }
    return {roundClampDim(computedW), newH};
}

[[nodiscard]] SDL_Window* sdlWindowFromImGuiViewport(const ImGuiViewport* vp) noexcept {
    if (vp == nullptr || vp->PlatformHandle == nullptr) {
        return nullptr;
    }
    const auto windowId = static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(vp->PlatformHandle));
    return (windowId != 0) ? SDL_GetWindowFromID(windowId) : nullptr;
}

void restoreAndRaiseDetachedWindow(const ImGuiViewport* vp, SDL_Window* sdlWin,
                                   bool multiViewport) noexcept {
    if (!multiViewport || vp == nullptr || vp == ImGui::GetMainViewport() || sdlWin == nullptr) {
        return;
    }
    if ((SDL_GetWindowFlags(sdlWin) & SDL_WINDOW_MINIMIZED) != 0) {
        SDL_RestoreWindow(sdlWin);
    }
    SDL_RaiseWindow(sdlWin);
}

struct RenderPanelFrameTracker {
    const RenderPanel* owner = nullptr;
    int frameCount = -1;
    bool embeddedViewerDrawn = false;
    bool detachedViewerDrawn = false;
    bool dockedSettingsDrawn = false;
    int lastDockedSettingsVisibleFrame = -1;
};

RenderPanelFrameTracker& frameTracker() noexcept {
    static RenderPanelFrameTracker s_tracker{};
    return s_tracker;
}

void beginFrameFocusTracking(const RenderPanel* owner, bool& anyPanelFocused) noexcept {
    RenderPanelFrameTracker& tracker = frameTracker();
    const int currentFrame = ImGui::GetFrameCount();
    if (tracker.owner != owner) {
        tracker = {};
        tracker.owner = owner;
        tracker.frameCount = currentFrame;
        anyPanelFocused = false;
        return;
    }
    if (tracker.frameCount != currentFrame) {
        tracker.frameCount = currentFrame;
        tracker.embeddedViewerDrawn = false;
        tracker.detachedViewerDrawn = false;
        tracker.dockedSettingsDrawn = false;
        anyPanelFocused = false;
    }
}

[[nodiscard]] bool isDockedSettingsActive(const RenderPanel* owner) noexcept {
    const RenderPanelFrameTracker& tracker = frameTracker();
    if (tracker.owner != owner || tracker.lastDockedSettingsVisibleFrame < 0) {
        return false;
    }
    return tracker.lastDockedSettingsVisibleFrame >= (ImGui::GetFrameCount() - 1);
}

[[nodiscard]] float sanitizeNonNegative(float value) noexcept {
    if (!std::isfinite(value) || value <= 0.0f) {
        return 0.0f;
    }
    return value;
}

[[nodiscard]] glm::vec3 sanitizeLinearRgb(const glm::vec3& rgb) noexcept {
    return glm::vec3{
        sanitizeNonNegative(rgb.r),
        sanitizeNonNegative(rgb.g),
        sanitizeNonNegative(rgb.b),
    };
}

/// Narkowicz (2015) ACES filmic tone-mapping approximation matching Framebuffer::copyRgba8().
[[nodiscard]] glm::vec3 acesFilmic(const glm::vec3& x) noexcept {
    constexpr float kA = 2.51f;
    constexpr float kB = 0.03f;
    constexpr float kC = 2.43f;
    constexpr float kD = 0.59f;
    constexpr float kE = 0.14f;

    const glm::vec3 safe = glm::min(x, glm::vec3{1e6f});
    const glm::vec3 numerator = safe * (kA * safe + kB);
    const glm::vec3 denominator = safe * (kC * safe + kD) + kE;
    return glm::clamp(numerator / denominator, glm::vec3{0.0f}, glm::vec3{1.0f});
}

/// IEC 61966-2-1 linear-to-sRGB8 transfer matching Framebuffer::copyRgba8().
[[nodiscard]] uint8_t linearToSrgb8(float linear) noexcept {
    if (std::isnan(linear) || linear <= 0.0f) {
        return 0u;
    }
    if (linear >= 1.0f) {
        return 255u;
    }
    const double x = static_cast<double>(linear);
    const double srgb = (x <= 0.0031308) ? (12.92 * x) : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
    return static_cast<uint8_t>(std::llround(std::clamp(srgb * 255.0, 0.0, 255.0)));
}

[[nodiscard]] float sanitizeExposure(float exposure) noexcept {
    if (!std::isfinite(exposure) || exposure <= 0.0f) {
        return 1.0f;
    }
    return exposure;
}

struct HoveredPixelInfo {
    bool valid = false;
    uint32_t x = 0;
    uint32_t y = 0;
    glm::vec3 linear{0.0f};
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
};

bool drawAccentToggleButton(const char* label, bool active) {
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

[[nodiscard]] std::string textureDisplayName(const scene::Texture& tex) {
    if (!tex.sourcePath.empty()) {
        return utf8FilenameFromPath(tex.sourcePath);
    }
    if (!tex.name.empty()) {
        return tex.name;
    }
    return "Texture #" + std::to_string(tex.id.value);
}

void formatRayCount(uint64_t rays, char* buf, size_t bufSize) {
    if (rays >= 1'000'000ULL) {
        std::snprintf(buf, bufSize, "%.2fM rays", static_cast<double>(rays) / 1.0e6);
    } else if (rays >= 1'000ULL) {
        std::snprintf(buf, bufSize, "%.1fk rays", static_cast<double>(rays) / 1.0e3);
    } else {
        std::snprintf(buf, bufSize, "%llu rays", static_cast<unsigned long long>(rays));
    }
}

void drawTelemetryBar(const render::RenderProgress& prog, uint32_t textureWidth,
                      uint32_t textureHeight, const render::RenderConfig& frozenConfig,
                      bool hasFrozenConfig, bool isPathTracer, const HoveredPixelInfo& hoveredPixel,
                      const std::string& errorText, const std::string& exportMessage,
                      bool exportMessageIsError) {
    const char* unitLabel = isPathTracer ? "passes" : "tiles";
    char progressText[128]{};
    const float fraction = std::clamp(prog.fraction(), 0.0f, 1.0f);
    switch (prog.state) {
    case render::RenderState::Running:
        if (prog.finalizing) {
            if (isPathTracer && hasFrozenConfig && frozenConfig.enableDenoise) {
                std::snprintf(progressText, sizeof(progressText), "Denoising...");
            } else {
                std::snprintf(progressText, sizeof(progressText), "Finalizing...");
            }
        } else {
            std::snprintf(progressText, sizeof(progressText), "Rendering: %.0f%% (%u/%u %s)",
                          fraction * 100.0f, static_cast<unsigned>(prog.tilesCompleted),
                          static_cast<unsigned>(prog.tilesTotal), unitLabel);
        }
        break;
    case render::RenderState::Completed:
        std::snprintf(progressText, sizeof(progressText), "Completed in %.2f s",
                      prog.elapsedMs / 1000.0);
        break;
    case render::RenderState::Cancelled:
        std::snprintf(progressText, sizeof(progressText), "Cancelled (%.0f%%, %u/%u %s)",
                      fraction * 100.0f, static_cast<unsigned>(prog.tilesCompleted),
                      static_cast<unsigned>(prog.tilesTotal), unitLabel);
        break;
    case render::RenderState::Failed:
        std::snprintf(progressText, sizeof(progressText), "Failed");
        break;
    case render::RenderState::Idle:
    default:
        std::snprintf(progressText, sizeof(progressText), "Idle");
        break;
    }

    ImGui::ProgressBar(fraction, ImVec2(-FLT_MIN, 0.0f), progressText);

    const double elapsedSec = prog.elapsedMs / 1000.0;
    const double mraysPerSec =
        (elapsedSec > 1e-6) ? (static_cast<double>(prog.raysCast) / (elapsedSec * 1.0e6)) : 0.0;

    char raysBuf[48]{};
    formatRayCount(prog.raysCast, raysBuf, sizeof(raysBuf));

    char resBuf[32]{};
    if (textureWidth > 0 && textureHeight > 0) {
        std::snprintf(resBuf, sizeof(resBuf), "%ux%u", static_cast<unsigned>(textureWidth),
                      static_cast<unsigned>(textureHeight));
    } else {
        std::snprintf(resBuf, sizeof(resBuf), "--x--");
    }

    char sppBuf[64]{};
    if (hasFrozenConfig) {
        if (isPathTracer) {
            const float avg = (prog.pixelsCompleted > 0u) ? prog.avgSamplesPerPixel() : 0.0f;
            const bool isDenoised = frozenConfig.enableDenoise &&
                                    prog.state == render::RenderState::Completed &&
                                    !prog.finalizing;
            std::snprintf(sppBuf, sizeof(sppBuf), "%.0f / %u spp (Progressive%s)", avg,
                          static_cast<unsigned>(frozenConfig.samplesPerPixel),
                          isDenoised ? ", Denoised" : "");
        } else if (frozenConfig.samplesPerPixel <= 1u && !frozenConfig.enableDof) {
            std::snprintf(sppBuf, sizeof(sppBuf), "1 spp (No AA)");
        } else if (frozenConfig.adaptiveSampling) {
            const float avg = (prog.pixelsCompleted > 0u) ? prog.avgSamplesPerPixel() : 0.0f;
            std::snprintf(sppBuf, sizeof(sppBuf), "Avg %.1f / %u spp (Adaptive)", avg,
                          static_cast<unsigned>(frozenConfig.samplesPerPixel));
        } else {
            std::snprintf(sppBuf, sizeof(sppBuf), "%u spp (Fixed)",
                          static_cast<unsigned>(frozenConfig.samplesPerPixel));
        }
        ImGui::Text("%s  |  %s  |  %s (%.2f MRays/s)  |  %.2f s", resBuf, sppBuf, raysBuf,
                    mraysPerSec, elapsedSec);
    } else {
        ImGui::Text("%s  |  %s (%.2f MRays/s)  |  %.2f s", resBuf, raysBuf, mraysPerSec,
                    elapsedSec);
    }

    if (hoveredPixel.valid) {
        ImGui::Text("px(%u,%u)  lin(%.3f, %.3f, %.3f)  sRGB(%u, %u, %u)",
                    static_cast<unsigned>(hoveredPixel.x), static_cast<unsigned>(hoveredPixel.y),
                    hoveredPixel.linear.r, hoveredPixel.linear.g, hoveredPixel.linear.b,
                    static_cast<unsigned>(hoveredPixel.r), static_cast<unsigned>(hoveredPixel.g),
                    static_cast<unsigned>(hoveredPixel.b));
    } else {
        ImGui::TextDisabled("Hover image to inspect pixel");
    }

    if (!errorText.empty()) {
        ImGui::TextColored(ImVec4(0.95f, 0.32f, 0.32f, 1.0f), "Error: %s", errorText.c_str());
    } else if (!exportMessage.empty()) {
        const ImVec4 col = exportMessageIsError ? ImVec4(0.98f, 0.36f, 0.36f, 1.0f)
                                                : ImVec4(0.28f, 0.86f, 0.52f, 1.0f);
        ImGui::TextColored(col, "%s", exportMessage.c_str());
    }
}

} // namespace

void RenderPanel::commitPendingEdit(const scene::Scene& currentScene, scene::UndoStack& undoStack) {
    flushPendingUndo(currentScene, undoStack);
}

void RenderPanel::resetPendingEdit() noexcept {
    m_pendingUndoSnapshot.reset();
    m_pendingUndoLabel.clear();
    m_pendingEditWidgetId = 0;
}

void RenderPanel::flushPendingUndo(const scene::Scene& currentScene, scene::UndoStack& undoStack) {
    if (m_pendingUndoSnapshot.has_value()) {
        if (*m_pendingUndoSnapshot != currentScene) {
            undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
        }
        resetPendingEdit();
    } else {
        m_pendingEditWidgetId = 0;
    }
}

template <typename RestorePrevFn>
void RenderPanel::trackLazyOptionUndo(scene::Scene& scene, bool editedThisFrame,
                                      scene::UndoStack& undoStack, const char* label,
                                      RestorePrevFn&& restorePrevFn) {
    const char* safeLabel = (label != nullptr) ? label : "Edit Render Settings";
    const uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
    const bool activated = ImGui::IsItemActivated();
    const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool deactivated = ImGui::IsItemDeactivated();

    auto capturePreEditScene = [&]() -> scene::Scene {
        if (!editedThisFrame) {
            return scene;
        }
        // Temporarily restore only the tiny pre-edit field to snapshot the exact pre-edit Scene.
        scene::Scene snapshot = scene;
        restorePrevFn(snapshot);
        return snapshot;
    };

    if (activated) {
        const scene::Scene preScene = capturePreEditScene();
        if (m_pendingUndoSnapshot.has_value()) {
            if (*m_pendingUndoSnapshot != preScene) {
                undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
            }
        }
        m_pendingUndoSnapshot = preScene;
        m_pendingUndoLabel = safeLabel;
        m_pendingEditWidgetId = widgetId;
    } else if (editedThisFrame) {
        if (!m_pendingUndoSnapshot.has_value()) {
            m_pendingUndoSnapshot = capturePreEditScene();
            m_pendingUndoLabel = safeLabel;
            m_pendingEditWidgetId = widgetId;
        } else if (m_pendingEditWidgetId != 0u && m_pendingEditWidgetId != widgetId) {
            const scene::Scene preScene = capturePreEditScene();
            if (*m_pendingUndoSnapshot != preScene) {
                undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
            }
            m_pendingUndoSnapshot = preScene;
            m_pendingUndoLabel = safeLabel;
            m_pendingEditWidgetId = widgetId;
        }
    }

    const bool ownsPending = m_pendingUndoSnapshot.has_value() &&
                             (m_pendingEditWidgetId == 0u || m_pendingEditWidgetId == widgetId);

    if (deactivatedAfterEdit) {
        if (ownsPending) {
            if (*m_pendingUndoSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
            }
            resetPendingEdit();
        } else if (editedThisFrame && !m_pendingUndoSnapshot.has_value()) {
            undoStack.pushUndoState(capturePreEditScene(), safeLabel);
        }
    } else if (deactivated) {
        if (ownsPending) {
            resetPendingEdit();
        }
    }
}

glm::vec3 RenderPanel::resolveFocusTarget(const scene::Scene& scene,
                                          const scene::Selection& selection) const noexcept {
    if (selection.kind == scene::SelectionKind::Object) {
        if (const auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            return obj->transform.position;
        }
    } else if (selection.kind == scene::SelectionKind::Light) {
        if (const auto* light = scene.findLight(core::LightId{selection.id})) {
            return light->transform.position;
        }
    }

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

void RenderPanel::drawEngineCombo(bool rendering) {
    ImGui::BeginDisabled(rendering || m_engines.empty());
    const bool validIdx = !m_engines.empty() && m_selectedEngineIndex < m_engines.size();
    const char* enginePreview =
        validIdx ? m_engines[m_selectedEngineIndex].displayName.c_str() : "No Render Engine";
    if (ImGui::BeginCombo("##RenderEngine", enginePreview)) {
        for (size_t i = 0; i < m_engines.size(); ++i) {
            const bool selected = (i == m_selectedEngineIndex);
            if (ImGui::Selectable(m_engines[i].displayName.c_str(), selected)) {
                if (i != m_selectedEngineIndex) {
                    m_selectedEngineIndex = i;
                    m_lastError.clear();
                    m_startFailed = false;
                    m_hasRenderConfig = false;
                    ensureEngineSelected();
                }
            }
            if (!m_engines[i].details.empty() &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("%s", m_engines[i].details.c_str());
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    if (validIdx && !m_engines[m_selectedEngineIndex].details.empty() &&
        ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", m_engines[m_selectedEngineIndex].details.c_str());
    }
    ImGui::EndDisabled();
}

bool RenderPanel::drawRenderSettingsContent(scene::Scene& scene, const scene::Selection& selection,
                                            scene::UndoStack& undoStack, bool includeEngineSelector,
                                            bool showHeaderTitle, bool* outRequestOpenHdri) {
    bool mutated = false;
    scene::RenderSettings& rs = scene.renderSettings();
    const float uiScale = currentUiScale();
    const float labelWidth = std::round(kPropertyLabelWidth * uiScale);
    ImGui::PushID(includeEngineSelector ? "RenderSettingsWindow" : "RenderSettingsSidebar");

    auto applyResolution = [&](uint32_t newW, uint32_t newH, const char* undoLabel) {
        flushPendingUndo(scene, undoStack);
        if (rs.width != newW || rs.height != newH) {
            undoStack.pushUndoState(scene, undoLabel);
            rs.width = newW;
            rs.height = newH;
            mutated = true;
        }
    };

    auto applyResolutionScale = [&](double factor, const char* undoLabel) {
        const double curW = static_cast<double>(std::max(rs.width, 1u));
        const double curH = static_cast<double>(std::max(rs.height, 1u));
        double effectiveFactor = factor;
        if (factor > 1.0) {
            const double maxFactor = std::min(static_cast<double>(kMaxRenderDim) / curW,
                                              static_cast<double>(kMaxRenderDim) / curH);
            effectiveFactor = std::min(factor, std::max(1.0, maxFactor));
        } else if (factor < 1.0) {
            const double minFactor = std::max(static_cast<double>(kMinRenderDim) / curW,
                                              static_cast<double>(kMinRenderDim) / curH);
            effectiveFactor = std::max(factor, std::min(1.0, minFactor));
        }
        const uint32_t newW = roundClampDim(curW * effectiveFactor);
        const uint32_t newH = roundClampDim(curH * effectiveFactor);
        applyResolution(newW, newH, undoLabel);
    };

    if (showHeaderTitle) {
        ImGui::TextUnformatted("Render Settings");
        ImGui::Separator();
    }

    // --- 1. Engine ---
    if (includeEngineSelector) {
        if (ImGui::CollapsingHeader("Engine", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SetNextItemWidth(-FLT_MIN);
            const std::string_view prevEngineId = selectedEngineId();
            drawEngineCombo(isRendering());
            if (selectedEngineId() != prevEngineId) {
                flushPendingUndo(scene, undoStack);
            }
            ImGui::Spacing();
        }
    }

    const std::string_view activeEngineId = selectedEngineId();
    const bool rendering = isRendering();

    // --- 2. Output & Resolution ---
    if (ImGui::CollapsingHeader("Output & Resolution", ImGuiTreeNodeFlags_DefaultOpen)) {
        char nativeLabel[64]{};
        std::snprintf(nativeLabel, sizeof(nativeLabel), "Native Display (%ux%u)",
                      static_cast<unsigned>(m_nativeDisplayWidth),
                      static_cast<unsigned>(m_nativeDisplayHeight));
        const bool isNative =
            (rs.width == m_nativeDisplayWidth && rs.height == m_nativeDisplayHeight);

        char presetPreview[64]{};
        if (isNative) {
            std::snprintf(presetPreview, sizeof(presetPreview), "%s", nativeLabel);
        } else {
            const char* matchedLabel = nullptr;
            for (const auto& preset : kResolutionPresets) {
                if (rs.width == preset.width && rs.height == preset.height) {
                    matchedLabel = preset.label;
                    break;
                }
            }
            if (matchedLabel != nullptr) {
                std::snprintf(presetPreview, sizeof(presetPreview), "%s", matchedLabel);
            } else {
                std::snprintf(presetPreview, sizeof(presetPreview), "Custom (%ux%u)",
                              static_cast<unsigned>(rs.width), static_cast<unsigned>(rs.height));
            }
        }

        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##ResPreset", presetPreview)) {
            if (ImGui::Selectable(nativeLabel, isNative)) {
                applyResolution(m_nativeDisplayWidth, m_nativeDisplayHeight,
                                "Set Native Display Resolution");
            }
            if (isNative) {
                ImGui::SetItemDefaultFocus();
            }
            ImGui::Separator();
            for (const auto& preset : kResolutionPresets) {
                const bool selected =
                    (!isNative && rs.width == preset.width && rs.height == preset.height);
                if (ImGui::Selectable(preset.label, selected)) {
                    applyResolution(preset.width, preset.height, "Change Render Resolution");
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        if (drawAccentToggleButton("Native", isNative)) {
            applyResolution(m_nativeDisplayWidth, m_nativeDisplayHeight,
                            "Set Native Display Resolution");
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Match display physical resolution (%ux%u)",
                              static_cast<unsigned>(m_nativeDisplayWidth),
                              static_cast<unsigned>(m_nativeDisplayHeight));
        }

        const bool canScaleDown = (rs.width > static_cast<uint32_t>(kMinRenderDim) &&
                                   rs.height > static_cast<uint32_t>(kMinRenderDim));
        const bool canScaleUp = (rs.width < static_cast<uint32_t>(kMaxRenderDim) &&
                                 rs.height < static_cast<uint32_t>(kMaxRenderDim));

        ImGui::SameLine();
        ImGui::BeginDisabled(!canScaleDown);
        if (ImGui::Button("0.5x")) {
            applyResolutionScale(0.5, "Halve Render Resolution");
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Halve render resolution (0.5x)");
        }

        ImGui::SameLine();
        ImGui::BeginDisabled(!canScaleUp);
        if (ImGui::Button("2x")) {
            applyResolutionScale(2.0, "Double Render Resolution");
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Double render resolution (2x)");
        }

        const double megapixels =
            (static_cast<double>(rs.width) * static_cast<double>(rs.height)) / 1.0e6;
        char mpBuf[32]{};
        std::snprintf(mpBuf, sizeof(mpBuf), "%.2f MP", megapixels);
        const float mpWidth = ImGui::CalcTextSize(mpBuf).x;
        const float rightX = ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX() - mpWidth;
        if (rightX > ImGui::GetCursorPosX() + std::round(6.0f * uiScale)) {
            ImGui::SameLine(rightX);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", mpBuf);
        }

        if (beginRenderSettingsTable("##ResProps", labelWidth)) {
            renderSettingsPropertyRow("Width");
            {
                const uint32_t prevW = rs.width;
                const uint32_t prevH = rs.height;
                int width = std::clamp(static_cast<int>(rs.width), kMinRenderDim, kMaxRenderDim);
                const bool edited =
                    ImGui::DragInt("##Width", &width, 8.0f, kMinRenderDim, kMaxRenderDim, "%d",
                                   ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
                    const bool justActivated = ImGui::IsItemActivated();
                    const bool samePendingWidget = !justActivated &&
                                                   m_pendingUndoSnapshot.has_value() &&
                                                   m_pendingEditWidgetId == widgetId;
                    const uint32_t refW =
                        samePendingWidget ? m_pendingUndoSnapshot->renderSettings().width : prevW;
                    const uint32_t refH =
                        samePendingWidget ? m_pendingUndoSnapshot->renderSettings().height : prevH;
                    const double aspect =
                        (refW > 0u && refH > 0u)
                            ? (static_cast<double>(refW) / static_cast<double>(refH))
                            : (16.0 / 9.0);
                    uint32_t newW =
                        static_cast<uint32_t>(std::clamp(width, kMinRenderDim, kMaxRenderDim));
                    uint32_t newH = rs.height;
                    if (m_lockAspect) {
                        const auto [solvedW, solvedH] =
                            solveLockedResolutionFromWidth(width, aspect);
                        newW = solvedW;
                        newH = solvedH;
                    }
                    if (newW != rs.width || newH != rs.height) {
                        rs.width = newW;
                        rs.height = newH;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Render Width",
                                    [prevW, prevH](scene::Scene& snap) {
                                        snap.renderSettings().width = prevW;
                                        snap.renderSettings().height = prevH;
                                    });
            }

            renderSettingsPropertyRow("Height");
            {
                const uint32_t prevW = rs.width;
                const uint32_t prevH = rs.height;
                int height = std::clamp(static_cast<int>(rs.height), kMinRenderDim, kMaxRenderDim);
                const bool edited =
                    ImGui::DragInt("##Height", &height, 8.0f, kMinRenderDim, kMaxRenderDim, "%d",
                                   ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t widgetId = static_cast<uint32_t>(ImGui::GetItemID());
                    const bool justActivated = ImGui::IsItemActivated();
                    const bool samePendingWidget = !justActivated &&
                                                   m_pendingUndoSnapshot.has_value() &&
                                                   m_pendingEditWidgetId == widgetId;
                    const uint32_t refW =
                        samePendingWidget ? m_pendingUndoSnapshot->renderSettings().width : prevW;
                    const uint32_t refH =
                        samePendingWidget ? m_pendingUndoSnapshot->renderSettings().height : prevH;
                    const double aspect =
                        (refW > 0u && refH > 0u)
                            ? (static_cast<double>(refW) / static_cast<double>(refH))
                            : (16.0 / 9.0);
                    uint32_t newW = rs.width;
                    uint32_t newH =
                        static_cast<uint32_t>(std::clamp(height, kMinRenderDim, kMaxRenderDim));
                    if (m_lockAspect) {
                        const auto [solvedW, solvedH] =
                            solveLockedResolutionFromHeight(height, aspect);
                        newW = solvedW;
                        newH = solvedH;
                    }
                    if (newW != rs.width || newH != rs.height) {
                        rs.width = newW;
                        rs.height = newH;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Render Height",
                                    [prevW, prevH](scene::Scene& snap) {
                                        snap.renderSettings().width = prevW;
                                        snap.renderSettings().height = prevH;
                                    });
            }

            renderSettingsPropertyRow("Lock Aspect");
            if (ImGui::Checkbox("##LockAspect", &m_lockAspect)) {
                flushPendingUndo(scene, undoStack);
            }
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%.3f", static_cast<double>(rs.aspectRatio()));

            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // --- 3. Modular Engine Settings Dispatch ---
    RenderSettingsUiContext uiCtx{
        scene,
        undoStack,
        activeEngineId,
        rendering,
        uiScale,
        [this, &scene, &undoStack]() { flushPendingUndo(scene, undoStack); },
        [this, &scene, &undoStack](bool edited, const char* label,
                                   std::function<void(scene::Scene&)> restorePrevFn) {
            trackLazyOptionUndo(scene, edited, undoStack, label, std::move(restorePrevFn));
        },
    };
    if (activeEngineId.starts_with("pathtracer_")) {
        mutated |= drawPathTracerEngineSettingsUi(uiCtx);
    } else {
        mutated |= drawWhittedEngineSettingsUi(uiCtx);
    }

    // --- 4. Depth of Field ---
    if (ImGui::CollapsingHeader("Depth of Field")) {
        if (beginRenderSettingsTable("##DofProps", labelWidth)) {
            renderSettingsPropertyRow("Enable DoF");
            {
                bool dof = rs.enableDof;
                if (ImGui::Checkbox("##EnableDof", &dof)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, dof ? "Enable Depth of Field"
                                                       : "Disable Depth of Field");
                    rs.enableDof = dof;
                    mutated = true;
                }
            }

            if (rs.enableDof) {
                renderSettingsPropertyRow("Aperture");
                {
                    const float prevAp = rs.aperture;
                    float aperture = sanitizeRenderSettingFloat(rs.aperture, 0.0f, 2.0f, 0.08f);
                    const bool edited =
                        ImGui::DragFloat("##Aperture", &aperture, 0.005f, 0.0f, 2.0f, "%.3f",
                                         ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const float sanitized =
                            sanitizeRenderSettingFloat(aperture, 0.0f, 2.0f, prevAp);
                        if (sanitized != rs.aperture) {
                            rs.aperture = sanitized;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazyOptionUndo(
                        scene, changed, undoStack, "Edit DoF Aperture",
                        [prevAp](scene::Scene& snap) { snap.renderSettings().aperture = prevAp; });
                }

                renderSettingsPropertyRow("Focus Dist");
                {
                    const float prevFocus = rs.focusDistance;
                    float focusDist =
                        sanitizeRenderSettingFloat(rs.focusDistance, 0.1f, 200.0f, 7.5f);
                    const bool edited =
                        ImGui::DragFloat("##FocusDist", &focusDist, 0.05f, 0.1f, 200.0f, "%.2f",
                                         ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const float sanitized =
                            sanitizeRenderSettingFloat(focusDist, 0.1f, 200.0f, prevFocus);
                        if (sanitized != rs.focusDistance) {
                            rs.focusDistance = sanitized;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazyOptionUndo(scene, changed, undoStack, "Edit DoF Focus Distance",
                                        [prevFocus](scene::Scene& snap) {
                                            snap.renderSettings().focusDistance = prevFocus;
                                        });
                }
            }

            ImGui::EndTable();
        }

        if (rs.enableDof) {
            if (ImGui::Button("Focus on Selected", ImVec2(-FLT_MIN, 0.0f))) {
                flushPendingUndo(scene, undoStack);
                const scene::Camera& cam = scene.renderCamera();
                const glm::vec3 targetPt = resolveFocusTarget(scene, selection);
                const glm::vec3 delta = targetPt - cam.position;
                const float axialDist = glm::dot(delta, cam.forward());
                const float dist = (std::isfinite(axialDist) && axialDist > 0.05f)
                                       ? axialDist
                                       : std::max(0.05f, glm::length(delta));
                if (std::isfinite(dist)) {
                    const float clampedDist = std::clamp(dist, 0.1f, 200.0f);
                    if (clampedDist != rs.focusDistance) {
                        undoStack.pushUndoState(scene, "Focus DoF on Selected");
                        rs.focusDistance = clampedDist;
                        mutated = true;
                    }
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Set focus distance to selected object/light (or scene center)");
            }
        }
        ImGui::Spacing();
    }

    // --- 5. World Environment ---
    if (ImGui::CollapsingHeader("World Environment")) {
        if (beginRenderSettingsTable("##WorldEnvProps", labelWidth)) {
            renderSettingsPropertyRow(
                "Env Map (HDRI)", "Equirectangular HDRI or LDR environment map (.hdr, .png, .jpg)");
            {
                const auto envTex = scene.findTexture(rs.environmentTextureId);
                if (envTex != nullptr) {
                    const std::string displayName = textureDisplayName(*envTex);
                    const char* rangeTag = envTex->isHdr() ? "HDR" : "LDR";
                    ImGui::TextWrapped("%s (%s, %ux%u)", displayName.c_str(), rangeTag,
                                       static_cast<unsigned>(envTex->width),
                                       static_cast<unsigned>(envTex->height));
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        if (!envTex->sourcePath.empty()) {
                            ImGui::SetTooltip("%s (%s, %ux%u)\n%s", envTex->name.c_str(), rangeTag,
                                              static_cast<unsigned>(envTex->width),
                                              static_cast<unsigned>(envTex->height),
                                              envTex->sourcePath.c_str());
                        } else {
                            ImGui::SetTooltip("%s (%s, %ux%u)", envTex->name.c_str(), rangeTag,
                                              static_cast<unsigned>(envTex->width),
                                              static_cast<unsigned>(envTex->height));
                        }
                    }
                } else if (rs.environmentTextureId.valid()) {
                    ImGui::TextColored(
                        ImVec4(0.95f, 0.55f, 0.30f, 1.0f), "Missing (#%llu)",
                        static_cast<unsigned long long>(rs.environmentTextureId.value));
                } else {
                    ImGui::TextDisabled("None (Sky Gradient)");
                }

                const bool canBrowseHdri = (outRequestOpenHdri != nullptr);
                ImGui::BeginDisabled(!canBrowseHdri);
                if (ImGui::Button("Browse...##BrowseHdri")) {
                    flushPendingUndo(scene, undoStack);
                    if (outRequestOpenHdri != nullptr) {
                        *outRequestOpenHdri = true;
                    }
                }
                ImGui::EndDisabled();

                ImGui::SameLine();
                ImGui::BeginDisabled(!rs.environmentTextureId.valid());
                if (ImGui::Button("Clear##ClearHdri")) {
                    flushPendingUndo(scene, undoStack);
                    if (rs.environmentTextureId.valid()) {
                        undoStack.pushUndoState(scene, "Clear Environment Map");
                        rs.environmentTextureId = core::TextureId{};
                        mutated = true;
                    }
                }
                ImGui::EndDisabled();
            }

            if (rs.environmentTextureId.valid()) {
                renderSettingsPropertyRow("Env Intensity",
                                          "Brightness multiplier for the environment map");
                {
                    const float prevIntensity = rs.environmentIntensity;
                    float intensity =
                        sanitizeRenderSettingFloat(rs.environmentIntensity, 0.05f, 10.0f, 1.0f);
                    const bool edited =
                        ImGui::DragFloat("##EnvIntensity", &intensity, 0.02f, 0.05f, 10.0f, "%.2f",
                                         ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const float sanitized =
                            sanitizeRenderSettingFloat(intensity, 0.05f, 10.0f, prevIntensity);
                        if (sanitized != rs.environmentIntensity) {
                            rs.environmentIntensity = sanitized;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazyOptionUndo(scene, changed, undoStack, "Edit Environment Intensity",
                                        [prevIntensity](scene::Scene& snap) {
                                            snap.renderSettings().environmentIntensity =
                                                prevIntensity;
                                        });
                }

                renderSettingsPropertyRow(
                    "Env Rotation", "Horizontal yaw rotation of the environment map in degrees");
                {
                    const float prevRot = rs.environmentRotationDeg;
                    float rot = sanitizeRenderSettingFloat(rs.environmentRotationDeg, -180.0f,
                                                           180.0f, 0.0f);
                    const bool edited =
                        ImGui::SliderFloat("##EnvRotation", &rot, -180.0f, 180.0f, "%.1f deg",
                                           ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const float sanitized =
                            sanitizeRenderSettingFloat(rot, -180.0f, 180.0f, prevRot);
                        if (sanitized != rs.environmentRotationDeg) {
                            rs.environmentRotationDeg = sanitized;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazyOptionUndo(scene, changed, undoStack, "Edit Environment Rotation",
                                        [prevRot](scene::Scene& snap) {
                                            snap.renderSettings().environmentRotationDeg = prevRot;
                                        });
                }
            }

            renderSettingsPropertyRow("Sky Gradient");
            {
                bool sky = rs.useSkyGradient;
                if (ImGui::Checkbox("##SkyGradient", &sky)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene,
                                            sky ? "Enable Sky Gradient" : "Disable Sky Gradient");
                    rs.useSkyGradient = sky;
                    mutated = true;
                }
            }

            renderSettingsPropertyRow("Background");
            {
                const glm::vec3 prevBg = rs.backgroundColor;
                glm::vec3 bg = sanitizeColorRgb(rs.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
                const bool edited = ImGui::ColorEdit3("##Background", glm::value_ptr(bg));
                bool changed = false;
                if (edited) {
                    const glm::vec3 sanitized = sanitizeColorRgb(bg, prevBg);
                    if (sanitized != rs.backgroundColor) {
                        rs.backgroundColor = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Background Color",
                                    [prevBg](scene::Scene& snap) {
                                        snap.renderSettings().backgroundColor = prevBg;
                                    });
            }

            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // --- 6. Atmosphere ---
    if (ImGui::CollapsingHeader("Atmosphere")) {
        if (beginRenderSettingsTable("##AtmoProps", labelWidth)) {
            renderSettingsPropertyRow("Distance Fog");
            {
                bool fog = rs.enableFog;
                if (ImGui::Checkbox("##DistanceFog", &fog)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene,
                                            fog ? "Enable Distance Fog" : "Disable Distance Fog");
                    rs.enableFog = fog;
                    mutated = true;
                }
            }

            ImGui::BeginDisabled(!rs.enableFog);
            renderSettingsPropertyRow("Fog Density");
            {
                const float prevDensity = rs.fogDensity;
                float density = sanitizeRenderSettingFloat(rs.fogDensity, 0.0f, 2.0f, 0.04f);
                const bool edited = ImGui::DragFloat("##FogDensity", &density, 0.005f, 0.0f, 2.0f,
                                                     "%.3f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(density, 0.0f, 2.0f, prevDensity);
                    if (sanitized != rs.fogDensity) {
                        rs.fogDensity = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Fog Density",
                                    [prevDensity](scene::Scene& snap) {
                                        snap.renderSettings().fogDensity = prevDensity;
                                    });
            }

            renderSettingsPropertyRow("Fog Color");
            {
                const glm::vec3 prevFogColor = rs.fogColor;
                glm::vec3 fogColor = sanitizeColorRgb(rs.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});
                const bool edited = ImGui::ColorEdit3("##FogColor", glm::value_ptr(fogColor));
                bool changed = false;
                if (edited) {
                    const glm::vec3 sanitized = sanitizeColorRgb(fogColor, prevFogColor);
                    if (sanitized != rs.fogColor) {
                        rs.fogColor = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Fog Color",
                                    [prevFogColor](scene::Scene& snap) {
                                        snap.renderSettings().fogColor = prevFogColor;
                                    });
            }
            ImGui::EndDisabled();

            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // --- 7. Tone Mapping & Compute ---
    if (ImGui::CollapsingHeader("Tone Mapping & Compute")) {
        if (beginRenderSettingsTable("##OutputProps", labelWidth)) {
            renderSettingsPropertyRow("Exposure");
            {
                const float prevExp = rs.exposure;
                float exposure = sanitizeRenderSettingFloat(rs.exposure, 0.05f, 10.0f, 1.0f);
                const bool edited = ImGui::DragFloat("##Exposure", &exposure, 0.02f, 0.05f, 10.0f,
                                                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(exposure, 0.05f, 10.0f, prevExp);
                    if (sanitized != rs.exposure) {
                        rs.exposure = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(
                    scene, changed, undoStack, "Edit Exposure",
                    [prevExp](scene::Scene& snap) { snap.renderSettings().exposure = prevExp; });
            }

            renderSettingsPropertyRow("ACES Filmic");
            {
                bool aces = rs.acesToneMap;
                if (ImGui::Checkbox("##AcesToneMap", &aces)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, aces ? "Enable ACES Tone Map"
                                                        : "Disable ACES Tone Map");
                    rs.acesToneMap = aces;
                    mutated = true;
                }
            }

            const bool isGpuEngine =
                (activeEngineId == "whitted_metal_gpu" || activeEngineId == "pathtracer_metal_gpu");
            if (!isGpuEngine) {
                renderSettingsPropertyRow("Threads",
                                          "Number of CPU worker threads (0 = all available cores)");
                const uint32_t prevThreads = rs.threadCount;
                int threads = std::clamp(static_cast<int>(rs.threadCount), 0, 256);
                const char* fmt = (threads == 0) ? "0 (Auto)" : "%d";
                const bool edited = ImGui::DragInt("##Threads", &threads, 0.25f, 0, 256, fmt,
                                                   ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(threads, 0, 256));
                    if (clamped != rs.threadCount) {
                        rs.threadCount = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazyOptionUndo(scene, changed, undoStack, "Edit Thread Count",
                                    [prevThreads](scene::Scene& snap) {
                                        snap.renderSettings().threadCount = prevThreads;
                                    });
            }

            ImGui::EndTable();
        }
    }

    ImGui::PopID();
    return mutated;
}

RenderPanel::RenderPanel() {
    m_engines = render::availableRenderEngines();
    // Prefer hardware-accelerated Metal GPU by default on Apple Silicon / macOS when available;
    // users can switch freely between Metal GPU and Whitted CPU in the Engine dropdown.
    for (size_t i = 0; i < m_engines.size(); ++i) {
        if (m_engines[i].id == "whitted_metal_gpu") {
            m_selectedEngineIndex = i;
            break;
        }
    }
    ensureEngineSelected();
}

RenderPanel::~RenderPanel() {
    shutdown();
}

bool RenderPanel::isRendering() const noexcept {
    return m_engine != nullptr && m_engine->isRunning();
}

void RenderPanel::setSelectedEngineId(std::string_view engineId) {
    if (isRendering()) {
        return;
    }
    if (m_engines.empty()) {
        m_engines = render::availableRenderEngines();
    }
    for (size_t i = 0; i < m_engines.size(); ++i) {
        if (m_engines[i].id == engineId) {
            if (i != m_selectedEngineIndex) {
                m_selectedEngineIndex = i;
                m_lastError.clear();
                m_startFailed = false;
                if (!m_hasValidRenderImage) {
                    m_hasRenderConfig = false;
                }
                ensureEngineSelected();
            }
            return;
        }
    }
}

void RenderPanel::ensureEngineSelected() {
    if (m_engines.empty()) {
        m_engines = render::availableRenderEngines();
    }
    if (m_engines.empty()) {
        m_lastError = "No render engines are registered";
        return;
    }

    if (m_selectedEngineIndex >= m_engines.size()) {
        m_selectedEngineIndex = 0;
    }

    const std::string& targetId = m_engines[m_selectedEngineIndex].id;
    if (m_engine && std::string_view(m_engine->id()) == targetId) {
        return;
    }

    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
        m_engine.reset();
    }

    auto created = render::createRenderEngine(targetId);
    if (created.isErr()) {
        m_lastError = created.error();
        core::logError("Render", m_lastError);
        return;
    }

    m_engine = std::move(created.value());
    m_lastError.clear();
}

void RenderPanel::startRender(const scene::Scene& scene, bool openDetachedWindow) {
    if (openDetachedWindow || m_detachedWindow) {
        m_open = true;
        m_detachedWindow = true;
        m_pendingRaiseFrames = 3;
    }
    if (m_beforeRenderCb) {
        m_beforeRenderCb();
    }
    ensureEngineSelected();

    if (!m_engine) {
        if (m_lastError.empty()) {
            m_lastError = "No render engine available";
        }
        m_startFailed = true;
        m_hasValidRenderImage = false;
        m_hasRenderConfig = false;
        core::logError("Render", m_lastError);
        return;
    }

    // Cancel and join any prior render so clicking Render again restarts cleanly.
    if (m_engine->isRunning()) {
        m_engine->cancel();
    }
    m_engine->wait();

    // Clear prior render state BEFORE invoking the engine so async Metal starts never flash
    // stale prior framebuffers or suffer a 65 ms first-frame upload throttle.
    m_startFailed = false;
    m_lastError.clear();
    m_exportMessage.clear();
    m_exportMessageIsError = false;
    m_displayTexture = {};
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
    m_failedUploadRevision = 0;
    m_lastTextureUploadTime = {};
    m_stagingRgba8.clear();
    m_hasValidRenderImage = false;
    m_hasRenderConfig = false;
    m_framebuffer.resize(0u, 0u);

    try {
        auto snapshot = render::SceneSnapshot::buildFromScene(scene);
        const render::RenderConfig config =
            render::RenderConfig::fromSceneSettings(scene.renderSettings(), selectedEngineId());

        const auto startResult = m_engine->startRender(std::move(snapshot), config, m_framebuffer);
        if (startResult.isErr()) {
            m_startFailed = true;
            m_lastError = startResult.error();
            core::logError("Render", m_lastError);
            return;
        }

        m_lastRenderConfig = config;
        m_hasRenderConfig = true;
    } catch (const std::exception& ex) {
        m_lastError = ex.what();
        m_startFailed = true;
        core::logError("Render", m_lastError);
        return;
    } catch (...) {
        m_lastError = "Unexpected error starting render";
        m_startFailed = true;
        core::logError("Render", m_lastError);
        return;
    }
}

void RenderPanel::cancelRender() noexcept {
    if (m_engine) {
        m_engine->cancel();
    }
}

void RenderPanel::clearImageForNewScene() {
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
    }
    m_framebuffer.resize(0u, 0u);
    m_displayTexture = {};
    m_stagingRgba8.clear();
    m_stagingRgba8.shrink_to_fit();
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
    m_failedUploadRevision = 0;
    m_lastTextureUploadTime = {};
    m_hasValidRenderImage = false;
    m_startFailed = false;
    m_lastError.clear();
    m_exportMessage.clear();
    m_exportMessageIsError = false;
    m_hasRenderConfig = false;
}

void RenderPanel::shutdown() {
    resetPendingEdit();
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
        m_engine.reset();
    }
    m_displayTexture = {};
    m_stagingRgba8.clear();
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
    m_failedUploadRevision = 0;
    m_hasValidRenderImage = false;
    m_startFailed = false;
    m_hasRenderConfig = false;
    m_configuredWindowId = 0;
    m_configuredSettingsWindowId = 0;
    m_pendingRaiseFrames = 0;
    m_pendingSettingsRaiseFrames = 0;
    m_anyPanelFocused = false;
    m_renderWindow = nullptr;
    m_lastTextureUploadTime = {};
    RenderPanelFrameTracker& tracker = frameTracker();
    if (tracker.owner == this) {
        tracker = {};
    }
}

bool RenderPanel::captureRgba8Snapshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                       uint32_t& outHeight) const {
    if (!hasExportableImage()) {
        outRgba8.clear();
        outWidth = 0;
        outHeight = 0;
        return false;
    }
    try {
        return m_framebuffer.copyRgba8(outRgba8, outWidth, outHeight);
    } catch (const std::bad_alloc&) {
        outRgba8.clear();
        outWidth = 0;
        outHeight = 0;
        core::logError("Render", "Out of memory snapshotting render framebuffer for PNG export");
        return false;
    }
}

core::Result<void> RenderPanel::savePngToDisk(const std::filesystem::path& path) const {
    return io::saveFramebufferToPng(m_framebuffer, path);
}

void RenderPanel::onPinchBegin() noexcept {
    m_pinchActive = true;
    m_pendingPinchScale = 1.0f;
}

void RenderPanel::onPinchUpdate(float scale) noexcept {
    if (!m_pinchActive || !std::isfinite(scale) || scale <= 0.0f) {
        return;
    }
    const float clamped = std::clamp(scale, 0.25f, 4.0f);
    m_pendingPinchScale = std::clamp(m_pendingPinchScale * clamped, 0.1f, 10.0f);
}

void RenderPanel::onPinchEnd() noexcept {
    m_pinchActive = false;
}

void RenderPanel::setExportFeedback(std::string message, bool isError) {
    m_exportMessage = std::move(message);
    m_exportMessageIsError = isError;
}

void RenderPanel::refreshValidRenderImage() noexcept {
    if (!hasImage() || m_startFailed) {
        m_hasValidRenderImage = false;
        return;
    }
    if (!m_hasValidRenderImage && m_engine && (isRendering() || m_hasRenderConfig)) {
        try {
            const render::RenderProgress curProg = m_engine->progress();
            if (curProg.state == render::RenderState::Completed || curProg.tilesCompleted > 0u) {
                m_hasValidRenderImage = true;
            }
        } catch (...) {
            // Preserve prior state if querying progress fails to allocate.
        }
    }
}

void RenderPanel::syncTextureIfNeeded(gfx::IViewportBackend& backend) {
    // Check running state before revision so once rendering finishes, the final revision is
    // guaranteed visible and uploaded immediately on the exact completion frame.
    const bool rendering = isRendering();
    // Capture revision before copyDirtyRgba8 so any concurrent tile write forces a re-sync next
    // frame rather than being skipped.
    const uint64_t currentRev = m_framebuffer.revision();
    if (m_failedUploadRevision != 0 && currentRev == m_failedUploadRevision) {
        return;
    }

    const bool needsUpload =
        (currentRev != m_uploadedRevision) || (!m_displayTexture.valid() && hasImage());
    if (!needsUpload) {
        return;
    }

    // Throttle live full-buffer uploads during active renders so 4K/8K/16K (33-530 MB RGBA8)
    // never saturates GPU/memory bandwidth or drops UI frame rate.
    const bool forceImmediate = !rendering || !m_displayTexture.valid() ||
                                m_lastTextureUploadTime == std::chrono::steady_clock::time_point{};
    if (!forceImmediate) {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastTextureUploadTime)
                .count();
        if (elapsedMs < kLiveUploadIntervalMs) {
            return;
        }
    }

    uint32_t w = 0;
    uint32_t h = 0;
    scene::DirtyRect dirty{};
    try {
        if (m_framebuffer.copyDirtyRgba8(m_stagingRgba8, w, h, dirty)) {
            gfx::ViewportTexture uploaded = m_displayTexture;
            bool attemptedUpload = false;
            if (!m_displayTexture.valid() || m_textureWidth != w || m_textureHeight != h) {
                uploaded = backend.updateImageTexture(0, w, h, m_stagingRgba8);
                attemptedUpload = true;
            } else if (dirty.valid()) {
                uploaded = backend.updateImageTextureRegion(
                    0, w, h, dirty.x0, dirty.y0, dirty.width, dirty.height, m_stagingRgba8);
                attemptedUpload = true;
            }

            if (attemptedUpload && !uploaded.valid()) {
                m_displayTexture = {};
                m_textureWidth = 0;
                m_textureHeight = 0;
                m_uploadedRevision = currentRev;
                m_failedUploadRevision = currentRev;
                m_lastTextureUploadTime = {};
                m_lastError =
                    "Failed to upload render image texture to GPU (try a lower resolution)";
                core::logError("Render", m_lastError);
                return;
            }

            m_displayTexture = uploaded;
            m_uploadedRevision = currentRev;
            m_failedUploadRevision = 0;
            m_textureWidth = w;
            m_textureHeight = h;
            m_lastTextureUploadTime = std::chrono::steady_clock::now();
        } else {
            m_displayTexture = {};
            m_uploadedRevision = currentRev;
            m_failedUploadRevision = 0;
            m_textureWidth = 0;
            m_textureHeight = 0;
            m_lastTextureUploadTime = {};
        }
    } catch (const std::bad_alloc&) {
        m_stagingRgba8.clear();
        m_stagingRgba8.shrink_to_fit();
        m_displayTexture = {};
        m_textureWidth = 0;
        m_textureHeight = 0;
        m_uploadedRevision = currentRev;
        m_failedUploadRevision = currentRev;
        m_lastTextureUploadTime = {};
        m_lastError = "Out of memory allocating UI preview buffer (try a lower resolution)";
        core::logError("Render", m_lastError);
    } catch (const std::exception& ex) {
        m_stagingRgba8.clear();
        m_stagingRgba8.shrink_to_fit();
        m_displayTexture = {};
        m_textureWidth = 0;
        m_textureHeight = 0;
        m_uploadedRevision = currentRev;
        m_failedUploadRevision = currentRev;
        m_lastTextureUploadTime = {};
        m_lastError = std::string("Failed to upload UI preview buffer: ") + ex.what();
        core::logError("Render", m_lastError);
    } catch (...) {
        m_stagingRgba8.clear();
        m_stagingRgba8.shrink_to_fit();
        m_displayTexture = {};
        m_textureWidth = 0;
        m_textureHeight = 0;
        m_uploadedRevision = currentRev;
        m_failedUploadRevision = currentRev;
        m_lastTextureUploadTime = {};
        m_lastError = "Unexpected error uploading UI preview buffer";
        core::logError("Render", m_lastError);
    }
}

std::string RenderPanel::statusSummary() const {
    if (m_startFailed && !m_lastError.empty()) {
        return "Render failed: " + m_lastError;
    }
    if (m_startFailed) {
        return "Render failed";
    }
    if (!m_engine) {
        return m_lastError.empty() ? "Render: Idle" : ("Render failed: " + m_lastError);
    }
    if (!isRendering() && !m_hasRenderConfig) {
        return m_lastError.empty() ? "Render: Idle" : ("Render failed: " + m_lastError);
    }

    const render::RenderProgress prog = m_engine->progress();
    const bool isPathTracer = selectedEngineId().starts_with("pathtracer_");
    const char* unitLabel = isPathTracer ? "passes" : "tiles";
    char buf[128]{};
    switch (prog.state) {
    case render::RenderState::Running: {
        if (prog.finalizing) {
            if (isPathTracer && m_hasRenderConfig && m_lastRenderConfig.enableDenoise) {
                return "Denoising...";
            }
            return "Finalizing...";
        }
        const float pct = std::clamp(prog.fraction(), 0.0f, 1.0f) * 100.0f;
        std::snprintf(buf, sizeof(buf), "Rendering: %.0f%% (%u/%u %s, %.1fs)", pct,
                      static_cast<unsigned>(prog.tilesCompleted),
                      static_cast<unsigned>(prog.tilesTotal), unitLabel, prog.elapsedMs / 1000.0);
        return buf;
    }
    case render::RenderState::Completed:
        std::snprintf(buf, sizeof(buf), "Rendered in %.2fs", prog.elapsedMs / 1000.0);
        return buf;
    case render::RenderState::Cancelled:
        return "Render cancelled";
    case render::RenderState::Failed:
        return prog.errorMessage.empty() ? "Render failed"
                                         : ("Render failed: " + prog.errorMessage);
    case render::RenderState::Idle:
    default:
        return m_lastError.empty() ? "Render: Idle" : ("Render failed: " + m_lastError);
    }
}

bool RenderPanel::drawSettingsWindow(scene::Scene& scene, const scene::Selection& selection,
                                     scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                                     bool* outRequestOpenHdri) {
    if (!m_settingsWindowOpen) {
        m_configuredSettingsWindowId = 0;
        m_pendingSettingsRaiseFrames = 0;
        return false;
    }

    const float uiScale = currentUiScale();
    const bool multiViewport = (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    const float initW = std::round(360.0f * uiScale);
    const float initH = std::round(560.0f * uiScale);
    if (multiViewport) {
        ImGuiWindowClass settingsWindowClass{};
        settingsWindowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
        settingsWindowClass.ViewportFlagsOverrideClear =
            ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_NoTaskBarIcon;
        ImGui::SetNextWindowClass(&settingsWindowClass);
        windowFlags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse;

        const ImGuiViewport* mainVp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(mainVp->Pos.x + (mainVp->Size.x - initW) * 0.5f,
                                       mainVp->Pos.y + (mainVp->Size.y - initH) * 0.5f),
                                ImGuiCond_FirstUseEver);
    }

    if (m_pendingSettingsRaiseFrames > 0) {
        ImGui::SetNextWindowFocus();
    }

    ImGui::SetNextWindowSize(ImVec2(initW, initH), ImGuiCond_FirstUseEver);
    const bool windowVisible = ImGui::Begin("Render Settings", &m_settingsWindowOpen, windowFlags);
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        m_anyPanelFocused = true;
    }

    const ImGuiViewport* vp = ImGui::GetWindowViewport();
    SDL_Window* settingsSdlWin = nullptr;
    if (multiViewport && vp != nullptr && vp != ImGui::GetMainViewport() &&
        vp->PlatformHandle != nullptr) {
        const auto windowId =
            static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(vp->PlatformHandle));
        if (windowId != 0) {
            settingsSdlWin = SDL_GetWindowFromID(windowId);
            if (settingsSdlWin != nullptr && windowId != m_configuredSettingsWindowId) {
                SDL_SetWindowMinimumSize(settingsSdlWin, kMinSettingsWindowWidth,
                                         kMinSettingsWindowHeight);
                m_configuredSettingsWindowId = windowId;
            }
        }
    }
    if (m_pendingSettingsRaiseFrames > 0) {
        restoreAndRaiseDetachedWindow(vp, settingsSdlWin, multiViewport);
        --m_pendingSettingsRaiseFrames;
    }

    if (!windowVisible) {
        ImGui::End();
        if (!m_settingsWindowOpen) {
            m_configuredSettingsWindowId = 0;
            m_pendingSettingsRaiseFrames = 0;
        }
        flushPendingUndo(scene, undoStack);
        return false;
    }

    bool mutated = false;
    const ImGuiStyle& style = ImGui::GetStyle();
    const float renderButtonHeight = std::round(34.0f * uiScale);
    const float footerHeight =
        style.ItemSpacing.y * 2.0f + renderButtonHeight + std::round(2.0f * uiScale);
    const float bodyHeight =
        std::max(std::round(100.0f * uiScale), ImGui::GetContentRegionAvail().y - footerHeight);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.10f, 0.11f, 0.13f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(std::round(10.0f * uiScale), std::round(8.0f * uiScale)));
    const bool bodyVisible =
        ImGui::BeginChild("##RenderSettingsDialogBody", ImVec2(0.0f, bodyHeight),
                          ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    if (bodyVisible) {
        mutated |=
            drawRenderSettingsContent(scene, selection, undoStack, true, false, outRequestOpenHdri);
    }
    ImGui::EndChild();

    ImGui::Spacing();

    ImGui::BeginDisabled(m_engines.empty());
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.50f, 0.86f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.58f, 0.94f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.14f, 0.42f, 0.76f, 1.0f));
    if (ImGui::Button("Render", ImVec2(-FLT_MIN, renderButtonHeight))) {
        flushPendingUndo(scene, undoStack);
        m_settingsWindowOpen = false;
        m_configuredSettingsWindowId = 0;
        m_pendingSettingsRaiseFrames = 0;
        startRender(scene, true);
        syncTextureIfNeeded(backend);
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::End();
    if (!m_settingsWindowOpen) {
        m_configuredSettingsWindowId = 0;
        m_pendingSettingsRaiseFrames = 0;
        flushPendingUndo(scene, undoStack);
    }
    return mutated;
}

bool RenderPanel::drawViewerContent(scene::Scene& scene, const scene::Selection& selection,
                                    scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                                    bool embeddedInViewport, bool& outRequestSavePng,
                                    bool& outRequestBackToLive, bool& outRequestPopOut,
                                    bool& outRequestDockInPlace, bool* outRequestOpenHdri) {
    outRequestSavePng = false;
    outRequestBackToLive = false;
    outRequestPopOut = false;
    outRequestDockInPlace = false;
    bool mutated = false;

    syncTextureIfNeeded(backend);
    refreshValidRenderImage();

    auto sampleDisplayProgress = [&](bool isRunningNow) -> render::RenderProgress {
        render::RenderProgress out{};
        if (m_startFailed) {
            out.state = render::RenderState::Failed;
            out.errorMessage = m_lastError;
        } else if (m_engine && (isRunningNow || m_hasRenderConfig)) {
            out = m_engine->progress();
        }
        return out;
    };

    const float uiScale = currentUiScale();
    const ImGuiStyle& style = ImGui::GetStyle();
    bool rendering = isRendering();
    render::RenderProgress prog = sampleDisplayProgress(rendering);

    ImGui::PushID(embeddedInViewport ? "EmbeddedRenderViewer" : "DetachedRenderViewer");

    // --- Top Control Toolbar ---
    if (embeddedInViewport) {
        // Consistent 2-state [ Live | Final ] switcher matching QuadViewport's Render Studio bar
        const float btnH = ImGui::GetFrameHeight();
        const float rounding = 3.0f * uiScale;
        const float liveW = std::round(48.0f * uiScale);
        const float finalW = std::round(50.0f * uiScale);
        const float segGap = std::round(2.0f * uiScale);

        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, rounding);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.19f, 0.24f, 0.95f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.23f, 0.28f, 0.36f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.14f, 0.17f, 0.22f, 1.0f));
        if (ImGui::Button("Live##FinalLiveTab", ImVec2(liveW, btnH))) {
            outRequestBackToLive = true;
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "Return to live interactive 3D Render Camera (Esc) — keeps this rendered image "
                "available");
        }

        ImGui::SameLine(0.0f, segGap);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.46f, 0.78f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.52f, 0.86f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.15f, 0.40f, 0.70f, 1.0f));
        ImGui::Button("Final##FinalActiveTab", ImVec2(finalW, btnH));
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "2D Final Render Viewer — scroll / pinch to zoom pixels safely without moving the "
                "3D camera");
        }
        ImGui::PopStyleVar();
        ImGui::SameLine(0.0f, std::round(8.0f * uiScale));
    } else {
        // Engine selector only appears in the detached Pop-Out window (docked mode uses the single
        // Engine dropdown at the top of Render Settings).
        float engineComboWidth = std::round(185.0f * uiScale);
        for (const auto& info : m_engines) {
            const float w = ImGui::CalcTextSize(info.displayName.c_str()).x +
                            ImGui::GetFrameHeight() + std::round(24.0f * uiScale);
            engineComboWidth = std::max(engineComboWidth, w);
        }
        ImGui::SetNextItemWidth(engineComboWidth);
        const std::string_view prevEngineId = selectedEngineId();
        drawEngineCombo(rendering);
        if (selectedEngineId() != prevEngineId) {
            flushPendingUndo(scene, undoStack);
            rendering = isRendering();
            prog = sampleDisplayProgress(rendering);
        }
        ImGui::SameLine();
    }

    const float actionBtnW = std::round((embeddedInViewport ? 96.0f : 88.0f) * uiScale);
    if (rendering) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.72f, 0.16f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.84f, 0.22f, 0.24f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.60f, 0.12f, 0.14f, 1.0f));
        if (ImGui::Button("Cancel", ImVec2(actionBtnW, 0.0f))) {
            cancelRender();
            rendering = isRendering();
            prog = sampleDisplayProgress(rendering);
        }
        ImGui::PopStyleColor(3);
    } else {
        // Single emerald-green primary action button matching Live view's Render button
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.11f, 0.64f, 0.36f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.15f, 0.74f, 0.43f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.09f, 0.54f, 0.30f, 1.0f));
        const char* renderBtnLabel = embeddedInViewport ? "Re-Render" : "Render";
        if (ImGui::Button(renderBtnLabel, ImVec2(actionBtnW, 0.0f))) {
            flushPendingUndo(scene, undoStack);
            startRender(scene, !embeddedInViewport);
            syncTextureIfNeeded(backend);
            refreshValidRenderImage();
            rendering = isRendering();
            prog = sampleDisplayProgress(rendering);
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip("Re-render full-resolution Final image with current settings (F9)");
        }
    }

    ImGui::SameLine();
    const bool canExport = hasExportableImage();
    ImGui::BeginDisabled(!canExport);
    const bool isPartialCancelled =
        canExport && !m_startFailed && (prog.state == render::RenderState::Cancelled);
    if (isPartialCancelled) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.44f, 0.12f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.78f, 0.52f, 0.16f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.56f, 0.36f, 0.10f, 1.0f));
    }
    if (ImGui::Button(isPartialCancelled ? "Save Partial PNG..." : "Save PNG...")) {
        outRequestSavePng = true;
    }
    if (isPartialCancelled) {
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Render was cancelled — exports the partial image rendered so far");
        }
    } else if (!canExport && rendering &&
               ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Wait for render to finish or cancel before exporting PNG");
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();

    if (drawAccentToggleButton("Fit", m_fitToWindow)) {
        m_fitToWindow = true;
        m_panOffset = glm::vec2{0.0f};
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Fit rendered image to window (or double-click image)");
    }
    ImGui::SameLine();
    if (drawAccentToggleButton("1:1", !m_fitToWindow && std::abs(m_zoom - 1.0f) < 0.005f)) {
        m_fitToWindow = false;
        m_zoom = 1.0f;
        m_panOffset = glm::vec2{0.0f};
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("1:1 true physical screen pixels (Retina / HiDPI aware)");
    }
    ImGui::SameLine();
    if (drawAccentToggleButton("200%", !m_fitToWindow && std::abs(m_zoom - 2.0f) < 0.005f)) {
        m_fitToWindow = false;
        m_zoom = 2.0f;
        m_panOffset = glm::vec2{0.0f};
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%.0f%%", m_zoom * 100.0f);

    // Right-aligned window mode & sidebar controls (use previous item's right edge so buttons
    // never overlap zoom text on narrow windows).
    const float leftEndX = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
    if (embeddedInViewport) {
        const char* popOutLabel = "Pop Out";
        const float popOutBtnW = ImGui::CalcTextSize(popOutLabel).x + style.FramePadding.x * 2.0f;
        const float popOutBtnX = ImGui::GetWindowContentRegionMax().x - popOutBtnW;
        if (popOutBtnX > leftEndX + std::round(12.0f * uiScale)) {
            ImGui::SameLine(popOutBtnX);
        } else {
            ImGui::SameLine();
        }
        if (ImGui::Button(popOutLabel)) {
            outRequestPopOut = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "Detach Render Output into its own OS window (e.g. for a second monitor)");
        }
    } else {
        const char* dockBtnLabel = "Dock In-Place";
        const char* settingsBtnLabel = "Settings";
        const float dockBtnW = ImGui::CalcTextSize(dockBtnLabel).x + style.FramePadding.x * 2.0f;
        const float settingsBtnW =
            ImGui::CalcTextSize(settingsBtnLabel).x + style.FramePadding.x * 2.0f;
        const float rightGroupW = dockBtnW + style.ItemSpacing.x + settingsBtnW;
        const float rightGroupX = ImGui::GetWindowContentRegionMax().x - rightGroupW;
        if (rightGroupX > leftEndX + std::round(12.0f * uiScale)) {
            ImGui::SameLine(rightGroupX);
        } else {
            ImGui::SameLine();
        }
        if (ImGui::Button(dockBtnLabel)) {
            outRequestDockInPlace = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Move Final Render viewer back into the main Render Studio viewport");
        }
        ImGui::SameLine();
        if (drawAccentToggleButton(settingsBtnLabel, m_showSettingsSidebar)) {
            m_showSettingsSidebar = !m_showSettingsSidebar;
            if (!m_showSettingsSidebar) {
                flushPendingUndo(scene, undoStack);
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Show / hide vertical Render Settings panel");
        }
    }

    ImGui::Separator();

    // --- Split Workspace: Full-Height Viewer (Left) + Optional Detached Settings Sidebar ---
    const ImVec2 bodyAvail = ImGui::GetContentRegionAvail();
    const float bodyW = std::max(1.0f, bodyAvail.x);
    const float bodyH = std::max(1.0f, bodyAvail.y);

    const float splitterW = std::round(kSplitterWidth * uiScale);
    const float minSidebarW = std::round(kMinSidebarWidth * uiScale);
    const float maxSidebarW = std::round(kMaxSidebarWidth * uiScale);
    const float minViewerW = std::round(kMinViewerWidth * uiScale);

    const bool showSidebar = !embeddedInViewport && m_showSettingsSidebar &&
                             (bodyW > minViewerW + minSidebarW + splitterW);
    float sidebarW = 0.0f;
    float viewerW = bodyW;
    if (showSidebar) {
        const float maxAllowedSidebar = std::min(maxSidebarW, bodyW - minViewerW - splitterW);
        sidebarW = std::clamp(m_settingsSidebarWidth, minSidebarW, maxAllowedSidebar);
        viewerW = std::max(1.0f, bodyW - sidebarW - splitterW);
    }

    // Left Column: Rendered Image Canvas + Telemetry Footer
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    constexpr ImGuiWindowFlags kViewerColFlags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    const bool viewerVisible =
        ImGui::BeginChild("##RenderViewerColumn", ImVec2(viewerW, bodyH), 0, kViewerColFlags);
    ImGui::PopStyleVar();

    if (viewerVisible) {
        const std::string& errorText = !m_lastError.empty() ? m_lastError : prog.errorMessage;
        const float progressBarH = ImGui::GetFrameHeight();
        const float textLineH = ImGui::GetTextLineHeightWithSpacing();
        float footerHeight = style.ItemSpacing.y * 2.0f + progressBarH + textLineH * 2.0f +
                             std::round(4.0f * uiScale);
        if (!errorText.empty() || !m_exportMessage.empty()) {
            footerHeight += textLineH;
        }
        const float canvasHeight =
            std::max(std::round(120.0f * uiScale), ImGui::GetContentRegionAvail().y - footerHeight);

        HoveredPixelInfo hoveredPixel{};

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.07f, 0.08f, 0.09f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        constexpr ImGuiWindowFlags kCanvasFlags =
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
        const bool canvasVisible = ImGui::BeginChild("##RenderCanvas", ImVec2(0.0f, canvasHeight),
                                                     ImGuiChildFlags_Borders, kCanvasFlags);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        if (canvasVisible) {
            const ImVec2 canvasMin = ImGui::GetCursorScreenPos();
            const ImVec2 canvasAvail = ImGui::GetContentRegionAvail();
            const float canvasW = std::max(1.0f, canvasAvail.x);
            const float canvasH = std::max(1.0f, canvasAvail.y);
            const ImVec2 canvasMax(canvasMin.x + canvasW, canvasMin.y + canvasH);
            const ImVec2 canvasCenter(canvasMin.x + canvasW * 0.5f, canvasMin.y + canvasH * 0.5f);

            if (!hasImage() || !m_displayTexture.valid() || m_textureWidth == 0 ||
                m_textureHeight == 0) {
                m_pendingPinchScale = 1.0f;
                const char* hint =
                    embeddedInViewport
                        ? "Click Render (F9) to start a Final Render, or < Live (Esc) for "
                          "interactive 3D"
                        : (ImGui::GetIO().ConfigMacOSXBehaviors
                               ? "Click Render (F9) or open Render Settings (Cmd+R)"
                               : "Click Render (F9) or open Render Settings (Ctrl+R)");
                const ImVec2 textSize = ImGui::CalcTextSize(hint);
                ImGui::SetCursorScreenPos(
                    ImVec2(canvasCenter.x - textSize.x * 0.5f, canvasCenter.y - textSize.y * 0.5f));
                ImGui::TextDisabled("%s", hint);
            } else {
                const ImGuiIO& io = ImGui::GetIO();
                float fbScale =
                    (io.DisplayFramebufferScale.x > 0.0f) ? io.DisplayFramebufferScale.x : 1.0f;
                if (m_renderWindow != nullptr) {
                    const float pixelDensity = SDL_GetWindowPixelDensity(m_renderWindow);
                    if (std::isfinite(pixelDensity) && pixelDensity > 0.0f) {
                        fbScale = pixelDensity;
                    }
                }

                const float imgW = static_cast<float>(m_textureWidth);
                const float imgH = static_cast<float>(m_textureHeight);
                const float canvasPadding = std::round(kCanvasPaddingPx * uiScale);
                const float minVisibleMargin = std::round(kMinVisibleImageMarginPx * uiScale);
                const float padW = std::max(1.0f, canvasW - canvasPadding);
                const float padH = std::max(1.0f, canvasH - canvasPadding);
                // Uniform aspect-ratio-locked scale expressed in TRUE physical pixel zoom
                // (1.0 = 1 rendered pixel per 1 physical Retina/HiDPI display pixel).
                const float fitScale =
                    std::clamp(std::min((padW * fbScale) / imgW, (padH * fbScale) / imgH),
                               kMinFitScale, kMaxZoom);

                if (m_fitToWindow) {
                    m_zoom = fitScale;
                    m_panOffset = glm::vec2{0.0f};
                } else {
                    m_zoom = std::clamp(m_zoom, std::min(kMinZoom, fitScale), kMaxZoom);
                }

                // Capture pointer events inside the canvas so Left/Middle drag pans the image.
                ImGui::InvisibleButton("##RenderCanvasInput", ImVec2(canvasW, canvasH),
                                       ImGuiButtonFlags_MouseButtonLeft |
                                           ImGuiButtonFlags_MouseButtonMiddle);
                const bool canvasHovered = ImGui::IsItemHovered();
                const bool canvasActive = ImGui::IsItemActive();

                if (canvasHovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    m_fitToWindow = true;
                    m_zoom = fitScale;
                    m_panOffset = glm::vec2{0.0f};
                }

                const bool hasWheel = canvasHovered && (std::abs(io.MouseWheel) > 1e-4f);
                const bool hasPinch =
                    canvasHovered && (std::abs(m_pendingPinchScale - 1.0f) > 1e-5f);
                if (hasWheel || hasPinch) {
                    const float prevZoom = m_fitToWindow ? fitScale : m_zoom;
                    float zoomFactor = 1.0f;
                    if (hasWheel) {
                        zoomFactor *= std::pow(kZoomStepBase, io.MouseWheel);
                    }
                    if (hasPinch) {
                        zoomFactor *= m_pendingPinchScale;
                    }
                    const float nextZoom =
                        std::clamp(prevZoom * zoomFactor, std::min(kMinZoom, fitScale), kMaxZoom);

                    const glm::vec2 prevPan = m_fitToWindow ? glm::vec2{0.0f} : m_panOffset;
                    const glm::vec2 cursorRel(io.MousePos.x - canvasCenter.x,
                                              io.MousePos.y - canvasCenter.y);
                    const float prevLogicalScale = prevZoom / fbScale;
                    const float nextLogicalScale = nextZoom / fbScale;
                    if (prevLogicalScale > 1e-5f) {
                        const glm::vec2 imageOffset = (cursorRel - prevPan) / prevLogicalScale;
                        m_panOffset = cursorRel - imageOffset * nextLogicalScale;
                    }

                    m_fitToWindow = false;
                    m_zoom = nextZoom;
                }
                m_pendingPinchScale = 1.0f;

                if (!m_fitToWindow && canvasActive &&
                    (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f) ||
                     ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f))) {
                    m_panOffset.x += io.MouseDelta.x;
                    m_panOffset.y += io.MouseDelta.y;
                }

                const float scale = (m_fitToWindow ? fitScale : m_zoom) / fbScale;
                const float drawW = imgW * scale;
                const float drawH = imgH * scale;

                if (!m_fitToWindow) {
                    const float maxPanX =
                        std::max(0.0f, (drawW + canvasW) * 0.5f - minVisibleMargin);
                    const float maxPanY =
                        std::max(0.0f, (drawH + canvasH) * 0.5f - minVisibleMargin);
                    m_panOffset.x = std::clamp(m_panOffset.x, -maxPanX, maxPanX);
                    m_panOffset.y = std::clamp(m_panOffset.y, -maxPanY, maxPanY);
                }

                const ImVec2 imageMin(canvasCenter.x + m_panOffset.x - drawW * 0.5f,
                                      canvasCenter.y + m_panOffset.y - drawH * 0.5f);
                const ImVec2 imageMax(imageMin.x + drawW, imageMin.y + drawH);

                ImDrawList* drawList = ImGui::GetWindowDrawList();
                drawList->PushClipRect(canvasMin, canvasMax, true);
                drawList->AddImage(m_displayTexture.textureId, imageMin, imageMax,
                                   ImVec2(m_displayTexture.uv0.x, m_displayTexture.uv0.y),
                                   ImVec2(m_displayTexture.uv1.x, m_displayTexture.uv1.y));
                drawList->AddRect(imageMin, imageMax,
                                  embeddedInViewport ? IM_COL32(76, 156, 246, 215)
                                                     : IM_COL32(90, 96, 108, 180),
                                  0.0f, 0, embeddedInViewport ? (1.5f * uiScale) : 1.0f);

                // Unmistakable top-right 2D Final Image pill so the user can tell at a glance
                // that clicks pan/zoom the finished 2D image instead of selecting 3D objects.
                if (embeddedInViewport) {
                    char badgeBuf[80]{};
                    if (rendering) {
                        std::snprintf(badgeBuf, sizeof(badgeBuf),
                                      "RENDERING FINAL  %ux%u  (Esc Cancel)",
                                      static_cast<unsigned>(m_textureWidth),
                                      static_cast<unsigned>(m_textureHeight));
                    } else {
                        std::snprintf(badgeBuf, sizeof(badgeBuf), "FINAL  %ux%u  (Esc -> Live)",
                                      static_cast<unsigned>(m_textureWidth),
                                      static_cast<unsigned>(m_textureHeight));
                    }
                    const ImVec2 badgeTextSz = ImGui::CalcTextSize(badgeBuf);
                    const float dotR = 3.0f * uiScale;
                    const float padL = std::round(8.0f * uiScale);
                    const float padR = std::round(8.0f * uiScale);
                    const float padY = std::round(3.0f * uiScale);
                    const float dotGap = std::round(6.0f * uiScale);
                    const float pillW = padL + dotR * 2.0f + dotGap + badgeTextSz.x + padR;
                    const float pillH = badgeTextSz.y + padY * 2.0f;
                    const float margin = std::round(8.0f * uiScale);
                    const ImVec2 pMax(canvasMax.x - margin, canvasMin.y + margin + pillH);
                    const ImVec2 pMin(pMax.x - pillW, canvasMin.y + margin);
                    if (pMin.x > canvasMin.x + margin) {
                        const ImU32 bgCol =
                            rendering ? IM_COL32(34, 24, 10, 210) : IM_COL32(12, 24, 42, 210);
                        const ImU32 borderCol =
                            rendering ? IM_COL32(246, 178, 56, 200) : IM_COL32(76, 156, 246, 200);
                        const ImU32 dotCol =
                            rendering ? IM_COL32(252, 192, 68, 250) : IM_COL32(96, 178, 255, 250);
                        drawList->AddRectFilled(pMin, pMax, bgCol, 4.0f * uiScale);
                        drawList->AddRect(pMin, pMax, borderCol, 4.0f * uiScale, 0, 1.0f * uiScale);
                        drawList->AddCircleFilled(
                            ImVec2(pMin.x + padL + dotR, (pMin.y + pMax.y) * 0.5f), dotR, dotCol,
                            12);
                        drawList->AddText(
                            ImVec2(pMin.x + padL + dotR * 2.0f + dotGap, pMin.y + padY),
                            IM_COL32(228, 240, 255, 248), badgeBuf);
                    }
                }

                if (canvasHovered && drawW > 0.0f && drawH > 0.0f) {
                    const ImVec2 mp = io.MousePos;
                    const bool insideImage = mp.x >= imageMin.x && mp.x < imageMax.x &&
                                             mp.y >= imageMin.y && mp.y < imageMax.y &&
                                             mp.x >= canvasMin.x && mp.x < canvasMax.x &&
                                             mp.y >= canvasMin.y && mp.y < canvasMax.y;
                    if (insideImage) {
                        const float u = (mp.x - imageMin.x) / drawW;
                        const float v = (mp.y - imageMin.y) / drawH;
                        const uint32_t px = std::min(
                            m_textureWidth - 1u, static_cast<uint32_t>(std::max(0.0f, u * imgW)));
                        const uint32_t py = std::min(
                            m_textureHeight - 1u, static_cast<uint32_t>(std::max(0.0f, v * imgH)));

                        if (const auto lin = m_framebuffer.sampleLinearPixel(px, py);
                            lin.has_value()) {
                            hoveredPixel.valid = true;
                            hoveredPixel.x = px;
                            hoveredPixel.y = py;
                            hoveredPixel.linear = *lin;

                            // Compute 8-bit sRGB directly from the same linear HDR sample using
                            // the render's exposure, ACES tone map, and IEC sRGB transfer curve.
                            const float safeExposure =
                                sanitizeExposure(m_lastRenderConfig.exposure);
                            glm::vec3 mapped = sanitizeLinearRgb(*lin) * safeExposure;
                            if (m_lastRenderConfig.acesToneMap) {
                                mapped = acesFilmic(mapped);
                            }
                            hoveredPixel.r = linearToSrgb8(mapped.r);
                            hoveredPixel.g = linearToSrgb8(mapped.g);
                            hoveredPixel.b = linearToSrgb8(mapped.b);

                            if (scale >= kPixelHighlightMinScale) {
                                const ImVec2 pMin(imageMin.x + static_cast<float>(px) * scale,
                                                  imageMin.y + static_cast<float>(py) * scale);
                                const ImVec2 pMax(pMin.x + scale, pMin.y + scale);
                                drawList->AddRect(pMin, pMax, IM_COL32(255, 220, 80, 220));
                            }
                        }
                    }
                }

                drawList->PopClipRect();
            }
        }
        ImGui::EndChild();

        const bool isPtEngine = selectedEngineId().starts_with("pathtracer_");
        drawTelemetryBar(prog, m_textureWidth, m_textureHeight, m_lastRenderConfig,
                         m_hasRenderConfig, isPtEngine, hoveredPixel, errorText, m_exportMessage,
                         m_exportMessageIsError);
    }
    ImGui::EndChild();

    // Draggable Vertical Splitter + Vertical Right Render Settings Sidebar (detached window only)
    if (showSidebar) {
        ImGui::SameLine(0.0f, 0.0f);

        const ImVec2 splitMin = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##RenderSidebarSplitter", ImVec2(splitterW, bodyH));
        const bool splitHovered = ImGui::IsItemHovered();
        const bool splitActive = ImGui::IsItemActive();
        if (splitHovered || splitActive) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
        if (splitActive && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            const float maxAllowedSidebar = std::min(maxSidebarW, bodyW - minViewerW - splitterW);
            m_settingsSidebarWidth =
                std::clamp(m_settingsSidebarWidth - ImGui::GetIO().MouseDelta.x, minSidebarW,
                           maxAllowedSidebar);
        }

        const ImU32 splitCol = splitActive    ? IM_COL32(242, 163, 61, 220)
                               : splitHovered ? IM_COL32(92, 148, 220, 190)
                                              : IM_COL32(56, 64, 76, 160);
        const float lineX = std::floor(splitMin.x + splitterW * 0.5f);
        ImGui::GetWindowDrawList()->AddLine(ImVec2(lineX, splitMin.y),
                                            ImVec2(lineX, splitMin.y + bodyH), splitCol,
                                            (splitHovered || splitActive) ? 2.0f : 1.0f);

        ImGui::SameLine(0.0f, 0.0f);

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.10f, 0.11f, 0.13f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                            ImVec2(std::round(10.0f * uiScale), std::round(8.0f * uiScale)));
        const bool sidebarVisible =
            ImGui::BeginChild("##RenderSettingsSidebarChild", ImVec2(sidebarW, bodyH),
                              ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        if (sidebarVisible) {
            mutated |= drawRenderSettingsContent(scene, selection, undoStack, false, true,
                                                 outRequestOpenHdri);
        }
        ImGui::EndChild();
    } else if (!embeddedInViewport && !m_settingsWindowOpen && !isDockedSettingsActive(this)) {
        flushPendingUndo(scene, undoStack);
    }

    ImGui::PopID();
    return mutated;
}

bool RenderPanel::drawEmbeddedViewer(scene::Scene& scene, const scene::Selection& selection,
                                     scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                                     bool& outRequestSavePng, bool& outRequestBackToLive,
                                     bool& outRequestPopOut) {
    beginFrameFocusTracking(this, m_anyPanelFocused);
    frameTracker().embeddedViewerDrawn = true;

    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        m_anyPanelFocused = true;
    }
    m_renderWindow = sdlWindowFromImGuiViewport(ImGui::GetWindowViewport());

    bool embeddedSavePng = false;
    bool dummyDockInPlace = false;
    const bool mutated =
        drawViewerContent(scene, selection, undoStack, backend,
                          /*embeddedInViewport=*/true, embeddedSavePng, outRequestBackToLive,
                          outRequestPopOut, dummyDockInPlace, nullptr);
    if (!frameTracker().detachedViewerDrawn) {
        outRequestSavePng = embeddedSavePng;
    } else if (embeddedSavePng) {
        outRequestSavePng = true;
    }
    return mutated;
}

bool RenderPanel::drawDockedSettings(scene::Scene& scene, const scene::Selection& selection,
                                     scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                                     uint32_t targetDockId, bool focusThisFrame,
                                     bool& outRequestStartFinal, bool* outRequestOpenHdri) {
    (void)backend;
    outRequestStartFinal = false;

    beginFrameFocusTracking(this, m_anyPanelFocused);
    frameTracker().dockedSettingsDrawn = true;
    refreshValidRenderImage();

    if (targetDockId != 0u) {
        ImGui::SetNextWindowDockID(static_cast<ImGuiID>(targetDockId), ImGuiCond_FirstUseEver);
    }
    if (focusThisFrame) {
        ImGui::SetNextWindowFocus();
    }

    constexpr ImGuiWindowFlags kDockedFlags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    // Use a dedicated stable ImGui ID (`###StudioRenderSettings`) distinct from the legacy floating
    // "Render Settings" popup so existing imgui.ini layouts dock it cleanly as a tab next to
    // Inspector instead of inheriting an old floating window position.
    const bool visible =
        ImGui::Begin("Render Settings###StudioRenderSettings", nullptr, kDockedFlags);
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        m_anyPanelFocused = true;
    }
    if (!visible) {
        flushPendingUndo(scene, undoStack);
        ImGui::End();
        return false;
    }

    frameTracker().lastDockedSettingsVisibleFrame = ImGui::GetFrameCount();

    const float uiScale = currentUiScale();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.10f, 0.11f, 0.13f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(std::round(10.0f * uiScale), std::round(8.0f * uiScale)));
    const bool bodyVisible =
        ImGui::BeginChild("##DockedRenderSettingsBody", ImVec2(0.0f, 0.0f),
                          ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    bool mutated = false;
    if (bodyVisible) {
        mutated |= drawRenderSettingsContent(scene, selection, undoStack,
                                             /*includeEngineSelector=*/true,
                                             /*showHeaderTitle=*/false, outRequestOpenHdri);
    }
    ImGui::EndChild();

    ImGui::End();
    return mutated;
}

bool RenderPanel::draw(scene::Scene& scene, const scene::Selection& selection,
                       scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                       bool& outRequestSavePng, bool* outRequestOpenHdri) {
    beginFrameFocusTracking(this, m_anyPanelFocused);
    if (!frameTracker().embeddedViewerDrawn) {
        outRequestSavePng = false;
    }
    if (outRequestOpenHdri != nullptr && !frameTracker().dockedSettingsDrawn) {
        *outRequestOpenHdri = false;
    }
    bool mutated = false;

    refreshValidRenderImage();

    // Keep the legacy standalone Render Settings window only if explicitly opened.
    if (m_settingsWindowOpen) {
        mutated |= drawSettingsWindow(scene, selection, undoStack, backend, outRequestOpenHdri);
    } else {
        m_configuredSettingsWindowId = 0;
        m_pendingSettingsRaiseFrames = 0;
    }

    if (!m_detachedWindow || !m_open) {
        m_pendingPinchScale = 1.0f;
        m_configuredWindowId = 0;
        m_pendingRaiseFrames = 0;
        if (!frameTracker().embeddedViewerDrawn) {
            m_renderWindow = nullptr;
        }
        if (!m_settingsWindowOpen && !isDockedSettingsActive(this)) {
            flushPendingUndo(scene, undoStack);
        }
        return mutated;
    }

    const float uiScale = currentUiScale();

    // Force detached Render Output to live in its own real native OS window (never trapped inside
    // the main editor viewport), with a genuine OS title bar (native traffic lights / resize /
    // multi-monitor drag) and no duplicate ImGui title bar underneath.
    const bool multiViewport = (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    if (multiViewport) {
        ImGuiWindowClass renderWindowClass{};
        renderWindowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
        renderWindowClass.ViewportFlagsOverrideClear =
            ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_NoTaskBarIcon;
        ImGui::SetNextWindowClass(&renderWindowClass);
        windowFlags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse;

        const ImGuiViewport* mainVp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(mainVp->Pos.x + std::round(70.0f * uiScale),
                                       mainVp->Pos.y + std::round(55.0f * uiScale)),
                                ImGuiCond_FirstUseEver);
    }

    if (m_pendingRaiseFrames > 0) {
        ImGui::SetNextWindowFocus();
    }

    ImGui::SetNextWindowSize(ImVec2(std::round(1180.0f * uiScale), std::round(740.0f * uiScale)),
                             ImGuiCond_FirstUseEver);
    const bool windowVisible = ImGui::Begin("Render Output", &m_open, windowFlags);
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        m_anyPanelFocused = true;
    }

    // Capture the hosting SDL_Window* for per-window HiDPI density and native PNG dialog parenting,
    // enforce OS-level minimum size, and restore/raise across multi-viewport transition frames.
    const ImGuiViewport* vp = ImGui::GetWindowViewport();
    const SDL_WindowID windowId =
        (vp != nullptr && vp->PlatformHandle != nullptr)
            ? static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(vp->PlatformHandle))
            : 0;
    m_renderWindow = (m_open && windowId != 0) ? SDL_GetWindowFromID(windowId) : nullptr;

    const bool isDetachedViewport = multiViewport && vp != nullptr &&
                                    vp != ImGui::GetMainViewport() && m_renderWindow != nullptr;
    if (isDetachedViewport && windowId != m_configuredWindowId) {
        SDL_SetWindowMinimumSize(m_renderWindow, kMinRenderWindowWidth, kMinRenderWindowHeight);
        m_configuredWindowId = windowId;
    }
    if (m_pendingRaiseFrames > 0) {
        restoreAndRaiseDetachedWindow(vp, m_renderWindow, multiViewport);
        --m_pendingRaiseFrames;
    }

    if (!windowVisible) {
        ImGui::End();
        if (!m_open) {
            m_detachedWindow = false;
            m_configuredWindowId = 0;
            m_pendingRaiseFrames = 0;
            if (!frameTracker().embeddedViewerDrawn) {
                m_renderWindow = nullptr;
            }
        }
        if (!m_settingsWindowOpen && !isDockedSettingsActive(this)) {
            flushPendingUndo(scene, undoStack);
        }
        return mutated;
    }

    frameTracker().detachedViewerDrawn = true;
    bool detachedSavePng = false;
    bool dummyBackToLive = false;
    bool dummyPopOut = false;
    bool requestDockInPlace = false;
    mutated |= drawViewerContent(scene, selection, undoStack, backend, /*embeddedInViewport=*/false,
                                 detachedSavePng, dummyBackToLive, dummyPopOut, requestDockInPlace,
                                 outRequestOpenHdri);
    if (!frameTracker().embeddedViewerDrawn) {
        outRequestSavePng = detachedSavePng;
    } else if (detachedSavePng) {
        outRequestSavePng = true;
    }

    ImGui::End();

    if (requestDockInPlace) {
        setDetached(false);
    }

    if (!m_open) {
        m_detachedWindow = false;
        m_configuredWindowId = 0;
        m_pendingRaiseFrames = 0;
        if (!frameTracker().embeddedViewerDrawn) {
            m_renderWindow = nullptr;
        }
        if (!m_settingsWindowOpen && !isDockedSettingsActive(this)) {
            flushPendingUndo(scene, undoStack);
        }
    }
    return mutated;
}

} // namespace rs::editor
