#include "editor/render_panel.hpp"

#include "core/log.hpp"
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
#include <filesystem>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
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

[[nodiscard]] const char* samplePatternName(scene::SamplePattern pattern) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom:
        return "R2 Quasi-Random";
    case scene::SamplePattern::Stratified:
        return "Stratified Jittered";
    case scene::SamplePattern::UniformGrid:
        return "Uniform Grid (MSAA)";
    case scene::SamplePattern::Random:
        return "Random Monte Carlo";
    }
    return "R2 Quasi-Random";
}

[[nodiscard]] const char* reconstructionFilterName(scene::ReconstructionFilter filter) noexcept {
    switch (filter) {
    case scene::ReconstructionFilter::Mitchell:
        return "Mitchell-Netravali";
    case scene::ReconstructionFilter::BlackmanHarris:
        return "Blackman-Harris";
    case scene::ReconstructionFilter::Gaussian:
        return "Gaussian";
    case scene::ReconstructionFilter::Tent:
        return "Tent";
    case scene::ReconstructionFilter::Box:
        return "Box";
    }
    return "Mitchell-Netravali";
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

bool beginPropertyTable(const char* id, float labelWidth = kPropertyLabelWidth) {
    constexpr ImGuiTableFlags kFlags =
        ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoBordersInBody;
    if (!ImGui::BeginTable(id, 2, kFlags)) {
        return false;
    }
    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, labelWidth);
    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

void propertyRow(const char* label, const char* tooltip = nullptr) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (tooltip != nullptr && ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", tooltip);
    }
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-FLT_MIN);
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
    char progressText[128]{};
    const float fraction = std::clamp(prog.fraction(), 0.0f, 1.0f);
    switch (prog.state) {
    case render::RenderState::Running:
        if (prog.finalizing) {
            std::snprintf(progressText, sizeof(progressText), "Finalizing seams...");
        } else {
            std::snprintf(progressText, sizeof(progressText), "Rendering: %.0f%% (%u/%u tiles)",
                          fraction * 100.0f, static_cast<unsigned>(prog.tilesCompleted),
                          static_cast<unsigned>(prog.tilesTotal));
        }
        break;
    case render::RenderState::Completed:
        std::snprintf(progressText, sizeof(progressText), "Completed in %.2f s",
                      prog.elapsedMs / 1000.0);
        break;
    case render::RenderState::Cancelled:
        std::snprintf(progressText, sizeof(progressText), "Cancelled (%.0f%%, %u/%u tiles)",
                      fraction * 100.0f, static_cast<unsigned>(prog.tilesCompleted),
                      static_cast<unsigned>(prog.tilesTotal));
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
            std::snprintf(sppBuf, sizeof(sppBuf), "%.0f / %u spp (Progressive%s)", avg,
                          static_cast<unsigned>(frozenConfig.samplesPerPixel),
                          frozenConfig.enableDenoise ? ", Denoised" : "");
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

void RenderPanel::resetPendingEdit() noexcept {
    m_pendingUndoSnapshot.reset();
    m_pendingUndoLabel.clear();
}

void RenderPanel::flushPendingUndo(const scene::Scene& currentScene, scene::UndoStack& undoStack) {
    if (m_pendingUndoSnapshot.has_value()) {
        if (*m_pendingUndoSnapshot != currentScene) {
            undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
        }
        resetPendingEdit();
    }
}

template <typename RestorePrevFn>
void RenderPanel::trackLazyOptionUndo(scene::Scene& scene, bool editedThisFrame,
                                      scene::UndoStack& undoStack, const char* label,
                                      RestorePrevFn&& restorePrevFn) {
    const char* safeLabel = (label != nullptr) ? label : "Edit Render Settings";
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
        if (m_pendingUndoSnapshot.has_value()) {
            const scene::Scene preScene = capturePreEditScene();
            if (*m_pendingUndoSnapshot != preScene) {
                undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
            }
            m_pendingUndoSnapshot = preScene;
        } else {
            m_pendingUndoSnapshot = capturePreEditScene();
        }
        m_pendingUndoLabel = safeLabel;
    } else if (editedThisFrame && !m_pendingUndoSnapshot.has_value()) {
        m_pendingUndoSnapshot = capturePreEditScene();
        m_pendingUndoLabel = safeLabel;
    }

    if (deactivatedAfterEdit) {
        if (m_pendingUndoSnapshot.has_value()) {
            if (*m_pendingUndoSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_pendingUndoSnapshot), m_pendingUndoLabel);
            }
            resetPendingEdit();
        } else if (editedThisFrame) {
            undoStack.pushUndoState(capturePreEditScene(), safeLabel);
        }
    } else if (deactivated) {
        resetPendingEdit();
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
    ImGui::PushID(includeEngineSelector ? "RenderSettingsWindow" : "RenderSettingsSidebar");

    auto applyResolution = [&](uint32_t newW, uint32_t newH, const char* undoLabel) {
        if (rs.width != newW || rs.height != newH) {
            flushPendingUndo(scene, undoStack);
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
        const uint32_t newW = static_cast<uint32_t>(std::clamp(std::lround(curW * effectiveFactor),
                                                               static_cast<long>(kMinRenderDim),
                                                               static_cast<long>(kMaxRenderDim)));
        const uint32_t newH = static_cast<uint32_t>(std::clamp(std::lround(curH * effectiveFactor),
                                                               static_cast<long>(kMinRenderDim),
                                                               static_cast<long>(kMaxRenderDim)));
        applyResolution(newW, newH, undoLabel);
    };

    if (showHeaderTitle) {
        ImGui::TextUnformatted("Render Settings");
        ImGui::Separator();
    }

    if (includeEngineSelector) {
        if (ImGui::CollapsingHeader("Engine", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SetNextItemWidth(-FLT_MIN);
            drawEngineCombo(isRendering());
            ImGui::Spacing();
        }
    }

    // --- 1. Output & Resolution ---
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
        if (rightX > ImGui::GetCursorPosX() + 6.0f) {
            ImGui::SameLine(rightX);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", mpBuf);
        }

        if (beginPropertyTable("##ResProps")) {
            propertyRow("Width");
            {
                const uint32_t prevW = rs.width;
                const uint32_t prevH = rs.height;
                int width = static_cast<int>(rs.width);
                const bool edited =
                    ImGui::DragInt("##Width", &width, 8.0f, kMinRenderDim, kMaxRenderDim);
                if (edited) {
                    const bool justActivated = ImGui::IsItemActivated();
                    const uint32_t refW = (!justActivated && m_pendingUndoSnapshot.has_value())
                                              ? m_pendingUndoSnapshot->renderSettings().width
                                              : prevW;
                    const uint32_t refH = (!justActivated && m_pendingUndoSnapshot.has_value())
                                              ? m_pendingUndoSnapshot->renderSettings().height
                                              : prevH;
                    const double aspect =
                        (refW > 0u && refH > 0u)
                            ? (static_cast<double>(refW) / static_cast<double>(refH))
                            : (16.0 / 9.0);
                    rs.width =
                        static_cast<uint32_t>(std::clamp(width, kMinRenderDim, kMaxRenderDim));
                    if (m_lockAspect) {
                        rs.height = static_cast<uint32_t>(std::clamp(
                            std::lround(static_cast<double>(rs.width) / aspect),
                            static_cast<long>(kMinRenderDim), static_cast<long>(kMaxRenderDim)));
                    }
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Render Width",
                                    [prevW, prevH](scene::Scene& snap) {
                                        snap.renderSettings().width = prevW;
                                        snap.renderSettings().height = prevH;
                                    });
            }

            propertyRow("Height");
            {
                const uint32_t prevW = rs.width;
                const uint32_t prevH = rs.height;
                int height = static_cast<int>(rs.height);
                const bool edited =
                    ImGui::DragInt("##Height", &height, 8.0f, kMinRenderDim, kMaxRenderDim);
                if (edited) {
                    const bool justActivated = ImGui::IsItemActivated();
                    const uint32_t refW = (!justActivated && m_pendingUndoSnapshot.has_value())
                                              ? m_pendingUndoSnapshot->renderSettings().width
                                              : prevW;
                    const uint32_t refH = (!justActivated && m_pendingUndoSnapshot.has_value())
                                              ? m_pendingUndoSnapshot->renderSettings().height
                                              : prevH;
                    const double aspect =
                        (refW > 0u && refH > 0u)
                            ? (static_cast<double>(refW) / static_cast<double>(refH))
                            : (16.0 / 9.0);
                    rs.height =
                        static_cast<uint32_t>(std::clamp(height, kMinRenderDim, kMaxRenderDim));
                    if (m_lockAspect) {
                        rs.width = static_cast<uint32_t>(std::clamp(
                            std::lround(static_cast<double>(rs.height) * aspect),
                            static_cast<long>(kMinRenderDim), static_cast<long>(kMaxRenderDim)));
                    }
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Render Height",
                                    [prevW, prevH](scene::Scene& snap) {
                                        snap.renderSettings().width = prevW;
                                        snap.renderSettings().height = prevH;
                                    });
            }

            propertyRow("Lock Aspect");
            ImGui::Checkbox("##LockAspect", &m_lockAspect);
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%.3f", static_cast<double>(rs.aspectRatio()));

            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // --- 2. Sampling & Anti-Aliasing ---
    if (ImGui::CollapsingHeader("Sampling & Anti-Aliasing")) {
        if (beginPropertyTable("##SamplingProps")) {
            enum class AaMode { Off, Fixed, Adaptive };
            const AaMode currentMode =
                (rs.samplesPerPixel <= 1u && !rs.enableDof)
                    ? AaMode::Off
                    : (rs.adaptiveSampling ? AaMode::Adaptive : AaMode::Fixed);
            auto aaModeLabel = [](AaMode mode) -> const char* {
                switch (mode) {
                case AaMode::Off:
                    return "Off (1 spp)";
                case AaMode::Fixed:
                    return "Fixed";
                case AaMode::Adaptive:
                    return "Adaptive";
                }
                return "Adaptive";
            };

            propertyRow("AA Mode",
                        "Off: 1 center ray/px (fastest). Fixed: every pixel shoots all N samples. "
                        "Adaptive: stops early on smooth pixels.");
            if (ImGui::BeginCombo("##AaMode", aaModeLabel(currentMode))) {
                constexpr std::array<AaMode, 3> kModes = {AaMode::Off, AaMode::Fixed,
                                                          AaMode::Adaptive};
                for (const AaMode mode : kModes) {
                    const bool selected = (mode == currentMode);
                    if (ImGui::Selectable(aaModeLabel(mode), selected) && mode != currentMode) {
                        flushPendingUndo(scene, undoStack);
                        undoStack.pushUndoState(scene, "Change Anti-Aliasing Mode");
                        if (mode == AaMode::Off) {
                            rs.samplesPerPixel = 1u;
                            rs.adaptiveSampling = false;
                            rs.showSampleHeatmap = false;
                        } else if (mode == AaMode::Fixed) {
                            if (rs.samplesPerPixel <= 1u) {
                                rs.samplesPerPixel = 16u;
                            }
                            rs.adaptiveSampling = false;
                            rs.showSampleHeatmap = false;
                        } else {
                            if (rs.samplesPerPixel < 2u) {
                                rs.samplesPerPixel = 16u;
                            }
                            rs.adaptiveSampling = true;
                            if (rs.minAdaptiveSamples > rs.samplesPerPixel) {
                                rs.minAdaptiveSamples = rs.samplesPerPixel;
                            }
                        }
                        mutated = true;
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }

            if (currentMode != AaMode::Off) {
                propertyRow(rs.adaptiveSampling ? "Max Samples" : "Samples / px",
                            rs.adaptiveSampling
                                ? "Upper bound on samples/px for noisy edges; smooth regions stop "
                                  "early at Min SPP"
                                : "Fixed number of samples traced for EVERY pixel in the image");
                {
                    const uint32_t prevSpp = rs.samplesPerPixel;
                    const uint32_t prevMinSpp = rs.minAdaptiveSamples;
                    int spp = static_cast<int>(rs.samplesPerPixel);
                    const int minAllowedSpp = rs.adaptiveSampling ? 2 : 1;
                    const bool edited = ImGui::DragInt("##Spp", &spp, 1.0f, minAllowedSpp, 1024);
                    if (edited) {
                        rs.samplesPerPixel =
                            static_cast<uint32_t>(std::clamp(spp, minAllowedSpp, 1024));
                        if (rs.samplesPerPixel >= 2u &&
                            rs.minAdaptiveSamples > rs.samplesPerPixel) {
                            rs.minAdaptiveSamples = rs.samplesPerPixel;
                        }
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Samples Per Pixel",
                                        [prevSpp, prevMinSpp](scene::Scene& snap) {
                                            snap.renderSettings().samplesPerPixel = prevSpp;
                                            snap.renderSettings().minAdaptiveSamples = prevMinSpp;
                                        });
                }

                propertyRow("Pattern");
                {
                    constexpr std::array<scene::SamplePattern, 4> kPatterns = {
                        scene::SamplePattern::R2QuasiRandom,
                        scene::SamplePattern::Stratified,
                        scene::SamplePattern::UniformGrid,
                        scene::SamplePattern::Random,
                    };
                    if (ImGui::BeginCombo("##SamplePattern", samplePatternName(rs.samplePattern))) {
                        for (const auto pattern : kPatterns) {
                            const bool selected = (pattern == rs.samplePattern);
                            if (ImGui::Selectable(samplePatternName(pattern), selected)) {
                                if (pattern != rs.samplePattern) {
                                    flushPendingUndo(scene, undoStack);
                                    undoStack.pushUndoState(scene, "Change Sample Pattern");
                                    rs.samplePattern = pattern;
                                    mutated = true;
                                }
                            }
                            if (selected) {
                                ImGui::SetItemDefaultFocus();
                            }
                        }
                        ImGui::EndCombo();
                    }
                }

                propertyRow("Filter");
                {
                    constexpr std::array<scene::ReconstructionFilter, 5> kFilters = {
                        scene::ReconstructionFilter::Mitchell,
                        scene::ReconstructionFilter::BlackmanHarris,
                        scene::ReconstructionFilter::Gaussian,
                        scene::ReconstructionFilter::Tent,
                        scene::ReconstructionFilter::Box,
                    };
                    if (ImGui::BeginCombo("##Filter",
                                          reconstructionFilterName(rs.reconstructionFilter))) {
                        for (const auto filter : kFilters) {
                            const bool selected = (filter == rs.reconstructionFilter);
                            if (ImGui::Selectable(reconstructionFilterName(filter), selected)) {
                                if (filter != rs.reconstructionFilter) {
                                    flushPendingUndo(scene, undoStack);
                                    undoStack.pushUndoState(scene, "Change Reconstruction Filter");
                                    rs.reconstructionFilter = filter;
                                    if (filter == scene::ReconstructionFilter::Mitchell &&
                                        rs.filterRadius < 1.0f) {
                                        rs.filterRadius = 1.0f;
                                    }
                                    mutated = true;
                                }
                            }
                            if (selected) {
                                ImGui::SetItemDefaultFocus();
                            }
                        }
                        ImGui::EndCombo();
                    }
                }

                const float minFilterR =
                    (rs.reconstructionFilter == scene::ReconstructionFilter::Mitchell) ? 1.0f
                                                                                       : 0.5f;
                propertyRow("Filter Radius");
                ImGui::BeginDisabled(rs.reconstructionFilter == scene::ReconstructionFilter::Box);
                {
                    const float prevRadius = rs.filterRadius;
                    const bool edited = ImGui::DragFloat("##FilterRadius", &rs.filterRadius, 0.05f,
                                                         minFilterR, 3.0f, "%.2f");
                    if (edited) {
                        rs.filterRadius = std::clamp(rs.filterRadius, minFilterR, 3.0f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Filter Radius",
                                        [prevRadius](scene::Scene& snap) {
                                            snap.renderSettings().filterRadius = prevRadius;
                                        });
                }
                ImGui::EndDisabled();

                if (rs.adaptiveSampling) {
                    propertyRow("Min SPP");
                    const int maxMinSpp = std::max(2, static_cast<int>(rs.samplesPerPixel));
                    ImGui::BeginDisabled(rs.samplesPerPixel < 2u);
                    {
                        const uint32_t prevMinSpp = rs.minAdaptiveSamples;
                        int minSpp =
                            std::clamp(static_cast<int>(rs.minAdaptiveSamples), 2, maxMinSpp);
                        const bool edited = ImGui::DragInt("##MinSpp", &minSpp, 1.0f, 2, maxMinSpp);
                        if (edited) {
                            rs.minAdaptiveSamples =
                                static_cast<uint32_t>(std::clamp(minSpp, 2, maxMinSpp));
                            mutated = true;
                        }
                        trackLazyOptionUndo(scene, edited, undoStack, "Edit Adaptive Min SPP",
                                            [prevMinSpp](scene::Scene& snap) {
                                                snap.renderSettings().minAdaptiveSamples =
                                                    prevMinSpp;
                                            });
                    }
                    ImGui::EndDisabled();

                    propertyRow("Noise Thresh.");
                    {
                        const float prevThresh = rs.adaptiveThreshold;
                        const bool edited = ImGui::DragFloat("##NoiseThresh", &rs.adaptiveThreshold,
                                                             0.0005f, 0.001f, 0.2f, "%.4f");
                        if (edited) {
                            rs.adaptiveThreshold = std::clamp(rs.adaptiveThreshold, 0.001f, 0.2f);
                            mutated = true;
                        }
                        trackLazyOptionUndo(
                            scene, edited, undoStack, "Edit Adaptive Noise Threshold",
                            [prevThresh](scene::Scene& snap) {
                                snap.renderSettings().adaptiveThreshold = prevThresh;
                            });
                    }

                    propertyRow(
                        "Sample Heatmap",
                        "Visualize per-pixel adaptive sample density (blue = low, red = max)");
                    {
                        bool heatmap = rs.showSampleHeatmap;
                        if (ImGui::Checkbox("##Heatmap", &heatmap)) {
                            flushPendingUndo(scene, undoStack);
                            undoStack.pushUndoState(scene, heatmap ? "Enable Sample Heatmap"
                                                                   : "Disable Sample Heatmap");
                            rs.showSampleHeatmap = heatmap;
                            mutated = true;
                        }
                    }
                }
            }

            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // --- 3. Path Tracer (Monte Carlo GI) ---
    const std::string_view activeEngineId = selectedEngineId();
    const bool isPathTracer = activeEngineId.starts_with("pathtracer_");
    {
        ImGuiStorage* storage = ImGui::GetStateStorage();
        const ImGuiID lastPtKey = ImGui::GetID("##LastWasPathTracer");
        const int prevPtState = storage->GetInt(lastPtKey, -1);
        const int curPtState = isPathTracer ? 1 : 0;
        if (prevPtState != curPtState) {
            ImGui::SetNextItemOpen(isPathTracer, ImGuiCond_Always);
            storage->SetInt(lastPtKey, curPtState);
        }
    }
    const ImGuiTreeNodeFlags ptFlags =
        isPathTracer ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None;
    if (ImGui::CollapsingHeader("Path Tracer (Monte Carlo GI)", ptFlags)) {
        if (!isPathTracer) {
            ImGui::TextDisabled("Select a Path Tracer engine to use Monte Carlo GI.");
        }

        const float ptLabelW = std::min(156.0f, ImGui::GetContentRegionAvail().x * 0.56f);
        if (beginPropertyTable("##PathTracerProps", ptLabelW)) {
            propertyRow("Samples / px",
                        "Monte Carlo path samples per pixel (higher = cleaner GI & reflections; "
                        "64-256 recommended for final renders)");
            {
                const uint32_t prevSpp = rs.samplesPerPixel;
                const uint32_t prevMinSpp = rs.minAdaptiveSamples;
                int spp = static_cast<int>(rs.samplesPerPixel);
                const bool edited = ImGui::DragInt("##PtSpp", &spp, 2.0f, 1, 4096);
                if (edited) {
                    rs.samplesPerPixel = static_cast<uint32_t>(std::clamp(spp, 1, 4096));
                    if (rs.minAdaptiveSamples > rs.samplesPerPixel) {
                        rs.minAdaptiveSamples = rs.samplesPerPixel;
                    }
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Path Tracer Samples",
                                    [prevSpp, prevMinSpp](scene::Scene& snap) {
                                        snap.renderSettings().samplesPerPixel = prevSpp;
                                        snap.renderSettings().minAdaptiveSamples = prevMinSpp;
                                    });
            }

            propertyRow("Quality Presets", "Quick sample counts for Monte Carlo Path Tracing");
            {
                constexpr std::array<uint32_t, 5> kPtPresets = {16u, 64u, 128u, 256u, 512u};
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(3.0f, 2.0f));
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 2.0f));
                for (size_t pi = 0; pi < kPtPresets.size(); ++pi) {
                    if (pi > 0u) {
                        ImGui::SameLine();
                    }
                    const uint32_t presetSpp = kPtPresets[pi];
                    const bool active = (rs.samplesPerPixel == presetSpp);
                    if (active) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.46f, 0.84f, 1.0f));
                    }
                    char pLabel[24]{};
                    std::snprintf(pLabel, sizeof(pLabel), "%u##PtPreset%u",
                                  static_cast<unsigned>(presetSpp),
                                  static_cast<unsigned>(presetSpp));
                    if (ImGui::Button(pLabel)) {
                        if (rs.samplesPerPixel != presetSpp) {
                            flushPendingUndo(scene, undoStack);
                            undoStack.pushUndoState(scene, "Set Path Tracer Samples");
                            rs.samplesPerPixel = presetSpp;
                            if (rs.minAdaptiveSamples > rs.samplesPerPixel) {
                                rs.minAdaptiveSamples = rs.samplesPerPixel;
                            }
                            mutated = true;
                        }
                    }
                    if (active) {
                        ImGui::PopStyleColor();
                    }
                }
                ImGui::PopStyleVar(2);
            }

            propertyRow("Denoise",
                        "3x3 firefly despeckler + multi-scale edge-preserving A-Trous bilateral "
                        "denoiser applied on render completion");
            {
                bool denoise = rs.enableDenoise;
                if (ImGui::Checkbox("##PtDenoise", &denoise)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, denoise ? "Enable Edge-Preserving Denoise"
                                                           : "Disable Edge-Preserving Denoise");
                    rs.enableDenoise = denoise;
                    mutated = true;
                }
            }

            if (rs.enableDenoise) {
                propertyRow("Denoise Strength",
                            "Edge-stopping sensitivity (0.5x = subtle/crisp, 1.0x = balanced, "
                            "2.0x = smoother)");
                {
                    const float prevStrength = rs.denoiseStrength;
                    float strength = std::clamp(rs.denoiseStrength, 0.25f, 2.5f);
                    const bool edited =
                        ImGui::SliderFloat("##PtDenoiseStrength", &strength, 0.25f, 2.5f, "%.2fx");
                    if (edited) {
                        rs.denoiseStrength = std::clamp(strength, 0.25f, 2.5f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Denoise Strength",
                                        [prevStrength](scene::Scene& snap) {
                                            snap.renderSettings().denoiseStrength = prevStrength;
                                        });
                }

                propertyRow("Denoise Passes",
                            "Number of multi-scale A-Trous bilateral filter iterations (1-5)");
                {
                    const uint32_t prevPasses = rs.denoisePasses;
                    int passes = std::clamp(static_cast<int>(rs.denoisePasses), 1, 5);
                    const bool edited = ImGui::SliderInt("##PtDenoisePasses", &passes, 1, 5);
                    if (edited) {
                        rs.denoisePasses = static_cast<uint32_t>(std::clamp(passes, 1, 5));
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Denoise Passes",
                                        [prevPasses](scene::Scene& snap) {
                                            snap.renderSettings().denoisePasses = prevPasses;
                                        });
                }
            }

            propertyRow("GI Max Bounces",
                        "Maximum Monte Carlo path bounce depth for global illumination");
            {
                const uint32_t prevBounces = rs.pathTracerBounces;
                int bounces = std::clamp(static_cast<int>(rs.pathTracerBounces), 1, 32);
                const bool edited = ImGui::SliderInt("##PtBounces", &bounces, 1, 32);
                if (edited) {
                    rs.pathTracerBounces = static_cast<uint32_t>(std::clamp(bounces, 1, 32));
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit GI Max Bounces",
                                    [prevBounces](scene::Scene& snap) {
                                        snap.renderSettings().pathTracerBounces = prevBounces;
                                    });
            }

            propertyRow("Russian Roulette Depth",
                        "Bounce depth at which unbiased Russian Roulette termination begins");
            {
                const uint32_t prevRr = rs.russianRouletteDepth;
                int rrDepth = std::clamp(static_cast<int>(rs.russianRouletteDepth), 1, 16);
                const bool edited = ImGui::SliderInt("##PtRrDepth", &rrDepth, 1, 16);
                if (edited) {
                    rs.russianRouletteDepth = static_cast<uint32_t>(std::clamp(rrDepth, 1, 16));
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Russian Roulette Depth",
                                    [prevRr](scene::Scene& snap) {
                                        snap.renderSettings().russianRouletteDepth = prevRr;
                                    });
            }

            propertyRow(
                "Firefly Clamp",
                "Indirect-bounce radiance clamp to suppress bright fireflies (0 = Unclamped)");
            {
                const float prevClamp = rs.fireflyClamp;
                const char* fmt = (rs.fireflyClamp <= 0.0f) ? "0 = Unclamped" : "%.1f";
                const bool edited = ImGui::DragFloat("##PtFireflyClamp", &rs.fireflyClamp, 0.25f,
                                                     0.0f, 100.0f, fmt);
                if (edited) {
                    rs.fireflyClamp = std::clamp(rs.fireflyClamp, 0.0f, 100.0f);
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Firefly Clamp",
                                    [prevClamp](scene::Scene& snap) {
                                        snap.renderSettings().fireflyClamp = prevClamp;
                                    });
            }

            ImGui::EndTable();
        }

        {
            bool nee = rs.enableNextEventEstimation;
            if (ImGui::Checkbox("Next-Event Estimation (MIS)", &nee)) {
                flushPendingUndo(scene, undoStack);
                undoStack.pushUndoState(scene, nee ? "Enable Next-Event Estimation"
                                                   : "Disable Next-Event Estimation");
                rs.enableNextEventEstimation = nee;
                mutated = true;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("Direct light sampling combined with BSDF sampling via "
                                  "Multiple Importance Sampling");
            }
        }

        {
            bool hdriIs = rs.enableHdriImportanceSampling;
            if (ImGui::Checkbox("HDRI Importance Sampling", &hdriIs)) {
                flushPendingUndo(scene, undoStack);
                undoStack.pushUndoState(scene, hdriIs ? "Enable HDRI Importance Sampling"
                                                      : "Disable HDRI Importance Sampling");
                rs.enableHdriImportanceSampling = hdriIs;
                mutated = true;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip(
                    "2D luminance-weighted CDF sampling of equirectangular HDRI environment maps");
            }
        }

        ImGui::Spacing();
    }

    // --- 4. Depth of Field ---
    if (ImGui::CollapsingHeader("Depth of Field")) {
        if (beginPropertyTable("##DofProps")) {
            propertyRow("Enable DoF");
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
                propertyRow("Aperture");
                {
                    const float prevAp = rs.aperture;
                    const bool edited =
                        ImGui::DragFloat("##Aperture", &rs.aperture, 0.005f, 0.0f, 2.0f, "%.3f");
                    if (edited) {
                        rs.aperture = std::clamp(rs.aperture, 0.0f, 2.0f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(
                        scene, edited, undoStack, "Edit DoF Aperture",
                        [prevAp](scene::Scene& snap) { snap.renderSettings().aperture = prevAp; });
                }

                propertyRow("Focus Dist");
                {
                    const float prevFocus = rs.focusDistance;
                    const bool edited = ImGui::DragFloat("##FocusDist", &rs.focusDistance, 0.05f,
                                                         0.1f, 200.0f, "%.2f");
                    if (edited) {
                        rs.focusDistance = std::clamp(rs.focusDistance, 0.1f, 200.0f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit DoF Focus Distance",
                                        [prevFocus](scene::Scene& snap) {
                                            snap.renderSettings().focusDistance = prevFocus;
                                        });
                }
            }

            ImGui::EndTable();
        }

        if (rs.enableDof) {
            if (ImGui::Button("Focus on Selected", ImVec2(-FLT_MIN, 0.0f))) {
                const float dist = glm::length(resolveFocusTarget(scene, selection) -
                                               scene.renderCamera().position);
                if (std::isfinite(dist)) {
                    const float clampedDist = std::clamp(dist, 0.1f, 200.0f);
                    if (clampedDist != rs.focusDistance) {
                        flushPendingUndo(scene, undoStack);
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

    // --- 5. Environment & Lighting ---
    if (ImGui::CollapsingHeader("Environment & Lighting###Ray Tracing & Lighting")) {
        if (beginPropertyTable("##RayProps")) {
            propertyRow("Max Depth");
            {
                const uint32_t prevDepth = rs.maxDepth;
                int maxDepth = static_cast<int>(rs.maxDepth);
                const bool edited = ImGui::DragInt("##MaxDepth", &maxDepth, 0.25f, 0, 32);
                if (edited) {
                    rs.maxDepth = static_cast<uint32_t>(std::clamp(maxDepth, 0, 32));
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Max Ray Depth",
                                    [prevDepth](scene::Scene& snap) {
                                        snap.renderSettings().maxDepth = prevDepth;
                                    });
            }

            propertyRow("Shadows");
            {
                bool shadows = rs.enableShadows;
                if (ImGui::Checkbox("##Shadows", &shadows)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, shadows ? "Enable Shadows" : "Disable Shadows");
                    rs.enableShadows = shadows;
                    mutated = true;
                }
            }

            propertyRow("Reflections");
            {
                bool reflections = rs.enableReflections;
                if (ImGui::Checkbox("##Reflections", &reflections)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, reflections ? "Enable Reflections"
                                                               : "Disable Reflections");
                    rs.enableReflections = reflections;
                    mutated = true;
                }
            }

            propertyRow("Refractions");
            {
                bool refractions = rs.enableRefractions;
                if (ImGui::Checkbox("##Refractions", &refractions)) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, refractions ? "Enable Refractions"
                                                               : "Disable Refractions");
                    rs.enableRefractions = refractions;
                    mutated = true;
                }
            }

            propertyRow("Ambient");
            {
                const float prevAmb = rs.ambientStrength;
                const bool edited =
                    ImGui::SliderFloat("##Ambient", &rs.ambientStrength, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    rs.ambientStrength = std::clamp(rs.ambientStrength, 0.0f, 1.0f);
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Ambient Strength",
                                    [prevAmb](scene::Scene& snap) {
                                        snap.renderSettings().ambientStrength = prevAmb;
                                    });
            }

            propertyRow("Env Map (HDRI)",
                        "Equirectangular HDRI or LDR environment map (.hdr, .png, .jpg)");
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
                    if (outRequestOpenHdri != nullptr) {
                        *outRequestOpenHdri = true;
                    }
                }
                ImGui::EndDisabled();

                ImGui::SameLine();
                ImGui::BeginDisabled(!rs.environmentTextureId.valid());
                if (ImGui::Button("Clear##ClearHdri")) {
                    flushPendingUndo(scene, undoStack);
                    undoStack.pushUndoState(scene, "Clear Environment Map");
                    rs.environmentTextureId = core::TextureId{};
                    mutated = true;
                }
                ImGui::EndDisabled();
            }

            if (rs.environmentTextureId.valid()) {
                propertyRow("Env Intensity", "Brightness multiplier for the environment map");
                {
                    const float prevIntensity = rs.environmentIntensity;
                    const bool edited = ImGui::DragFloat("##EnvIntensity", &rs.environmentIntensity,
                                                         0.02f, 0.05f, 10.0f, "%.2f");
                    if (edited) {
                        rs.environmentIntensity = std::clamp(rs.environmentIntensity, 0.05f, 10.0f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Environment Intensity",
                                        [prevIntensity](scene::Scene& snap) {
                                            snap.renderSettings().environmentIntensity =
                                                prevIntensity;
                                        });
                }

                propertyRow("Env Rotation",
                            "Horizontal yaw rotation of the environment map in degrees");
                {
                    const float prevRot = rs.environmentRotationDeg;
                    const bool edited = ImGui::SliderFloat(
                        "##EnvRotation", &rs.environmentRotationDeg, -180.0f, 180.0f, "%.1f deg");
                    if (edited) {
                        rs.environmentRotationDeg =
                            std::clamp(rs.environmentRotationDeg, -180.0f, 180.0f);
                        mutated = true;
                    }
                    trackLazyOptionUndo(scene, edited, undoStack, "Edit Environment Rotation",
                                        [prevRot](scene::Scene& snap) {
                                            snap.renderSettings().environmentRotationDeg = prevRot;
                                        });
                }
            }

            propertyRow("Sky Gradient");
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

            propertyRow("Background");
            {
                const glm::vec3 prevBg = rs.backgroundColor;
                const bool edited =
                    ImGui::ColorEdit3("##Background", glm::value_ptr(rs.backgroundColor));
                if (edited) {
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Background Color",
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
        if (beginPropertyTable("##AtmoProps")) {
            propertyRow("Distance Fog");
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
            propertyRow("Fog Density");
            {
                const float prevDensity = rs.fogDensity;
                const bool edited =
                    ImGui::DragFloat("##FogDensity", &rs.fogDensity, 0.005f, 0.0f, 2.0f, "%.3f");
                if (edited) {
                    rs.fogDensity = std::clamp(rs.fogDensity, 0.0f, 5.0f);
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Fog Density",
                                    [prevDensity](scene::Scene& snap) {
                                        snap.renderSettings().fogDensity = prevDensity;
                                    });
            }

            propertyRow("Fog Color");
            {
                const glm::vec3 prevFogColor = rs.fogColor;
                const bool edited = ImGui::ColorEdit3("##FogColor", glm::value_ptr(rs.fogColor));
                if (edited) {
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Fog Color",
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
        if (beginPropertyTable("##OutputProps")) {
            propertyRow("Exposure");
            {
                const float prevExp = rs.exposure;
                const bool edited =
                    ImGui::DragFloat("##Exposure", &rs.exposure, 0.02f, 0.05f, 10.0f, "%.2f");
                if (edited) {
                    rs.exposure = std::clamp(rs.exposure, 0.05f, 10.0f);
                    mutated = true;
                }
                trackLazyOptionUndo(
                    scene, edited, undoStack, "Edit Exposure",
                    [prevExp](scene::Scene& snap) { snap.renderSettings().exposure = prevExp; });
            }

            propertyRow("ACES Filmic");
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
            propertyRow("Threads",
                        isGpuEngine
                            ? "Compute threadgroups are scheduled automatically on Metal GPU"
                            : "Number of CPU worker threads (0 = all available cores)");
            if (isGpuEngine) {
                ImGui::BeginDisabled();
                ImGui::TextUnformatted("GPU Auto (Metal Compute)");
                ImGui::EndDisabled();
            } else {
                const uint32_t prevThreads = rs.threadCount;
                int threads = static_cast<int>(rs.threadCount);
                const char* fmt = (threads == 0) ? "0 (Auto)" : "%d";
                const bool edited = ImGui::DragInt("##Threads", &threads, 0.25f, 0, 256, fmt);
                if (edited) {
                    rs.threadCount = static_cast<uint32_t>(std::clamp(threads, 0, 256));
                    mutated = true;
                }
                trackLazyOptionUndo(scene, edited, undoStack, "Edit Thread Count",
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

void RenderPanel::startRender(const scene::Scene& scene) {
    m_open = true;
    m_pendingRaiseFrames = 3;
    if (m_beforeRenderCb) {
        m_beforeRenderCb();
    }
    ensureEngineSelected();

    if (!m_engine) {
        if (m_lastError.empty()) {
            m_lastError = "No render engine available";
        }
        core::logError("Render", m_lastError);
        return;
    }

    // Cancel and join any prior render so clicking Render again restarts cleanly.
    if (m_engine->isRunning()) {
        m_engine->cancel();
    }
    m_engine->wait();

    auto snapshot = render::SceneSnapshot::buildFromScene(scene);
    const render::RenderConfig config =
        render::RenderConfig::fromSceneSettings(scene.renderSettings());

    m_lastError.clear();
    m_exportMessage.clear();
    m_exportMessageIsError = false;
    m_uploadedRevision = 0;
    m_lastTextureUploadTime = {};
    m_lastRenderConfig = config;
    m_hasRenderConfig = true;

    const auto startResult = m_engine->startRender(std::move(snapshot), config, m_framebuffer);
    if (startResult.isErr()) {
        m_lastError = startResult.error();
        core::logError("Render", m_lastError);
    }
}

void RenderPanel::cancelRender() noexcept {
    if (m_engine) {
        m_engine->cancel();
    }
}

void RenderPanel::shutdown() {
    resetPendingEdit();
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
        m_engine.reset();
    }
    m_displayTexture = {};
    m_uploadedRevision = 0;
    m_configuredWindowId = 0;
    m_configuredSettingsWindowId = 0;
    m_lastTextureUploadTime = {};
}

core::Result<void> RenderPanel::savePngToDisk(const std::filesystem::path& path) const {
    return io::saveFramebufferToPng(m_framebuffer, path);
}

void RenderPanel::setExportFeedback(std::string message, bool isError) {
    m_exportMessage = std::move(message);
    m_exportMessageIsError = isError;
}

void RenderPanel::syncTextureIfNeeded(gfx::IViewportBackend& backend) {
    // Check running state before revision so once rendering finishes, the final revision is
    // guaranteed visible and uploaded immediately on the exact completion frame.
    const bool rendering = isRendering();
    // Capture revision before copyRgba8 so any concurrent tile write forces a re-sync next frame
    // rather than being skipped.
    const uint64_t rev = m_framebuffer.revision();
    const bool needsUpload =
        (rev != m_uploadedRevision) || (!m_displayTexture.valid() && hasImage());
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
            if (!m_displayTexture.valid() || m_textureWidth != w || m_textureHeight != h) {
                m_displayTexture = backend.updateImageTexture(0, w, h, m_stagingRgba8);
            } else if (dirty.valid()) {
                m_displayTexture = backend.updateImageTextureRegion(
                    0, w, h, dirty.x0, dirty.y0, dirty.width, dirty.height, m_stagingRgba8);
            }
            m_uploadedRevision = rev;
            m_textureWidth = w;
            m_textureHeight = h;
            m_lastTextureUploadTime = std::chrono::steady_clock::now();
        } else {
            m_displayTexture = {};
            m_uploadedRevision = rev;
            m_textureWidth = 0;
            m_textureHeight = 0;
            m_lastTextureUploadTime = {};
        }
    } catch (const std::bad_alloc&) {
        m_stagingRgba8.clear();
        m_stagingRgba8.shrink_to_fit();
        m_displayTexture = {};
        m_uploadedRevision = rev;
        m_lastError = "Out of memory allocating UI preview buffer (try a lower resolution)";
        core::logError("Render", m_lastError);
    }
}

std::string RenderPanel::statusSummary() const {
    if (!m_engine) {
        return m_lastError.empty() ? "Render: Idle" : ("Render failed: " + m_lastError);
    }

    const render::RenderProgress prog = m_engine->progress();
    char buf[128]{};
    switch (prog.state) {
    case render::RenderState::Running: {
        const float pct = std::clamp(prog.fraction(), 0.0f, 1.0f) * 100.0f;
        std::snprintf(buf, sizeof(buf), "Rendering: %.0f%% (%u/%u tiles, %.1fs)", pct,
                      static_cast<unsigned>(prog.tilesCompleted),
                      static_cast<unsigned>(prog.tilesTotal), prog.elapsedMs / 1000.0);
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
        return false;
    }

    const bool multiViewport = (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    constexpr float kInitW = 360.0f;
    constexpr float kInitH = 560.0f;
    if (multiViewport) {
        ImGuiWindowClass settingsWindowClass{};
        settingsWindowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
        settingsWindowClass.ViewportFlagsOverrideClear =
            ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_NoTaskBarIcon;
        ImGui::SetNextWindowClass(&settingsWindowClass);
        windowFlags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse;

        const ImGuiViewport* mainVp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(mainVp->Pos.x + (mainVp->Size.x - kInitW) * 0.5f,
                                       mainVp->Pos.y + (mainVp->Size.y - kInitH) * 0.5f),
                                ImGuiCond_FirstUseEver);
    }

    if (m_pendingSettingsRaiseFrames > 0) {
        ImGui::SetNextWindowFocus();
    }

    ImGui::SetNextWindowSize(ImVec2(kInitW, kInitH), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Render Settings", &m_settingsWindowOpen, windowFlags)) {
        ImGui::End();
        if (!m_settingsWindowOpen) {
            m_configuredSettingsWindowId = 0;
            m_pendingSettingsRaiseFrames = 0;
            flushPendingUndo(scene, undoStack);
        }
        return false;
    }

    if (multiViewport) {
        const ImGuiViewport* vp = ImGui::GetWindowViewport();
        if (vp != nullptr && vp != ImGui::GetMainViewport() && vp->PlatformHandle != nullptr) {
            const auto windowId =
                static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(vp->PlatformHandle));
            if (windowId != 0) {
                if (SDL_Window* sdlWin = SDL_GetWindowFromID(windowId)) {
                    if (windowId != m_configuredSettingsWindowId) {
                        SDL_SetWindowMinimumSize(sdlWin, kMinSettingsWindowWidth,
                                                 kMinSettingsWindowHeight);
                        m_configuredSettingsWindowId = windowId;
                    }
                    if (m_pendingSettingsRaiseFrames > 0) {
                        SDL_RaiseWindow(sdlWin);
                        --m_pendingSettingsRaiseFrames;
                    }
                }
            }
        }
    } else if (m_pendingSettingsRaiseFrames > 0) {
        m_pendingSettingsRaiseFrames = 0;
    }

    bool mutated = false;
    const ImGuiStyle& style = ImGui::GetStyle();
    constexpr float kRenderButtonHeight = 34.0f;
    const float footerHeight = style.ItemSpacing.y * 2.0f + kRenderButtonHeight + 2.0f;
    const float bodyHeight = std::max(100.0f, ImGui::GetContentRegionAvail().y - footerHeight);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.10f, 0.11f, 0.13f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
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
    if (ImGui::Button("Render", ImVec2(-FLT_MIN, kRenderButtonHeight))) {
        flushPendingUndo(scene, undoStack);
        m_settingsWindowOpen = false;
        m_configuredSettingsWindowId = 0;
        startRender(scene);
        syncTextureIfNeeded(backend);
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::End();
    if (!m_settingsWindowOpen) {
        m_configuredSettingsWindowId = 0;
        flushPendingUndo(scene, undoStack);
    }
    return mutated;
}

bool RenderPanel::draw(scene::Scene& scene, const scene::Selection& selection,
                       scene::UndoStack& undoStack, gfx::IViewportBackend& backend,
                       bool& outRequestSavePng, bool* outRequestOpenHdri) {
    outRequestSavePng = false;
    if (outRequestOpenHdri != nullptr) {
        *outRequestOpenHdri = false;
    }
    bool mutated = false;

    // Draw the standalone Render Settings pre-flight window first so clicking Render opens and
    // starts Render Output on the exact same frame without a blank blink.
    mutated |= drawSettingsWindow(scene, selection, undoStack, backend, outRequestOpenHdri);

    if (!m_open) {
        m_configuredWindowId = 0;
        if (!m_settingsWindowOpen) {
            flushPendingUndo(scene, undoStack);
        }
        return mutated;
    }

    // Force Render Output to always live in its own real native OS window (never trapped inside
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
        ImGui::SetNextWindowPos(ImVec2(mainVp->Pos.x + 70.0f, mainVp->Pos.y + 55.0f),
                                ImGuiCond_FirstUseEver);
    }

    if (m_pendingRaiseFrames > 0) {
        ImGui::SetNextWindowFocus();
    }

    ImGui::SetNextWindowSize(ImVec2(1180.0f, 740.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Render Output", &m_open, windowFlags)) {
        ImGui::End();
        if (!m_open) {
            m_configuredWindowId = 0;
            m_pendingRaiseFrames = 0;
            if (!m_settingsWindowOpen) {
                flushPendingUndo(scene, undoStack);
            }
        }
        return mutated;
    }

    // Enforce a clean OS-level minimum window size on the detached Render Output window and
    // raise it explicitly across the multi-viewport transition frames so closing Render Settings
    // on macOS AppKit never bounces focus back to the main window behind Render Output.
    if (multiViewport) {
        const ImGuiViewport* vp = ImGui::GetWindowViewport();
        if (vp != nullptr && vp != ImGui::GetMainViewport() && vp->PlatformHandle != nullptr) {
            const auto windowId =
                static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(vp->PlatformHandle));
            if (windowId != 0) {
                if (SDL_Window* sdlWin = SDL_GetWindowFromID(windowId)) {
                    if (windowId != m_configuredWindowId) {
                        SDL_SetWindowMinimumSize(sdlWin, kMinRenderWindowWidth,
                                                 kMinRenderWindowHeight);
                        m_configuredWindowId = windowId;
                    }
                    if (m_pendingRaiseFrames > 0) {
                        SDL_RaiseWindow(sdlWin);
                        --m_pendingRaiseFrames;
                    }
                }
            }
        }
    } else if (m_pendingRaiseFrames > 0) {
        m_pendingRaiseFrames = 0;
    }

    syncTextureIfNeeded(backend);

    const bool rendering = isRendering();
    const render::RenderProgress prog = m_engine ? m_engine->progress() : render::RenderProgress{};

    // --- Top Control Toolbar ---
    float engineComboWidth = 185.0f;
    for (const auto& info : m_engines) {
        const float w =
            ImGui::CalcTextSize(info.displayName.c_str()).x + ImGui::GetFrameHeight() + 24.0f;
        engineComboWidth = std::max(engineComboWidth, w);
    }
    ImGui::SetNextItemWidth(engineComboWidth);
    drawEngineCombo(rendering);

    ImGui::SameLine();
    if (rendering) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.72f, 0.16f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.84f, 0.22f, 0.24f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.60f, 0.12f, 0.14f, 1.0f));
        if (ImGui::Button("Cancel", ImVec2(88.0f, 0.0f))) {
            cancelRender();
        }
        ImGui::PopStyleColor(3);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.50f, 0.86f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.58f, 0.94f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.14f, 0.42f, 0.76f, 1.0f));
        if (ImGui::Button("Render", ImVec2(88.0f, 0.0f))) {
            startRender(scene);
            syncTextureIfNeeded(backend);
        }
        ImGui::PopStyleColor(3);
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(!hasImage());
    const bool isPartialCancelled = (prog.state == render::RenderState::Cancelled);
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

    // Right-aligned toggle button for the vertical Render Settings sidebar
    const ImGuiStyle& style = ImGui::GetStyle();
    const char* settingsBtnLabel = "Settings";
    const float settingsBtnW =
        ImGui::CalcTextSize(settingsBtnLabel).x + style.FramePadding.x * 2.0f;
    const float settingsBtnX = ImGui::GetWindowContentRegionMax().x - settingsBtnW;
    if (settingsBtnX > ImGui::GetCursorPosX() + 12.0f) {
        ImGui::SameLine(settingsBtnX);
    } else {
        ImGui::SameLine();
    }
    if (drawAccentToggleButton(settingsBtnLabel, m_showSettingsSidebar)) {
        m_showSettingsSidebar = !m_showSettingsSidebar;
        if (!m_showSettingsSidebar) {
            flushPendingUndo(scene, undoStack);
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Show / hide vertical Render Settings panel");
    }

    ImGui::Separator();

    // --- Split Workspace: Full-Height Viewer (Left) + Vertical Render Settings (Right) ---
    const ImVec2 bodyAvail = ImGui::GetContentRegionAvail();
    const float bodyW = std::max(1.0f, bodyAvail.x);
    const float bodyH = std::max(1.0f, bodyAvail.y);

    const bool showSidebar =
        m_showSettingsSidebar && (bodyW > kMinViewerWidth + kMinSidebarWidth + kSplitterWidth);
    float sidebarW = 0.0f;
    float viewerW = bodyW;
    if (showSidebar) {
        const float maxAllowedSidebar =
            std::min(kMaxSidebarWidth, bodyW - kMinViewerWidth - kSplitterWidth);
        sidebarW = std::clamp(m_settingsSidebarWidth, kMinSidebarWidth, maxAllowedSidebar);
        viewerW = std::max(1.0f, bodyW - sidebarW - kSplitterWidth);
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
        float footerHeight = style.ItemSpacing.y * 2.0f + progressBarH + textLineH * 2.0f + 4.0f;
        if (!errorText.empty()) {
            footerHeight += textLineH;
        }
        const float canvasHeight =
            std::max(120.0f, ImGui::GetContentRegionAvail().y - footerHeight);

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
                const char* hint = ImGui::GetIO().ConfigMacOSXBehaviors
                                       ? "Click Render (F9) or open Render Settings (Cmd+R)"
                                       : "Click Render (F9) or open Render Settings (Ctrl+R)";
                const ImVec2 textSize = ImGui::CalcTextSize(hint);
                ImGui::SetCursorScreenPos(
                    ImVec2(canvasCenter.x - textSize.x * 0.5f, canvasCenter.y - textSize.y * 0.5f));
                ImGui::TextDisabled("%s", hint);
            } else {
                const ImGuiIO& io = ImGui::GetIO();
                const float fbScale =
                    (io.DisplayFramebufferScale.x > 0.0f) ? io.DisplayFramebufferScale.x : 1.0f;
                const float imgW = static_cast<float>(m_textureWidth);
                const float imgH = static_cast<float>(m_textureHeight);
                const float padW = std::max(1.0f, canvasW - kCanvasPaddingPx);
                const float padH = std::max(1.0f, canvasH - kCanvasPaddingPx);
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

                if (canvasHovered && std::abs(io.MouseWheel) > 1e-4f) {
                    const float prevZoom = m_fitToWindow ? fitScale : m_zoom;
                    const float zoomFactor = std::pow(kZoomStepBase, io.MouseWheel);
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
                        std::max(0.0f, (drawW + canvasW) * 0.5f - kMinVisibleImageMarginPx);
                    const float maxPanY =
                        std::max(0.0f, (drawH + canvasH) * 0.5f - kMinVisibleImageMarginPx);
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
                drawList->AddRect(imageMin, imageMax, IM_COL32(90, 96, 108, 180));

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

                            const size_t idx =
                                (static_cast<size_t>(py) * static_cast<size_t>(m_textureWidth) +
                                 static_cast<size_t>(px)) *
                                4u;
                            if (idx + 2u < m_stagingRgba8.size()) {
                                hoveredPixel.r = m_stagingRgba8[idx + 0u];
                                hoveredPixel.g = m_stagingRgba8[idx + 1u];
                                hoveredPixel.b = m_stagingRgba8[idx + 2u];
                            }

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

    // Draggable Vertical Splitter + Vertical Right Render Settings Sidebar
    if (showSidebar) {
        ImGui::SameLine(0.0f, 0.0f);

        const ImVec2 splitMin = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##RenderSidebarSplitter", ImVec2(kSplitterWidth, bodyH));
        const bool splitHovered = ImGui::IsItemHovered();
        const bool splitActive = ImGui::IsItemActive();
        if (splitHovered || splitActive) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
        if (splitActive && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            const float maxAllowedSidebar =
                std::min(kMaxSidebarWidth, bodyW - kMinViewerWidth - kSplitterWidth);
            m_settingsSidebarWidth =
                std::clamp(m_settingsSidebarWidth - ImGui::GetIO().MouseDelta.x, kMinSidebarWidth,
                           maxAllowedSidebar);
        }

        const ImU32 splitCol = splitActive    ? IM_COL32(242, 163, 61, 220)
                               : splitHovered ? IM_COL32(92, 148, 220, 190)
                                              : IM_COL32(56, 64, 76, 160);
        const float lineX = std::floor(splitMin.x + kSplitterWidth * 0.5f);
        ImGui::GetWindowDrawList()->AddLine(ImVec2(lineX, splitMin.y),
                                            ImVec2(lineX, splitMin.y + bodyH), splitCol,
                                            (splitHovered || splitActive) ? 2.0f : 1.0f);

        ImGui::SameLine(0.0f, 0.0f);

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.10f, 0.11f, 0.13f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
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
    } else if (!m_settingsWindowOpen) {
        flushPendingUndo(scene, undoStack);
    }

    ImGui::End();
    if (!m_open) {
        m_configuredWindowId = 0;
        if (!m_settingsWindowOpen) {
            flushPendingUndo(scene, undoStack);
        }
    }
    return mutated;
}

} // namespace rs::editor
