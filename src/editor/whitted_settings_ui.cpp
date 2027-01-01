#include "editor/render_settings_ui.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <functional>
#include <imgui.h>
#include <utility>

namespace rs::editor {

namespace {

constexpr float kMaxFiniteAbsValue = 1.0e12f;
constexpr float kDefaultPropertyLabelWidth = 108.0f;

[[nodiscard]] bool isSafeFinite(float value) noexcept {
    return std::isfinite(value) && std::abs(value) <= kMaxFiniteAbsValue;
}

[[nodiscard]] int clampUintToInt(uint32_t value, int minVal, int maxVal) noexcept {
    const uint32_t lo = static_cast<uint32_t>(std::max(0, minVal));
    const uint32_t hi = static_cast<uint32_t>(std::max(0, maxVal));
    return static_cast<int>(std::clamp(value, lo, hi));
}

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

bool drawPresetButton(const char* label, bool active, float width) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.90f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.18f, 0.40f, 0.74f, 1.0f));
    }
    const bool clicked = ImGui::Button(label, ImVec2(width, 0.0f));
    if (active) {
        ImGui::PopStyleColor(3);
    }
    return clicked;
}

void flushUndo(RenderSettingsUiContext& ctx) {
    if (ctx.flushPendingUndo) {
        ctx.flushPendingUndo();
    }
}

void trackLazy(RenderSettingsUiContext& ctx, bool editedThisFrame, const char* label,
               std::function<void(scene::Scene&)> restorePrevFn) {
    if (ctx.trackLazyUndo) {
        ctx.trackLazyUndo(editedThisFrame, label, std::move(restorePrevFn));
    }
}

[[nodiscard]] bool drawSamplingSection(RenderSettingsUiContext& ctx, scene::WhittedSettings& w,
                                       bool isWhittedMetal, float labelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Sampling & Anti-Aliasing", ImGuiTreeNodeFlags_DefaultOpen)) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##WhittedSamplingProps", labelW)) {
        enum class AaMode { Off, Fixed, Adaptive };
        const AaMode currentMode = (w.samplesPerPixel <= 1u)
                                       ? AaMode::Off
                                       : (w.adaptiveSampling ? AaMode::Adaptive : AaMode::Fixed);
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

        renderSettingsPropertyRow(
            "AA Mode", "Off: 1 center ray/px (fastest). Fixed: every pixel shoots all N samples. "
                       "Adaptive: stops early on smooth pixels.");
        if (ImGui::BeginCombo("##AaMode", aaModeLabel(currentMode))) {
            constexpr std::array<AaMode, 3> kModes = {AaMode::Off, AaMode::Fixed, AaMode::Adaptive};
            for (const AaMode mode : kModes) {
                const bool selected = (mode == currentMode);
                if (ImGui::Selectable(aaModeLabel(mode), selected)) {
                    flushUndo(ctx);
                    if (mode != currentMode) {
                        ctx.undoStack.pushUndoState(ctx.scene, "Change Anti-Aliasing Mode");
                        if (mode == AaMode::Off) {
                            w.samplesPerPixel = 1u;
                            w.adaptiveSampling = false;
                            w.showSampleHeatmap = false;
                        } else if (mode == AaMode::Fixed) {
                            if (w.samplesPerPixel <= 1u) {
                                w.samplesPerPixel = 16u;
                            }
                            w.adaptiveSampling = false;
                            w.showSampleHeatmap = false;
                        } else {
                            if (w.samplesPerPixel < 2u) {
                                w.samplesPerPixel = 16u;
                            }
                            w.adaptiveSampling = true;
                            w.minAdaptiveSamples = std::clamp(w.minAdaptiveSamples, 2u,
                                                              std::max(2u, w.samplesPerPixel));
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

        if (currentMode != AaMode::Off) {
            const int maxAllowedSpp = isWhittedMetal ? 256 : 1024;
            renderSettingsPropertyRow(
                w.adaptiveSampling ? "Max Samples" : "Samples / px",
                w.adaptiveSampling
                    ? (isWhittedMetal ? "Upper bound on samples/px for noisy edges (Metal GPU "
                                        "Whitted supports up to 256 spp)"
                                      : "Upper bound on samples/px for noisy edges; smooth "
                                        "regions stop early at Min SPP")
                    : (isWhittedMetal ? "Fixed number of samples traced for every pixel (Metal "
                                        "GPU Whitted supports up to 256 spp)"
                                      : "Fixed number of samples traced for EVERY pixel in the "
                                        "image"));
            {
                const uint32_t prevSpp = w.samplesPerPixel;
                const uint32_t prevMinSpp = w.minAdaptiveSamples;
                const int minAllowedSpp = w.adaptiveSampling ? 2 : 1;
                int spp = clampUintToInt(w.samplesPerPixel, minAllowedSpp, maxAllowedSpp);
                const bool edited =
                    ImGui::DragInt("##Spp", &spp, 1.0f, minAllowedSpp, maxAllowedSpp, "%d",
                                   ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clampedSpp =
                        static_cast<uint32_t>(std::clamp(spp, minAllowedSpp, maxAllowedSpp));
                    const uint32_t nextMinSpp =
                        w.adaptiveSampling
                            ? std::clamp(w.minAdaptiveSamples, 2u, std::max(2u, clampedSpp))
                            : w.minAdaptiveSamples;
                    if (clampedSpp != w.samplesPerPixel || nextMinSpp != w.minAdaptiveSamples) {
                        w.samplesPerPixel = clampedSpp;
                        w.minAdaptiveSamples = nextMinSpp;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Samples Per Pixel",
                          [prevSpp, prevMinSpp](scene::Scene& snap) {
                              snap.renderSettings().whitted.samplesPerPixel = prevSpp;
                              snap.renderSettings().whitted.minAdaptiveSamples = prevMinSpp;
                          });
            }

            renderSettingsPropertyRow("Pattern");
            if (drawSamplePatternCombo(ctx, w.samplePattern,
                                       [](scene::Scene& snap, scene::SamplePattern pattern) {
                                           snap.renderSettings().whitted.samplePattern = pattern;
                                       })) {
                mutated = true;
            }

            renderSettingsPropertyRow("Filter");
            {
                constexpr std::array<scene::ReconstructionFilter, 5> kFilters = {
                    scene::ReconstructionFilter::Mitchell,
                    scene::ReconstructionFilter::BlackmanHarris,
                    scene::ReconstructionFilter::Gaussian,
                    scene::ReconstructionFilter::Tent,
                    scene::ReconstructionFilter::Box,
                };
                if (ImGui::BeginCombo("##Filter",
                                      reconstructionFilterName(w.reconstructionFilter))) {
                    for (const auto filter : kFilters) {
                        const bool selected = (filter == w.reconstructionFilter);
                        if (ImGui::Selectable(reconstructionFilterName(filter), selected)) {
                            flushUndo(ctx);
                            if (filter != w.reconstructionFilter) {
                                ctx.undoStack.pushUndoState(ctx.scene,
                                                            "Change Reconstruction Filter");
                                w.reconstructionFilter = filter;
                                if (filter == scene::ReconstructionFilter::Mitchell &&
                                    (!std::isfinite(w.filterRadius) || w.filterRadius < 1.0f)) {
                                    w.filterRadius = 1.0f;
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
                (w.reconstructionFilter == scene::ReconstructionFilter::Mitchell) ? 1.0f : 0.5f;
            renderSettingsPropertyRow("Filter Radius");
            ImGui::BeginDisabled(w.reconstructionFilter == scene::ReconstructionFilter::Box);
            {
                const float prevRadius = w.filterRadius;
                float radius = sanitizeRenderSettingFloat(w.filterRadius, minFilterR, 3.0f, 1.5f);
                const bool edited = ImGui::DragFloat("##FilterRadius", &radius, 0.05f, minFilterR,
                                                     3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(radius, minFilterR, 3.0f, prevRadius);
                    if (sanitized != w.filterRadius) {
                        w.filterRadius = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Filter Radius", [prevRadius](scene::Scene& snap) {
                    snap.renderSettings().whitted.filterRadius = prevRadius;
                });
            }
            ImGui::EndDisabled();

            if (w.adaptiveSampling) {
                renderSettingsPropertyRow("Min SPP");
                const int maxMinSpp =
                    std::max(2, clampUintToInt(w.samplesPerPixel, 2, maxAllowedSpp));
                ImGui::BeginDisabled(w.samplesPerPixel < 2u);
                {
                    const uint32_t prevMinSpp = w.minAdaptiveSamples;
                    int minSpp = clampUintToInt(w.minAdaptiveSamples, 2, maxMinSpp);
                    const bool edited = ImGui::DragInt("##MinSpp", &minSpp, 1.0f, 2, maxMinSpp,
                                                       "%d", ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const uint32_t clamped =
                            static_cast<uint32_t>(std::clamp(minSpp, 2, maxMinSpp));
                        if (clamped != w.minAdaptiveSamples) {
                            w.minAdaptiveSamples = clamped;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazy(ctx, changed, "Edit Adaptive Min SPP",
                              [prevMinSpp](scene::Scene& snap) {
                                  snap.renderSettings().whitted.minAdaptiveSamples = prevMinSpp;
                              });
                }
                ImGui::EndDisabled();

                renderSettingsPropertyRow("Noise Thresh.");
                {
                    const float prevThresh = w.adaptiveThreshold;
                    float thresh =
                        sanitizeRenderSettingFloat(w.adaptiveThreshold, 0.001f, 0.2f, 0.015f);
                    const bool edited =
                        ImGui::DragFloat("##NoiseThresh", &thresh, 0.0005f, 0.001f, 0.2f, "%.4f",
                                         ImGuiSliderFlags_AlwaysClamp);
                    bool changed = false;
                    if (edited) {
                        const float sanitized =
                            sanitizeRenderSettingFloat(thresh, 0.001f, 0.2f, prevThresh);
                        if (sanitized != w.adaptiveThreshold) {
                            w.adaptiveThreshold = sanitized;
                            changed = true;
                            mutated = true;
                        }
                    }
                    trackLazy(ctx, changed, "Edit Adaptive Noise Threshold",
                              [prevThresh](scene::Scene& snap) {
                                  snap.renderSettings().whitted.adaptiveThreshold = prevThresh;
                              });
                }

                renderSettingsPropertyRow(
                    "Sample Heatmap",
                    "Visualize per-pixel adaptive sample density (blue = low, red = max)");
                {
                    bool heatmap = w.showSampleHeatmap;
                    if (ImGui::Checkbox("##Heatmap", &heatmap)) {
                        flushUndo(ctx);
                        ctx.undoStack.pushUndoState(ctx.scene, heatmap ? "Enable Sample Heatmap"
                                                                       : "Disable Sample Heatmap");
                        w.showSampleHeatmap = heatmap;
                        mutated = true;
                    }
                }
            }
        }

        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawRayTracingSection(RenderSettingsUiContext& ctx, scene::WhittedSettings& w,
                                         bool isWhittedMetal, float labelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Ray Tracing & Shading", ImGuiTreeNodeFlags_DefaultOpen)) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##WhittedRayProps", labelW)) {
        const int maxAllowedDepth = isWhittedMetal ? 12 : 32;
        renderSettingsPropertyRow(
            "Max Depth", isWhittedMetal
                             ? "Maximum reflection/refraction bounce depth (Metal GPU Whitted "
                               "supports up to 12)"
                             : "Maximum reflection/refraction bounce depth");
        {
            const uint32_t prevDepth = w.maxDepth;
            int maxDepth = clampUintToInt(w.maxDepth, 0, maxAllowedDepth);
            const bool edited = ImGui::DragInt("##MaxDepth", &maxDepth, 0.25f, 0, maxAllowedDepth,
                                               "%d", ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const uint32_t clamped =
                    static_cast<uint32_t>(std::clamp(maxDepth, 0, maxAllowedDepth));
                if (clamped != w.maxDepth) {
                    w.maxDepth = clamped;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit Max Ray Depth", [prevDepth](scene::Scene& snap) {
                snap.renderSettings().whitted.maxDepth = prevDepth;
            });
        }

        renderSettingsPropertyRow("Shadows");
        {
            bool shadows = w.enableShadows;
            if (ImGui::Checkbox("##WhittedShadows", &shadows)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene,
                                            shadows ? "Enable Shadows" : "Disable Shadows");
                w.enableShadows = shadows;
                mutated = true;
            }
        }

        renderSettingsPropertyRow("Reflections");
        {
            bool reflections = w.enableReflections;
            if (ImGui::Checkbox("##WhittedReflections", &reflections)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, reflections ? "Enable Reflections"
                                                                   : "Disable Reflections");
                w.enableReflections = reflections;
                mutated = true;
            }
        }

        renderSettingsPropertyRow("Refractions");
        {
            bool refractions = w.enableRefractions;
            if (ImGui::Checkbox("##WhittedRefractions", &refractions)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, refractions ? "Enable Refractions"
                                                                   : "Disable Refractions");
                w.enableRefractions = refractions;
                mutated = true;
            }
        }

        renderSettingsPropertyRow("Ambient");
        {
            const float prevAmb = w.ambientStrength;
            float ambient = sanitizeRenderSettingFloat(w.ambientStrength, 0.0f, 1.0f, 0.12f);
            const bool edited = ImGui::SliderFloat("##WhittedAmbient", &ambient, 0.0f, 1.0f, "%.2f",
                                                   ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const float sanitized = sanitizeRenderSettingFloat(ambient, 0.0f, 1.0f, prevAmb);
                if (sanitized != w.ambientStrength) {
                    w.ambientStrength = sanitized;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit Ambient Strength", [prevAmb](scene::Scene& snap) {
                snap.renderSettings().whitted.ambientStrength = prevAmb;
            });
        }

        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawDistributedSection(RenderSettingsUiContext& ctx, scene::WhittedSettings& w,
                                          float uiScale, float labelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Distributed Ray Tracing (1984)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);

    const bool isClassicPreset = !w.enableSoftShadows && !w.enableGlossyReflRefr &&
                                 !w.enableAmbientOcclusion && !w.enableVolumetricFog;
    const bool isDistributedPreset =
        w.enableSoftShadows && w.enableGlossyReflRefr && w.enableAmbientOcclusion;
    const float btnSpacing = ImGui::GetStyle().ItemSpacing.x;
    const float halfWidth = std::max(1.0f, (ImGui::GetContentRegionAvail().x - btnSpacing) * 0.5f);

    if (drawPresetButton("Classic (1979)", isClassicPreset, halfWidth)) {
        flushUndo(ctx);
        if (w.enableSoftShadows || w.enableGlossyReflRefr || w.enableAmbientOcclusion ||
            w.enableVolumetricFog) {
            ctx.undoStack.pushUndoState(ctx.scene, "Apply Classic (1979) Whitted Preset");
            w.enableSoftShadows = false;
            w.enableGlossyReflRefr = false;
            w.enableAmbientOcclusion = false;
            w.enableVolumetricFog = false;
            mutated = true;
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("Pure deterministic Turner Whitted (1979) mode: crisp hard shadows, "
                          "mirror reflections, and clear glass.");
    }

    ImGui::SameLine();
    if (drawPresetButton("Distributed (1984)", isDistributedPreset, halfWidth)) {
        flushUndo(ctx);
        if (!w.enableSoftShadows || !w.enableGlossyReflRefr || !w.enableAmbientOcclusion) {
            ctx.undoStack.pushUndoState(ctx.scene, "Apply Distributed (1984) Whitted Preset");
            w.enableSoftShadows = true;
            w.enableGlossyReflRefr = true;
            w.enableAmbientOcclusion = true;
            mutated = true;
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("Cook-Porter-Carpenter (1984) distributed ray tracing: soft shadows, "
                          "glossy reflections/frosted glass, and RTAO.");
    }

    ImGui::Spacing();

    {
        bool softShadows = w.enableSoftShadows;
        if (ImGui::Checkbox("Soft Shadows (Umbra / Penumbra)", &softShadows)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, softShadows ? "Enable Soft Shadows"
                                                               : "Disable Soft Shadows");
            w.enableSoftShadows = softShadows;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "Jitter shadow rays over light radius, area softbox, or sun disk (Cook 1984). "
                "Uses crisp hard shadows when off or spp = 1.");
        }
    }

    {
        bool glossy = w.enableGlossyReflRefr;
        if (ImGui::Checkbox("Glossy Reflections & Frosted Glass", &glossy)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, glossy ? "Enable Glossy Reflections & Glass"
                                                          : "Disable Glossy Reflections & Glass");
            w.enableGlossyReflRefr = glossy;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip("Perturb reflection and refraction rays by material roughness "
                              "without diffuse GI bounces.");
        }
    }

    {
        bool ao = w.enableAmbientOcclusion;
        if (ImGui::Checkbox("Ambient Occlusion (RTAO)", &ao)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, ao ? "Enable Ambient Occlusion"
                                                      : "Disable Ambient Occlusion");
            w.enableAmbientOcclusion = ao;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip("Local short-range hemisphere contact shadows (no multi-bounce GI).");
        }
    }

    const float indentPx = std::round(14.0f * uiScale);

    if (w.enableAmbientOcclusion) {
        ImGui::Indent(indentPx);
        if (beginRenderSettingsTable("##WhittedAoProps", labelW)) {
            renderSettingsPropertyRow("AO Radius",
                                      "Hemisphere occlusion search distance in meters");
            {
                const float prevRadius = w.aoRadius;
                float radius = sanitizeRenderSettingFloat(w.aoRadius, 0.05f, 50.0f, 1.5f);
                const bool edited = ImGui::DragFloat("##AoRadius", &radius, 0.05f, 0.05f, 50.0f,
                                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(radius, 0.05f, 50.0f, prevRadius);
                    if (sanitized != w.aoRadius) {
                        w.aoRadius = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit AO Radius", [prevRadius](scene::Scene& snap) {
                    snap.renderSettings().whitted.aoRadius = prevRadius;
                });
            }

            renderSettingsPropertyRow("AO Strength",
                                      "Ambient occlusion darkening weight (0 = none, 1 = full)");
            {
                const float prevStrength = w.aoStrength;
                float strength = sanitizeRenderSettingFloat(w.aoStrength, 0.0f, 1.0f, 0.65f);
                const bool edited = ImGui::SliderFloat("##AoStrength", &strength, 0.0f, 1.0f,
                                                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(strength, 0.0f, 1.0f, prevStrength);
                    if (sanitized != w.aoStrength) {
                        w.aoStrength = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit AO Strength", [prevStrength](scene::Scene& snap) {
                    snap.renderSettings().whitted.aoStrength = prevStrength;
                });
            }

            renderSettingsPropertyRow(
                "AO Samples", "Number of cosine-weighted hemisphere AO rays per primary hit");
            {
                const uint32_t prevSamples = w.aoSamples;
                int samples = clampUintToInt(w.aoSamples, 1, 16);
                const bool edited = ImGui::SliderInt("##AoSamples", &samples, 1, 16, "%d",
                                                     ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(samples, 1, 16));
                    if (clamped != w.aoSamples) {
                        w.aoSamples = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit AO Samples", [prevSamples](scene::Scene& snap) {
                    snap.renderSettings().whitted.aoSamples = prevSamples;
                });
            }

            ImGui::EndTable();
        }
        ImGui::Unindent(indentPx);
    }

    const bool fogEnabled = ctx.scene.renderSettings().enableFog;
    ImGui::BeginDisabled(!fogEnabled);
    {
        bool volFog = w.enableVolumetricFog;
        if (ImGui::Checkbox("Volumetric God-Rays", &volFog)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, volFog ? "Enable Volumetric God-Rays"
                                                          : "Disable Volumetric God-Rays");
            w.enableVolumetricFog = volFog;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "Single-scattering primary-ray march through fog for dramatic light shafts.");
        }
    }
    ImGui::EndDisabled();

    if (!fogEnabled) {
        ImGui::Indent(indentPx);
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("Enable Distance Fog in Atmosphere below to activate god-rays");
        ImGui::PopStyleColor();
        ImGui::Unindent(indentPx);
    } else if (w.enableVolumetricFog) {
        const float volLabelW = std::round(118.0f * uiScale);
        ImGui::Indent(indentPx);
        if (beginRenderSettingsTable("##WhittedVolumetricFogProps", volLabelW)) {
            renderSettingsPropertyRow(
                "Anisotropy (g)",
                "Henyey-Greenstein phase asymmetry (-0.9 back-scatter, 0 isotropic, +0.9 "
                "forward-scatter)");
            {
                const float prevAniso = w.fogAnisotropy;
                float aniso = sanitizeRenderSettingFloat(w.fogAnisotropy, -0.90f, 0.90f, 0.55f);
                const bool edited = ImGui::SliderFloat("##FogAnisotropy", &aniso, -0.90f, 0.90f,
                                                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(aniso, -0.90f, 0.90f, prevAniso);
                    if (sanitized != w.fogAnisotropy) {
                        w.fogAnisotropy = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Fog Anisotropy", [prevAniso](scene::Scene& snap) {
                    snap.renderSettings().whitted.fogAnisotropy = prevAniso;
                });
            }

            renderSettingsPropertyRow(
                "Scatter Strength",
                "Volumetric single-scattering light shaft intensity multiplier");
            {
                const float prevScatter = w.fogScatterStrength;
                float scatter = sanitizeRenderSettingFloat(w.fogScatterStrength, 0.0f, 5.0f, 1.0f);
                const bool edited = ImGui::SliderFloat("##FogScatterStrength", &scatter, 0.0f, 5.0f,
                                                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(scatter, 0.0f, 5.0f, prevScatter);
                    if (sanitized != w.fogScatterStrength) {
                        w.fogScatterStrength = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Fog Scatter Strength",
                          [prevScatter](scene::Scene& snap) {
                              snap.renderSettings().whitted.fogScatterStrength = prevScatter;
                          });
            }

            renderSettingsPropertyRow(
                "March Steps", "Number of stratified ray-march steps per primary ray (4-128)");
            {
                const uint32_t prevSteps = w.fogSteps;
                int steps = clampUintToInt(w.fogSteps, 4, 128);
                const bool edited = ImGui::SliderInt("##FogSteps", &steps, 4, 128, "%d",
                                                     ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(steps, 4, 128));
                    if (clamped != w.fogSteps) {
                        w.fogSteps = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Fog March Steps", [prevSteps](scene::Scene& snap) {
                    snap.renderSettings().whitted.fogSteps = prevSteps;
                });
            }

            ImGui::EndTable();
        }
        ImGui::Unindent(indentPx);
    }

    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

} // namespace

bool beginRenderSettingsTable(const char* id, float labelWidthPx) {
    constexpr ImGuiTableFlags kFlags =
        ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoBordersInBody;
    if (!ImGui::BeginTable(id, 2, kFlags)) {
        return false;
    }
    const float fallbackWidth =
        std::round(kDefaultPropertyLabelWidth * std::max(ImGui::GetFontSize() / 15.0f, 1.0f));
    const float resolvedLabelWidth =
        (std::isfinite(labelWidthPx) && labelWidthPx > 0.0f) ? labelWidthPx : fallbackWidth;
    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, resolvedLabelWidth);
    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

void renderSettingsPropertyRow(const char* label, const char* tooltip) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-FLT_MIN);
}

float sanitizeRenderSettingFloat(float value, float minVal, float maxVal, float fallback) noexcept {
    if (minVal > maxVal) {
        std::swap(minVal, maxVal);
    }
    if (!isSafeFinite(value)) {
        const float safeFallback = isSafeFinite(fallback) ? fallback : minVal;
        return std::clamp(safeFallback, minVal, maxVal);
    }
    return std::clamp(value, minVal, maxVal);
}

bool drawSamplePatternCombo(
    RenderSettingsUiContext& ctx, scene::SamplePattern& field,
    const std::function<void(scene::Scene&, scene::SamplePattern)>& setOnScene) {
    bool mutated = false;
    constexpr std::array<scene::SamplePattern, 4> kPatterns = {
        scene::SamplePattern::R2QuasiRandom,
        scene::SamplePattern::Stratified,
        scene::SamplePattern::UniformGrid,
        scene::SamplePattern::Random,
    };
    if (ImGui::BeginCombo("##SamplePattern", samplePatternName(field))) {
        for (const auto pattern : kPatterns) {
            const bool selected = (pattern == field);
            if (ImGui::Selectable(samplePatternName(pattern), selected)) {
                flushUndo(ctx);
                if (pattern != field) {
                    ctx.undoStack.pushUndoState(ctx.scene, "Change Sample Pattern");
                    if (setOnScene) {
                        setOnScene(ctx.scene, pattern);
                    }
                    field = pattern;
                    mutated = true;
                }
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    return mutated;
}

bool drawWhittedEngineSettingsUi(RenderSettingsUiContext& ctx) {
    scene::WhittedSettings& w = ctx.scene.renderSettings().whitted;
    const bool isWhittedMetal = (ctx.engineId == "whitted_metal_gpu");
    const float uiScale = (std::isfinite(ctx.uiScale) && ctx.uiScale > 0.0f) ? ctx.uiScale : 1.0f;
    const float labelW = std::round(kDefaultPropertyLabelWidth * uiScale);

    // Maintain minAdaptiveSamples invariant cleanly whenever adaptive sampling is active.
    if (w.adaptiveSampling) {
        const uint32_t clampedMin =
            std::clamp(w.minAdaptiveSamples, 2u, std::max(2u, w.samplesPerPixel));
        if (w.minAdaptiveSamples != clampedMin) {
            w.minAdaptiveSamples = clampedMin;
        }
    }

    ImGui::PushID("WhittedEngineSettings");
    bool mutated = false;
    mutated |= drawSamplingSection(ctx, w, isWhittedMetal, labelW);
    mutated |= drawRayTracingSection(ctx, w, isWhittedMetal, labelW);
    mutated |= drawDistributedSection(ctx, w, uiScale, labelW);
    ImGui::PopID();
    return mutated;
}

} // namespace rs::editor
