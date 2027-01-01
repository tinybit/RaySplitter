#include "editor/render_settings_ui.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <imgui.h>
#include <utility>

namespace rs::editor {

namespace {

[[nodiscard]] int clampUintToInt(uint32_t value, int minVal, int maxVal) noexcept {
    const uint32_t lo = static_cast<uint32_t>(std::max(0, minVal));
    const uint32_t hi = static_cast<uint32_t>(std::max(0, maxVal));
    return static_cast<int>(std::clamp(value, lo, hi));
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

[[nodiscard]] float resolvePathTracerLabelWidth(float uiScale) {
    const float desired = std::round(156.0f * uiScale);
    const float availX = ImGui::GetContentRegionAvail().x;
    return (availX > 1.0f) ? std::min(desired, availX * 0.56f) : desired;
}

[[nodiscard]] bool drawMonteCarloGiSection(RenderSettingsUiContext& ctx,
                                           scene::PathTracerSettings& pt, float uiScale,
                                           float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Path Tracer (Monte Carlo GI)", ImGuiTreeNodeFlags_DefaultOpen)) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Samples / px",
            "Monte Carlo path samples per pixel (higher = cleaner GI & reflections; "
            "64-256 recommended for final renders)");
        {
            const uint32_t prevSpp = pt.samplesPerPixel;
            int spp = clampUintToInt(pt.samplesPerPixel, 1, 4096);
            const bool edited =
                ImGui::DragInt("##PtSpp", &spp, 2.0f, 1, 4096, "%d", ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const uint32_t clampedSpp = static_cast<uint32_t>(std::clamp(spp, 1, 4096));
                if (clampedSpp != pt.samplesPerPixel) {
                    pt.samplesPerPixel = clampedSpp;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit Path Tracer Samples", [prevSpp](scene::Scene& snap) {
                snap.renderSettings().pathTracer.samplesPerPixel = prevSpp;
            });
        }

        renderSettingsPropertyRow("Quality Presets",
                                  "Quick sample counts for Monte Carlo Path Tracing");
        {
            constexpr std::array<uint32_t, 5> kPtPresets = {16u, 64u, 128u, 256u, 512u};
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                                ImVec2(std::round(3.0f * uiScale), std::round(2.0f * uiScale)));
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                                ImVec2(std::round(5.0f * uiScale), std::round(2.0f * uiScale)));
            for (size_t pi = 0; pi < kPtPresets.size(); ++pi) {
                if (pi > 0u) {
                    ImGui::SameLine();
                }
                const uint32_t presetSpp = kPtPresets[pi];
                const bool active = (pt.samplesPerPixel == presetSpp);
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.46f, 0.84f, 1.0f));
                }
                char pLabel[24]{};
                std::snprintf(pLabel, sizeof(pLabel), "%u##PtPreset%u",
                              static_cast<unsigned>(presetSpp), static_cast<unsigned>(presetSpp));
                if (ImGui::Button(pLabel)) {
                    flushUndo(ctx);
                    if (pt.samplesPerPixel != presetSpp) {
                        ctx.undoStack.pushUndoState(ctx.scene, "Set Path Tracer Samples");
                        pt.samplesPerPixel = presetSpp;
                        mutated = true;
                    }
                }
                if (active) {
                    ImGui::PopStyleColor();
                }
            }
            ImGui::PopStyleVar(2);
        }

        renderSettingsPropertyRow("Sample Pattern");
        if (drawSamplePatternCombo(ctx, pt.samplePattern,
                                   [](scene::Scene& snap, scene::SamplePattern pattern) {
                                       snap.renderSettings().pathTracer.samplePattern = pattern;
                                   })) {
            mutated = true;
        }

        renderSettingsPropertyRow("GI Max Bounces",
                                  "Maximum Monte Carlo path bounce depth for global illumination");
        {
            const uint32_t prevBounces = pt.maxBounces;
            int bounces = clampUintToInt(pt.maxBounces, 1, 32);
            const bool edited = ImGui::SliderInt("##PtBounces", &bounces, 1, 32, "%d",
                                                 ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const uint32_t clamped = static_cast<uint32_t>(std::clamp(bounces, 1, 32));
                if (clamped != pt.maxBounces) {
                    pt.maxBounces = clamped;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit GI Max Bounces", [prevBounces](scene::Scene& snap) {
                snap.renderSettings().pathTracer.maxBounces = prevBounces;
            });
        }

        renderSettingsPropertyRow(
            "Russian Roulette Depth",
            "Bounce depth at which unbiased Russian Roulette termination begins");
        {
            const uint32_t prevRr = pt.russianRouletteDepth;
            int rrDepth = clampUintToInt(pt.russianRouletteDepth, 1, 16);
            const bool edited = ImGui::SliderInt("##PtRrDepth", &rrDepth, 1, 16, "%d",
                                                 ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const uint32_t clamped = static_cast<uint32_t>(std::clamp(rrDepth, 1, 16));
                if (clamped != pt.russianRouletteDepth) {
                    pt.russianRouletteDepth = clamped;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit Russian Roulette Depth", [prevRr](scene::Scene& snap) {
                snap.renderSettings().pathTracer.russianRouletteDepth = prevRr;
            });
        }

        renderSettingsPropertyRow(
            "Firefly Clamp",
            "Indirect-bounce radiance clamp to suppress bright fireflies (0 = Unclamped)");
        {
            const float prevClamp = pt.fireflyClamp;
            float clampVal = sanitizeRenderSettingFloat(pt.fireflyClamp, 0.0f, 100.0f, 4.0f);
            const char* fmt = (clampVal <= 0.0f) ? "0 = Unclamped" : "%.1f";
            const bool edited = ImGui::DragFloat("##PtFireflyClamp", &clampVal, 0.25f, 0.0f, 100.0f,
                                                 fmt, ImGuiSliderFlags_AlwaysClamp);
            bool changed = false;
            if (edited) {
                const float sanitized =
                    sanitizeRenderSettingFloat(clampVal, 0.0f, 100.0f, prevClamp);
                if (sanitized != pt.fireflyClamp) {
                    pt.fireflyClamp = sanitized;
                    changed = true;
                    mutated = true;
                }
            }
            trackLazy(ctx, changed, "Edit Firefly Clamp", [prevClamp](scene::Scene& snap) {
                snap.renderSettings().pathTracer.fireflyClamp = prevClamp;
            });
        }

        renderSettingsPropertyRow("Shadows");
        {
            bool shadows = pt.enableShadows;
            if (ImGui::Checkbox("##PtShadows", &shadows)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene,
                                            shadows ? "Enable Shadows" : "Disable Shadows");
                pt.enableShadows = shadows;
                mutated = true;
            }
        }

        renderSettingsPropertyRow("Reflections");
        {
            bool reflections = pt.enableReflections;
            if (ImGui::Checkbox("##PtReflections", &reflections)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, reflections ? "Enable Reflections"
                                                                   : "Disable Reflections");
                pt.enableReflections = reflections;
                mutated = true;
            }
        }

        renderSettingsPropertyRow("Refractions");
        {
            bool refractions = pt.enableRefractions;
            if (ImGui::Checkbox("##PtRefractions", &refractions)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, refractions ? "Enable Refractions"
                                                                   : "Disable Refractions");
                pt.enableRefractions = refractions;
                mutated = true;
            }
        }

        ImGui::EndTable();
    }

    {
        bool nee = pt.enableNextEventEstimation;
        if (ImGui::Checkbox("Next-Event Estimation (MIS)", &nee)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, nee ? "Enable Next-Event Estimation"
                                                       : "Disable Next-Event Estimation");
            pt.enableNextEventEstimation = nee;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip("Direct light sampling combined with BSDF sampling via Multiple "
                              "Importance Sampling");
        }
    }

    {
        bool hdriIs = pt.enableHdriImportanceSampling;
        if (ImGui::Checkbox("HDRI Importance Sampling", &hdriIs)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, hdriIs ? "Enable HDRI Importance Sampling"
                                                          : "Disable HDRI Importance Sampling");
            pt.enableHdriImportanceSampling = hdriIs;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "2D luminance-weighted CDF sampling of equirectangular HDRI environment maps");
        }
    }

    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawDenoiserSection(RenderSettingsUiContext& ctx, scene::PathTracerSettings& pt,
                                       float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Edge-Preserving Denoiser")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerDenoiseProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Enable Denoise",
            "3x3 firefly despeckler + multi-scale edge-preserving A-Trous bilateral denoiser "
            "applied on render completion");
        {
            bool denoise = pt.enableDenoise;
            if (ImGui::Checkbox("##PtDenoise", &denoise)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, denoise ? "Enable Edge-Preserving Denoise"
                                                               : "Disable Edge-Preserving Denoise");
                pt.enableDenoise = denoise;
                mutated = true;
            }
        }

        if (pt.enableDenoise) {
            renderSettingsPropertyRow(
                "Denoise Strength",
                "Edge-stopping sensitivity (0.5x = subtle/crisp, 1.0x = balanced, 2.0x = "
                "smoother)");
            {
                const float prevStrength = pt.denoiseStrength;
                float strength = sanitizeRenderSettingFloat(pt.denoiseStrength, 0.25f, 2.5f, 1.0f);
                const bool edited = ImGui::SliderFloat("##PtDenoiseStrength", &strength, 0.25f,
                                                       2.5f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(strength, 0.25f, 2.5f, prevStrength);
                    if (sanitized != pt.denoiseStrength) {
                        pt.denoiseStrength = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Denoise Strength",
                          [prevStrength](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.denoiseStrength = prevStrength;
                          });
            }

            renderSettingsPropertyRow(
                "Denoise Passes",
                "Number of multi-scale A-Trous bilateral filter iterations (1-5)");
            {
                const uint32_t prevPasses = pt.denoisePasses;
                int passes = clampUintToInt(pt.denoisePasses, 1, 5);
                const bool edited = ImGui::SliderInt("##PtDenoisePasses", &passes, 1, 5, "%d",
                                                     ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(passes, 1, 5));
                    if (clamped != pt.denoisePasses) {
                        pt.denoisePasses = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Denoise Passes", [prevPasses](scene::Scene& snap) {
                    snap.renderSettings().pathTracer.denoisePasses = prevPasses;
                });
            }
        }

        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

} // namespace

bool drawPathTracerEngineSettingsUi(RenderSettingsUiContext& ctx) {
    scene::PathTracerSettings& pt = ctx.scene.renderSettings().pathTracer;
    const float uiScale = (std::isfinite(ctx.uiScale) && ctx.uiScale > 0.0f) ? ctx.uiScale : 1.0f;
    const float ptLabelW = resolvePathTracerLabelWidth(uiScale);

    ImGui::PushID("PathTracerEngineSettings");
    bool mutated = false;
    mutated |= drawMonteCarloGiSection(ctx, pt, uiScale, ptLabelW);
    mutated |= drawDenoiserSection(ctx, pt, ptLabelW);
    ImGui::PopID();
    return mutated;
}

} // namespace rs::editor
