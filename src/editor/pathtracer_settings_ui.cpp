#include "editor/render_settings_ui.hpp"
#include "render/denoiser.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <glm/gtc/type_ptr.hpp>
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
            "RR Depth", "Bounce depth at which unbiased Russian Roulette termination begins");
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
    if (!ImGui::CollapsingHeader("Denoiser (SVGF / Neural)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerDenoiseProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Enable Denoise", "Post-render denoising using G-Buffer albedo & world-normal guides "
                              "(built-in SVGF, native Apple MetalFX, or optional Intel OIDN)");
        {
            bool denoise = pt.enableDenoise;
            if (ImGui::Checkbox("##PtDenoise", &denoise)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, denoise ? "Enable Path Tracer Denoise"
                                                               : "Disable Path Tracer Denoise");
                pt.enableDenoise = denoise;
                mutated = true;
            }
        }

        if (pt.enableDenoise) {
            constexpr std::array<scene::DenoiserBackend, 3> kBackends = {
                scene::DenoiserBackend::Svgf,
                scene::DenoiserBackend::MetalFx,
                scene::DenoiserBackend::Oidn,
            };
            const bool selectedAvailable = render::isDenoiserBackendAvailable(pt.denoiserBackend);
            const std::string_view currentLabel =
                render::denoiserBackendDisplayName(pt.denoiserBackend);

            renderSettingsPropertyRow(
                "Denoiser Backend",
                "Select built-in zero-dependency SVGF or a neural denoiser backend "
                "(unavailable backends fall back gracefully to SVGF)");
            {
                if (ImGui::BeginCombo("##PtDenoiserBackend", currentLabel.data())) {
                    for (const scene::DenoiserBackend b : kBackends) {
                        const bool avail = render::isDenoiserBackendAvailable(b);
                        const bool isSelected = (pt.denoiserBackend == b);
                        char itemLabel[96]{};
                        if (avail) {
                            std::snprintf(itemLabel, sizeof(itemLabel), "%s",
                                          render::denoiserBackendDisplayName(b).data());
                        } else {
                            std::snprintf(itemLabel, sizeof(itemLabel), "%s [Unavailable -> SVGF]",
                                          render::denoiserBackendDisplayName(b).data());
                        }
                        if (ImGui::Selectable(itemLabel, isSelected)) {
                            if (pt.denoiserBackend != b) {
                                flushUndo(ctx);
                                ctx.undoStack.pushUndoState(ctx.scene, "Change Denoiser Backend");
                                pt.denoiserBackend = b;
                                mutated = true;
                            }
                        }
                        if (isSelected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
            }

            if (pt.denoiserBackend == scene::DenoiserBackend::Svgf || !selectedAvailable) {
                renderSettingsPropertyRow(
                    "Denoise Strength",
                    "SVGF edge-stopping sensitivity (0.5x = subtle/crisp, 1.0x = balanced, "
                    "2.0x = smoother)");
                {
                    const float prevStrength = pt.denoiseStrength;
                    float strength =
                        sanitizeRenderSettingFloat(pt.denoiseStrength, 0.25f, 2.5f, 1.0f);
                    const bool edited =
                        ImGui::SliderFloat("##PtDenoiseStrength", &strength, 0.25f, 2.5f, "%.2fx",
                                           ImGuiSliderFlags_AlwaysClamp);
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
                    "Number of multi-scale SVGF A-Trous bilateral filter iterations (1-5)");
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
                    trackLazy(ctx, changed, "Edit Denoise Passes",
                              [prevPasses](scene::Scene& snap) {
                                  snap.renderSettings().pathTracer.denoisePasses = prevPasses;
                              });
                }
            }
        }

        ImGui::EndTable();
    }
    if (pt.enableDenoise && !render::isDenoiserBackendAvailable(pt.denoiserBackend)) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("Selected neural backend is unavailable on this host; renders fall "
                           "back automatically to SVGF.");
        ImGui::PopStyleColor();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] glm::vec3 sanitizeVolumeScatterAlbedo(const glm::vec3& color,
                                                    const glm::vec3& fallback) noexcept {
    return glm::vec3{
        sanitizeRenderSettingFloat(color.r, 0.0f, 0.99f, fallback.r),
        sanitizeRenderSettingFloat(color.g, 0.0f, 0.99f, fallback.g),
        sanitizeRenderSettingFloat(color.b, 0.0f, 0.99f, fallback.b),
    };
}

[[nodiscard]] bool drawVolumetricSection(RenderSettingsUiContext& ctx,
                                         scene::PathTracerSettings& pt, float uiScale,
                                         float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Volumetric Scattering (Delta/Ratio Tracking)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    const bool fogEnabled = ctx.scene.renderSettings().enableFog;
    const float indentPx = std::round(14.0f * uiScale);

    ImGui::BeginDisabled(!fogEnabled);
    {
        bool volFog = pt.enableVolumetricFog;
        if (ImGui::Checkbox("Enable Volumetric Path Tracing", &volFog)) {
            flushUndo(ctx);
            ctx.undoStack.pushUndoState(ctx.scene, volFog ? "Enable Volumetric Path Tracing"
                                                          : "Disable Volumetric Path Tracing");
            pt.enableVolumetricFog = volFog;
            mutated = true;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                 ImGuiHoveredFlags_DelayShort)) {
            ImGui::SetTooltip(
                "Unbiased delta/ratio tracking through participating media (uses Atmosphere Fog "
                "Density as majorant extinction).");
        }
    }
    ImGui::EndDisabled();

    if (!fogEnabled) {
        ImGui::Indent(indentPx);
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped(
            "Enable Distance Fog in Atmosphere below to activate volumetric path tracing "
            "(uses Atmosphere Fog Density as majorant extinction).");
        ImGui::PopStyleColor();
        ImGui::Unindent(indentPx);
    } else if (pt.enableVolumetricFog) {
        if (ctx.scene.renderSettings().fogDensity <= 0.0f) {
            ImGui::Indent(indentPx);
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped(
                "Atmosphere Fog Density is 0 — raise Fog Density below to set majorant "
                "extinction.");
            ImGui::PopStyleColor();
            ImGui::Unindent(indentPx);
        }

        if (beginRenderSettingsTable("##PathTracerVolumetricProps", ptLabelW)) {
            renderSettingsPropertyRow(
                "Scatter Albedo",
                "Single-scattering albedo per RGB channel [0, 0.99] (higher = brighter multiple "
                "scattering; values below 1 absorb energy)");
            {
                const glm::vec3 prevAlbedo = pt.volumeScatterAlbedo;
                glm::vec3 albedo = sanitizeVolumeScatterAlbedo(pt.volumeScatterAlbedo,
                                                               glm::vec3{0.85f, 0.88f, 0.92f});
                const bool edited =
                    ImGui::ColorEdit3("##PtVolumeScatterAlbedo", glm::value_ptr(albedo));
                bool changed = false;
                if (edited) {
                    const glm::vec3 sanitized = sanitizeVolumeScatterAlbedo(albedo, prevAlbedo);
                    if (sanitized != pt.volumeScatterAlbedo) {
                        pt.volumeScatterAlbedo = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Scatter Albedo",
                          [prevAlbedo](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.volumeScatterAlbedo = prevAlbedo;
                          });
            }

            renderSettingsPropertyRow(
                "Anisotropy (g)",
                "Henyey-Greenstein phase asymmetry (-0.9 back-scatter, 0 isotropic, +0.9 "
                "forward-scatter)");
            {
                const float prevAniso = pt.volumeAnisotropy;
                float aniso = sanitizeRenderSettingFloat(pt.volumeAnisotropy, -0.9f, 0.9f, 0.55f);
                const bool edited = ImGui::SliderFloat("##PtVolumeAnisotropy", &aniso, -0.9f, 0.9f,
                                                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(aniso, -0.9f, 0.9f, prevAniso);
                    if (sanitized != pt.volumeAnisotropy) {
                        pt.volumeAnisotropy = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Anisotropy", [prevAniso](scene::Scene& snap) {
                    snap.renderSettings().pathTracer.volumeAnisotropy = prevAniso;
                });
            }

            renderSettingsPropertyRow(
                "Height Falloff",
                "Exponential vertical density decay rate in m^-1 (0 = homogeneous medium)");
            {
                const float prevFalloff = pt.volumeHeightFalloff;
                float falloff =
                    sanitizeRenderSettingFloat(pt.volumeHeightFalloff, 0.0f, 5.0f, 0.0f);
                const bool edited =
                    ImGui::DragFloat("##PtVolumeHeightFalloff", &falloff, 0.02f, 0.0f, 5.0f,
                                     "%.2f /m", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(falloff, 0.0f, 5.0f, prevFalloff);
                    if (sanitized != pt.volumeHeightFalloff) {
                        pt.volumeHeightFalloff = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Height Falloff",
                          [prevFalloff](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.volumeHeightFalloff = prevFalloff;
                          });
            }

            renderSettingsPropertyRow(
                "Base Height", "Reference world Y height in meters where fog reaches full density");
            {
                const float prevBaseHeight = pt.volumeBaseHeight;
                float baseHeight =
                    sanitizeRenderSettingFloat(pt.volumeBaseHeight, -1000.0f, 1000.0f, 0.0f);
                const bool edited =
                    ImGui::DragFloat("##PtVolumeBaseHeight", &baseHeight, 0.1f, -100.0f, 100.0f,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(baseHeight, -100.0f, 100.0f, prevBaseHeight);
                    if (sanitized != pt.volumeBaseHeight) {
                        pt.volumeBaseHeight = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Base Height",
                          [prevBaseHeight](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.volumeBaseHeight = prevBaseHeight;
                          });
            }

            renderSettingsPropertyRow(
                "Noise Strength",
                "3D fBm heterogeneous density modulation strength (0 = smooth, 1 = wispy/cloudy)");
            {
                const float prevNoiseStrength = pt.volumeNoiseStrength;
                float noiseStrength =
                    sanitizeRenderSettingFloat(pt.volumeNoiseStrength, 0.0f, 1.0f, 0.0f);
                const bool edited =
                    ImGui::SliderFloat("##PtVolumeNoiseStrength", &noiseStrength, 0.0f, 1.0f,
                                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(noiseStrength, 0.0f, 1.0f, prevNoiseStrength);
                    if (sanitized != pt.volumeNoiseStrength) {
                        pt.volumeNoiseStrength = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Noise Strength",
                          [prevNoiseStrength](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.volumeNoiseStrength =
                                  prevNoiseStrength;
                          });
            }

            renderSettingsPropertyRow("Noise Scale",
                                      "Spatial frequency of 3D fBm density noise in m^-1");
            {
                const float prevNoiseScale = pt.volumeNoiseScale;
                float noiseScale =
                    sanitizeRenderSettingFloat(pt.volumeNoiseScale, 0.01f, 50.0f, 0.5f);
                const bool edited =
                    ImGui::DragFloat("##PtVolumeNoiseScale", &noiseScale, 0.05f, 0.05f, 20.0f,
                                     "%.2f /m", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(noiseScale, 0.05f, 20.0f, prevNoiseScale);
                    if (sanitized != pt.volumeNoiseScale) {
                        pt.volumeNoiseScale = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Volume Noise Scale",
                          [prevNoiseScale](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.volumeNoiseScale = prevNoiseScale;
                          });
            }

            renderSettingsPropertyRow(
                "Max Volume Bounces",
                "Maximum multiple-scattering volume bounce events per path (1-16)");
            {
                const uint32_t prevVolBounces = pt.maxVolumeBounces;
                int volBounces = clampUintToInt(pt.maxVolumeBounces, 1, 16);
                const bool edited = ImGui::SliderInt("##PtMaxVolumeBounces", &volBounces, 1, 16,
                                                     "%d", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(volBounces, 1, 16));
                    if (clamped != pt.maxVolumeBounces) {
                        pt.maxVolumeBounces = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Max Volume Bounces",
                          [prevVolBounces](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.maxVolumeBounces = prevVolBounces;
                          });
            }

            ImGui::EndTable();
        }
    }

    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawCausticsSection(RenderSettingsUiContext& ctx, scene::PathTracerSettings& pt,
                                       float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Refractive & Reflective Caustics (Photon Map)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerCausticsProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Enable Caustics",
            "Trace forward caustic photon map through refractive glass and glossy/mirror metals "
            "and gather SDS caustics on diffuse/rough receivers");
        {
            bool caustics = pt.enableCaustics;
            if (ImGui::Checkbox("##PtCaustics", &caustics)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene,
                                            caustics ? "Enable Caustics" : "Disable Caustics");
                pt.enableCaustics = caustics;
                mutated = true;
            }
        }

        if (pt.enableCaustics) {
            renderSettingsPropertyRow(
                "Photon Count",
                "Forward caustic photons emitted per render (drag 1000-1000000, Ctrl+Click up to "
                "2000000)");
            {
                const uint32_t prevPhotons = pt.causticPhotonCount;
                int photonCount = clampUintToInt(pt.causticPhotonCount, 1000, 2000000);
                const bool edited = ImGui::DragInt("##PtCausticPhotonCount", &photonCount, 1000.0f,
                                                   1000, 1000000, "%d", ImGuiSliderFlags_None);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped =
                        static_cast<uint32_t>(std::clamp(photonCount, 1000, 2000000));
                    if (clamped != pt.causticPhotonCount) {
                        pt.causticPhotonCount = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Caustic Photon Count",
                          [prevPhotons](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.causticPhotonCount = prevPhotons;
                          });
            }

            renderSettingsPropertyRow(
                "Gather Radius (m)",
                "Cone-filtered photon gather radius in meters (drag 0.005-1.0, Ctrl+Click up to "
                "2.0; smaller = sharper caustics, larger = smoother)");
            {
                const float prevRadius = pt.causticGatherRadius;
                float radius =
                    sanitizeRenderSettingFloat(pt.causticGatherRadius, 0.005f, 2.0f, 0.08f);
                const bool edited = ImGui::DragFloat("##PtCausticGatherRadius", &radius, 0.005f,
                                                     0.005f, 1.0f, "%.3f m", ImGuiSliderFlags_None);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(radius, 0.005f, 2.0f, prevRadius);
                    if (sanitized != pt.causticGatherRadius) {
                        pt.causticGatherRadius = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Caustic Gather Radius",
                          [prevRadius](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.causticGatherRadius = prevRadius;
                          });
            }

            renderSettingsPropertyRow(
                "Caustic Intensity",
                "Physical radiance multiplier for gathered caustics (1.0 = physically unbiased, "
                "slider 0.0-3.0, Ctrl+Click up to 5.0)");
            {
                const float prevIntensity = pt.causticIntensity;
                float intensity = sanitizeRenderSettingFloat(pt.causticIntensity, 0.0f, 5.0f, 1.0f);
                const bool edited = ImGui::SliderFloat("##PtCausticIntensity", &intensity, 0.0f,
                                                       3.0f, "%.2fx", ImGuiSliderFlags_None);
                bool changed = false;
                if (edited) {
                    const float sanitized =
                        sanitizeRenderSettingFloat(intensity, 0.0f, 5.0f, prevIntensity);
                    if (sanitized != pt.causticIntensity) {
                        pt.causticIntensity = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Caustic Intensity",
                          [prevIntensity](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.causticIntensity = prevIntensity;
                          });
            }
        }

        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawRestirDiSection(RenderSettingsUiContext& ctx, scene::PathTracerSettings& pt,
                                       float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("ReSTIR DI (Many-Light Reservoir Resampling)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerRestirDiProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Enable ReSTIR DI",
            "Spatiotemporal Resampled Importance Sampling for direct lighting across many "
            "analytic & emissive lights");
        {
            bool restir = pt.enableRestirDi;
            if (ImGui::Checkbox("##PtRestirDi", &restir)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene,
                                            restir ? "Enable ReSTIR DI" : "Disable ReSTIR DI");
                pt.enableRestirDi = restir;
                mutated = true;
            }
        }

        if (pt.enableRestirDi) {
            renderSettingsPropertyRow(
                "RIS Candidates (M)",
                "Initial Resampled Importance Sampling light candidates evaluated per pixel "
                "(4-64; higher = better light selection in many-light scenes)");
            {
                const uint32_t prevCandidates = pt.restirCandidates;
                int candidates = clampUintToInt(pt.restirCandidates, 4, 64);
                const bool edited = ImGui::SliderInt("##PtRestirCandidates", &candidates, 4, 64,
                                                     "%d", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(candidates, 4, 64));
                    if (clamped != pt.restirCandidates) {
                        pt.restirCandidates = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit ReSTIR RIS Candidates",
                          [prevCandidates](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.restirCandidates = prevCandidates;
                          });
            }

            renderSettingsPropertyRow(
                "Spatial Reuse Passes",
                "Unbiased spatial neighbor reservoir reuse iterations (0 = RIS only, 1-3 = "
                "multi-pass spatial sharing)");
            {
                const uint32_t prevPasses = pt.restirSpatialPasses;
                int passes = clampUintToInt(pt.restirSpatialPasses, 0, 3);
                const bool edited = ImGui::SliderInt("##PtRestirSpatialPasses", &passes, 0, 3, "%d",
                                                     ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(passes, 0, 3));
                    if (clamped != pt.restirSpatialPasses) {
                        pt.restirSpatialPasses = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit ReSTIR Spatial Reuse Passes",
                          [prevPasses](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.restirSpatialPasses = prevPasses;
                          });
            }
        }

        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    return mutated;
}

[[nodiscard]] bool drawPathGuidingSection(RenderSettingsUiContext& ctx,
                                          scene::PathTracerSettings& pt, float ptLabelW) {
    bool mutated = false;
    if (!ImGui::CollapsingHeader("Online Path Guiding (Indirect GI)")) {
        return false;
    }

    ImGui::BeginDisabled(ctx.isRendering);
    if (beginRenderSettingsTable("##PathTracerPathGuidingProps", ptLabelW)) {
        renderSettingsPropertyRow(
            "Enable Path Guiding",
            "Online spatial-hash octahedral radiance field guiding for occluded indirect global "
            "illumination");
        {
            bool pathGuiding = pt.enablePathGuiding;
            if (ImGui::Checkbox("##PtPathGuiding", &pathGuiding)) {
                flushUndo(ctx);
                ctx.undoStack.pushUndoState(ctx.scene, pathGuiding ? "Enable Path Guiding"
                                                                   : "Disable Path Guiding");
                pt.enablePathGuiding = pathGuiding;
                mutated = true;
            }
        }

        if (pt.enablePathGuiding) {
            renderSettingsPropertyRow(
                "Guiding Probability",
                "MIS sampling probability for guided indirect directions (0.10-0.85; preserves at "
                "least a 15% BSDF sampling floor)");
            {
                const float prevProb = pt.guidingProbability;
                float prob = sanitizeRenderSettingFloat(pt.guidingProbability, 0.1f, 0.85f, 0.5f);
                const bool edited = ImGui::SliderFloat("##PtGuidingProbability", &prob, 0.10f,
                                                       0.85f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const float sanitized = sanitizeRenderSettingFloat(prob, 0.1f, 0.85f, prevProb);
                    if (sanitized != pt.guidingProbability) {
                        pt.guidingProbability = sanitized;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Path Guiding Probability",
                          [prevProb](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.guidingProbability = prevProb;
                          });
            }

            renderSettingsPropertyRow(
                "Training Budget",
                "Pre-pass training sample budget multiplier (1-16; higher = denser directional "
                "radiance estimates before final rendering)");
            {
                const uint32_t prevTraining = pt.guidingTrainingSpp;
                int trainingSpp = clampUintToInt(pt.guidingTrainingSpp, 1, 16);
                const bool edited = ImGui::SliderInt("##PtGuidingTrainingSpp", &trainingSpp, 1, 16,
                                                     "%d", ImGuiSliderFlags_AlwaysClamp);
                bool changed = false;
                if (edited) {
                    const uint32_t clamped = static_cast<uint32_t>(std::clamp(trainingSpp, 1, 16));
                    if (clamped != pt.guidingTrainingSpp) {
                        pt.guidingTrainingSpp = clamped;
                        changed = true;
                        mutated = true;
                    }
                }
                trackLazy(ctx, changed, "Edit Path Guiding Training Budget",
                          [prevTraining](scene::Scene& snap) {
                              snap.renderSettings().pathTracer.guidingTrainingSpp = prevTraining;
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
    mutated |= drawVolumetricSection(ctx, pt, uiScale, ptLabelW);
    mutated |= drawCausticsSection(ctx, pt, ptLabelW);
    mutated |= drawRestirDiSection(ctx, pt, ptLabelW);
    mutated |= drawPathGuidingSection(ctx, pt, ptLabelW);
    mutated |= drawDenoiserSection(ctx, pt, ptLabelW);
    ImGui::PopID();
    return mutated;
}

} // namespace rs::editor
