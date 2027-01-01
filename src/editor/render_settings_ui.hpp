#pragma once

#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <functional>
#include <string_view>

namespace rs::editor {

/// Lightweight UI & undo-coalescing context passed by RenderPanel to modular per-engine settings
/// drawers so each engine family owns its own self-contained ImGui layout with zero cross-engine
/// conditionals.
struct RenderSettingsUiContext {
    scene::Scene& scene;
    scene::UndoStack& undoStack;
    std::string_view engineId;
    bool isRendering = false;
    float uiScale = 1.0f;
    std::function<void()> flushPendingUndo;
    std::function<void(bool editedThisFrame, const char* label,
                       std::function<void(scene::Scene&)> restorePrevFn)>
        trackLazyUndo;
};

/// Shared two-column ImGui property-table helpers for modular render settings sections.
[[nodiscard]] bool beginRenderSettingsTable(const char* id, float labelWidthPx);
void renderSettingsPropertyRow(const char* label, const char* tooltip = nullptr);
[[nodiscard]] float sanitizeRenderSettingFloat(float value, float minVal, float maxVal,
                                               float fallback) noexcept;
[[nodiscard]] bool
drawSamplePatternCombo(RenderSettingsUiContext& ctx, scene::SamplePattern& field,
                       const std::function<void(scene::Scene&, scene::SamplePattern)>& setOnScene);

/// Self-contained Render Settings UI exclusively for Whitted & Distributed (1984) engines.
/// Returns true if any field in `ctx.scene.renderSettings().whitted` was mutated.
[[nodiscard]] bool drawWhittedEngineSettingsUi(RenderSettingsUiContext& ctx);

/// Self-contained Render Settings UI exclusively for Monte Carlo PBR Path Tracer engines.
/// Returns true if any field in `ctx.scene.renderSettings().pathTracer` was mutated.
[[nodiscard]] bool drawPathTracerEngineSettingsUi(RenderSettingsUiContext& ctx);

} // namespace rs::editor
