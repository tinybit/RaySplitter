#pragma once

#include <SDL3/SDL.h>

namespace rs::gfx {

/// Computes the logical UI scale factor for `window` (1.0 on macOS Retina where points already
/// match logical density; > 1.0 on Windows/Linux HiDPI where pixelDensity == 1.0).
[[nodiscard]] float computeStudioUiScale(SDL_Window* window) noexcept;

/// Applies RaySplitter's dark studio Dear ImGui visual theme scaled by `uiScale` (resets style
/// cleanly so repeated calls on DPI changes never compound ScaleAllSizes).
void applyStudioTheme(float uiScale);

/// Updates style & font scaling dynamically when `SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED` fires.
void updateStudioImGuiScale(SDL_Window* window);

/// Creates the Dear ImGui context and applies shared studio configuration (docking, multi-viewport
/// platform windows, keyboard navigation, HiDPI vector default font, and dark studio theme).
/// Must be called by each concrete IViewportBackend before ImGui_ImplSDL3_InitFor*().
void initStudioImGuiContext(SDL_Window* window);

} // namespace rs::gfx
