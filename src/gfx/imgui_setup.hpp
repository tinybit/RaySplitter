#pragma once

#include <SDL3/SDL.h>

namespace rs::gfx {

/// Applies RaySplitter's dark studio Dear ImGui visual theme scaled by `uiScale`.
void applyStudioTheme(float uiScale);

/// Creates the Dear ImGui context and applies shared studio configuration (docking, multi-viewport
/// platform windows, keyboard navigation, HiDPI vector default font, and dark studio theme).
/// Must be called by each concrete IViewportBackend before ImGui_ImplSDL3_InitFor*().
void initStudioImGuiContext(SDL_Window* window);

} // namespace rs::gfx
