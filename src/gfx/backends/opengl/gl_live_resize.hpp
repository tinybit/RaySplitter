#pragma once

#include <SDL3/SDL.h>

namespace rs::gfx::opengl {

/// Configures native OS window backing properties to prevent rubber-band stretching/squashing
/// during interactive live window resize (active on macOS Cocoa; no-op elsewhere).
void configureWindowForLiveResize(SDL_Window* window) noexcept;

/// Flushes any pending OS OpenGL drawable surface resize on the current context BEFORE rendering
/// a frame (fixes macOS SDL3 deferred NSOpenGLContext updates that otherwise happen after swap).
void flushCurrentGlContextUpdate() noexcept;

} // namespace rs::gfx::opengl
