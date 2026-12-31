#include "gfx/backends/opengl/gl_live_resize.hpp"

namespace rs::gfx::opengl {

void configureWindowForLiveResize(SDL_Window* /*window*/) noexcept {}

void flushCurrentGlContextUpdate() noexcept {}

} // namespace rs::gfx::opengl
