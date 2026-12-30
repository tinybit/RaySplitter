#include "gfx/backends/opengl/opengl_backend.hpp"
#include "gfx/viewport_backend.hpp"

#include <memory>

namespace rs::gfx {

core::Result<std::unique_ptr<IViewportBackend>> createViewportBackend(BackendType type) {
    switch (type) {
    case BackendType::OpenGL:
        return core::Result<std::unique_ptr<IViewportBackend>>::ok(
            std::make_unique<opengl::OpenGLBackend>());
    case BackendType::Metal:
        return core::Result<std::unique_ptr<IViewportBackend>>::err(
            "Metal backend is planned for Epic 4; use --gfx=opengl");
    case BackendType::Vulkan:
        return core::Result<std::unique_ptr<IViewportBackend>>::err(
            "Vulkan backend is planned for Epic 4; use --gfx=opengl");
    }

    return core::Result<std::unique_ptr<IViewportBackend>>::err(
        "Unsupported graphics backend type; use --gfx=opengl");
}

} // namespace rs::gfx
