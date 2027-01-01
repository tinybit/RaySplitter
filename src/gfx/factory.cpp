#include "gfx/viewport_backend.hpp"

#if defined(RS_HAS_METAL_VIEWPORT) && RS_HAS_METAL_VIEWPORT
#include "gfx/backends/metal/metal_backend.hpp"
#endif

#include <memory>

namespace rs::gfx {

namespace opengl {
[[nodiscard]] std::unique_ptr<IViewportBackend> createOpenGLBackend();
}

core::Result<std::unique_ptr<IViewportBackend>> createViewportBackend(BackendType type) {
    switch (type) {
    case BackendType::OpenGL:
        return core::Result<std::unique_ptr<IViewportBackend>>::ok(opengl::createOpenGLBackend());
    case BackendType::Metal:
#if defined(RS_HAS_METAL_VIEWPORT) && RS_HAS_METAL_VIEWPORT
        return core::Result<std::unique_ptr<IViewportBackend>>::ok(
            std::make_unique<metal::MetalBackend>());
#else
        return core::Result<std::unique_ptr<IViewportBackend>>::err(
            "Apple Metal viewport backend is only available on macOS; use --gfx=opengl");
#endif
    case BackendType::Vulkan:
        return core::Result<std::unique_ptr<IViewportBackend>>::err(
            "Vulkan viewport backend is planned for a future milestone; use --gfx=opengl");
    }

    return core::Result<std::unique_ptr<IViewportBackend>>::err(
        "Unsupported graphics backend type; use --gfx=opengl");
}

} // namespace rs::gfx
