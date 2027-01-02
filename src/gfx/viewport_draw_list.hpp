#pragma once

#include "gfx/viewport_types.hpp"
#include "scene/primitive.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <vector>

namespace rs::gfx {

inline constexpr size_t kMaxPreviewLights = 8;

struct LineVertex {
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f};
};

struct PreviewLight {
    bool isDirectional = false;
    glm::vec3 positionOrDirection{0.0f};
    glm::vec3 colorIntensity{0.0f};
};

struct MeshDrawItem {
    scene::PrimitiveType primitive = scene::PrimitiveType::Sphere;
    std::shared_ptr<const scene::TriangleMesh> mesh; // Non-null iff primitive == Mesh
    glm::mat4 modelMatrix{1.0f};
    glm::mat3 normalMatrix{1.0f};
    bool negativeDeterminant = false; // Odd negative scale flips screen-space triangle winding

    glm::vec3 albedo{0.8f};
    glm::vec3 specular{0.25f};
    glm::vec3 emission{0.0f}; // Already scaled by clamped material emissiveStrength
    float shininess = 32.0f;
    bool selected = false;

    std::shared_ptr<const scene::Texture> albedoTexture; // Resolved valid LDR texture (or null)
    bool albedoTextureIsSrgb = false;

    scene::AlphaMode alphaMode = scene::AlphaMode::Opaque;
    float alphaCutoff = 0.5f;
    float opacity = 1.0f;

    glm::vec3 wireframeColor{0.58f, 0.63f, 0.72f};        // Standalone Wireframe shading mode
    glm::vec3 wireframeOverlayColor{0.10f, 0.12f, 0.15f}; // ShadedWireframe overlay pass
};

/// Graphics-API-agnostic per-frame viewport draw list built on the CPU and consumed directly by
/// every IViewportBackend (OpenGL, Metal, Vulkan). Callers should keep a persistent instance across
/// frames so internal vectors retain capacity without per-frame heap allocations.
struct ViewportDrawList {
    uint32_t pixelWidth = 1;
    uint32_t pixelHeight = 1;
    float aspect = 1.0f;
    bool isOrtho = false;

    glm::vec3 cameraPos{0.0f};
    glm::vec3 cameraForward{0.0f, 0.0f, -1.0f};
    glm::vec3 clearColor{0.13f, 0.14f, 0.16f};
    ShadingMode shadingMode = ShadingMode::Shaded;

    std::array<PreviewLight, kMaxPreviewLights> lights{};
    uint32_t lightCount = 0;

    std::vector<MeshDrawItem> meshItems;
    std::vector<LineVertex> backgroundLines;    // Orthographic grid drawn behind all 3D geometry
    std::vector<LineVertex> overlayLines;       // Perspective grid, light gizmos, camera frustum
    std::vector<LineVertex> selectionCageLines; // Thick Maya-style parametric selection cages

    void clear() noexcept {
        lightCount = 0;
        meshItems.clear();
        backgroundLines.clear();
        overlayLines.clear();
        selectionCageLines.clear();
    }
};

/// Populates `out` with all lights, visible meshes, grids, gizmos, camera frustum, and parametric
/// selection cages for a single viewport render pass. Pure CPU — zero GPU/SDL/ImGui calls.
void buildViewportDrawList(const scene::Scene& scene, const ViewportRenderRequest& request,
                           ViewportDrawList& out);

} // namespace rs::gfx
