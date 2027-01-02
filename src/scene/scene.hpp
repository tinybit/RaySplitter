#pragma once

#include "core/ids.hpp"
#include "core/math.hpp"
#include "scene/camera.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

namespace rs::scene {

struct SceneObject {
    core::ObjectId id{};
    std::string name = "Object";
    std::string groupName; // Optional collapsible Hierarchy group (e.g. multi-part imported model)
    PrimitiveType primitive = PrimitiveType::Sphere;
    core::MeshId meshId{}; // Valid when primitive == PrimitiveType::Mesh
    core::Transform transform{};
    core::MaterialId materialId{};
    bool visible = true;

    [[nodiscard]] bool operator==(const SceneObject&) const noexcept = default;
};

enum class SamplePattern {
    R2QuasiRandom, // Modern Cranley-Patterson shifted R2 low-discrepancy sequence
    Stratified,    // Jittered NxN sub-pixel strata
    UniformGrid,   // Deterministic uniform sub-pixel MSAA grid
    Random,        // Pure PCG Monte Carlo sub-pixel sampling
};

/// Pluggable Path Tracer denoiser backend (Issue #83).
enum class DenoiserBackend : uint8_t {
    Svgf = 0, // Built-in zero-dependency SVGF variance-guided A-Trous joint-bilateral (default)
    MetalFx =
        1, // Native Apple MetalFX neural denoiser (macOS 26+ Apple Silicon; falls back to SVGF)
    Oidn =
        2, // Optional Intel Open Image Denoise (when built with RS_ENABLE_OIDN; falls back to SVGF)
};

enum class ReconstructionFilter {
    Mitchell,       // Mitchell-Netravali (B=1/3, C=1/3): cinema-grade crisp edges
    BlackmanHarris, // Smooth, zero-ringing modern filter (Cycles default)
    Gaussian,       // Soft photographic falloff
    Tent,           // Fast linear triangle filter
    Box,            // Classic unweighted pixel average
};

/// Settings exclusive to the Whitted & Distributed (Cook-Porter-Carpenter 1984) ray-tracing
/// engines. Kept separate from PathTracerSettings so switching engines preserves independent
/// sample budgets, shading toggles, and Distributed Ray Tracing options.
struct WhittedSettings {
    uint32_t samplesPerPixel = 16;
    uint32_t maxDepth = 5;
    SamplePattern samplePattern = SamplePattern::R2QuasiRandom;
    ReconstructionFilter reconstructionFilter = ReconstructionFilter::Mitchell;
    float filterRadius = 1.5f;
    bool adaptiveSampling = true;
    uint32_t minAdaptiveSamples = 4;
    float adaptiveThreshold = 0.015f;
    bool showSampleHeatmap = false;
    float ambientStrength = 0.12f;
    bool enableShadows = true;
    bool enableReflections = true;
    bool enableRefractions = true;

    // Distributed Ray Tracing (Cook-Porter-Carpenter 1984) extensions (zero diffuse GI recursion)
    bool enableSoftShadows = true;       // Jitter shadow rays over light radius / area / sun disk
    bool enableGlossyReflRefr = false;   // Roughness-distributed reflection & frosted glass cones
    bool enableAmbientOcclusion = false; // Short-range ray-traced contact AO (no diffuse bounces)
    float aoRadius = 1.5f;               // [0.05, 50] meters
    float aoStrength = 0.65f;            // [0, 1] ambient occlusion darkening weight
    uint32_t aoSamples = 2u;             // [1, 16] hemisphere occlusion rays per primary hit
    bool enableVolumetricFog = false;    // Single-scattering god-rays along primary fog rays
    float fogAnisotropy = 0.55f;         // [-0.9, 0.9] Henyey-Greenstein phase asymmetry g
    float fogScatterStrength = 1.0f;     // [0, 10] volumetric in-scattering radiance multiplier
    uint32_t fogSteps = 24u;             // [4, 128] stratified ray-march steps per primary ray

    [[nodiscard]] bool operator==(const WhittedSettings&) const noexcept = default;
};

/// Settings exclusive to the Monte Carlo PBR Path Tracer engines.
struct PathTracerSettings {
    uint32_t samplesPerPixel = 64;
    SamplePattern samplePattern = SamplePattern::R2QuasiRandom;
    uint32_t maxBounces = 8;
    uint32_t russianRouletteDepth = 3;
    float fireflyClamp = 4.0f; // Indirect-bounce radiance clamp (0 = unclamped)
    bool enableShadows = true;
    bool enableReflections = true;
    bool enableRefractions = true;
    bool enableNextEventEstimation = true;
    bool enableHdriImportanceSampling = true;
    bool enableDenoise = false;
    DenoiserBackend denoiserBackend = DenoiserBackend::Svgf;
    float denoiseStrength = 1.0f; // [0.25, 2.5] edge-stopping multiplier (1.0 = balanced)
    uint32_t denoisePasses = 3u;  // [1, 5] multi-scale A-Trous bilateral iterations

    // Unbiased Volumetric Path Tracing (Delta / Ratio Tracking — Issue #79)
    // Active when shared `RenderSettings::enableFog && fogDensity > 0` and `enableVolumetricFog`.
    bool enableVolumetricFog = false;
    glm::vec3 volumeScatterAlbedo{0.85f, 0.88f, 0.92f}; // [0, 0.99] single-scattering albedo
    float volumeAnisotropy = 0.55f;                     // [-0.9, 0.9] Henyey-Greenstein g
    float volumeHeightFalloff = 0.0f;                   // [0, 5] m^-1 exponential Y decay (0=homog)
    float volumeBaseHeight = 0.0f;                      // [-1000, 1000] reference Y height
    float volumeNoiseStrength = 0.0f;                   // [0, 1] 3D fBm heterogeneous modulation
    float volumeNoiseScale = 0.5f;                      // [0.01, 50] spatial frequency (m^-1)
    uint32_t maxVolumeBounces = 4u;                     // [1, 16] max volume scatter events/path

    // Refractive & Reflective Caustics Transport (Caustic Photon Map — Issue #80)
    bool enableCaustics = false;
    uint32_t causticPhotonCount = 100000u; // [1000, 2000000] forward caustic photons traced
    float causticGatherRadius = 0.08f;     // [0.005, 2.0] meters cone-filter gather radius
    float causticIntensity = 1.0f;         // [0.0, 5.0] physical multiplier (1.0 = unbiased)

    // ReSTIR DI Direct-Lighting Reservoir Resampling (Issue #81)
    bool enableRestirDi = false;
    uint32_t restirCandidates = 16u;   // [4, 64] initial RIS light candidates M per pixel
    uint32_t restirSpatialPasses = 1u; // [0, 3] unbiased spatial neighbor reuse iterations

    // Online Directional Path Guiding (Spatial-Hash Octahedral Radiance Field — Issue #82)
    bool enablePathGuiding = false;
    float guidingProbability = 0.5f;  // [0.1, 0.85] MIS guiding mix (BSDF floor >= 15%)
    uint32_t guidingTrainingSpp = 4u; // [1, 16] pre-pass training budget multiplier

    [[nodiscard]] bool operator==(const PathTracerSettings&) const noexcept = default;
};

struct RenderSettings {
    // Shared output resolution, lens DoF, world environment, distance fog, tone mapping & CPU cap
    // (applies identically to every render engine).
    uint32_t width = 3840;
    uint32_t height = 2160;
    glm::vec3 backgroundColor{0.08f, 0.09f, 0.11f};

    bool enableDof = false;
    float aperture = 0.08f;
    float focusDistance = 7.5f;

    bool useSkyGradient = true;
    core::TextureId environmentTextureId{}; // Optional equirectangular HDRI / environment map
    float environmentIntensity = 1.0f;
    float environmentRotationDeg = 0.0f;

    bool enableFog = false;
    float fogDensity = 0.04f;
    glm::vec3 fogColor{0.10f, 0.12f, 0.16f};

    float exposure = 1.0f;
    bool acesToneMap = true;
    uint32_t threadCount = 0; // 0 = auto (hardware_concurrency)

    // Modular engine-specific settings (switching engines preserves both cleanly).
    WhittedSettings whitted{};
    PathTracerSettings pathTracer{};

    [[nodiscard]] float aspectRatio() const noexcept {
        return height > 0 ? static_cast<float>(width) / static_cast<float>(height) : 16.0f / 9.0f;
    }

    [[nodiscard]] bool operator==(const RenderSettings&) const noexcept = default;
};

/// Pure-data 3D scene owned by value. Zero GPU or UI dependencies.
/// Cheaply copyable for UndoStack snapshots and Epic 2 immutable render snapshots.
class Scene {
public:
    Scene();

    /// Creates a pleasant starter scene (ground plane, spheres, box, cylinder, cone, key+fill
    /// lights).
    [[nodiscard]] static Scene createDefaultScene();

    // Object CRUD
    core::ObjectId addObject(PrimitiveType primitive, std::string name = {},
                             core::Transform transform = {}, core::MaterialId materialId = {});
    core::ObjectId addMeshObject(core::MeshId meshId, std::string name = {},
                                 core::Transform transform = {}, core::MaterialId materialId = {});
    core::ObjectId addObjectWithId(SceneObject object);
    bool removeObject(core::ObjectId id);
    core::ObjectId duplicateObject(core::ObjectId id);

    [[nodiscard]] SceneObject* findObject(core::ObjectId id) noexcept;
    [[nodiscard]] const SceneObject* findObject(core::ObjectId id) const noexcept;
    [[nodiscard]] const std::vector<SceneObject>& objects() const noexcept { return m_objects; }
    [[nodiscard]] std::vector<SceneObject>& objects() noexcept { return m_objects; }

    // Mesh Asset CRUD (shared immutable assets for O(1) undo/instancing)
    core::MeshId addMesh(TriangleMesh mesh);
    core::MeshId addMeshWithId(std::shared_ptr<const TriangleMesh> mesh);
    bool removeMesh(core::MeshId id);
    [[nodiscard]] std::shared_ptr<const TriangleMesh> findMesh(core::MeshId id) const noexcept;
    [[nodiscard]] const std::vector<std::shared_ptr<const TriangleMesh>>& meshes() const noexcept {
        return m_meshes;
    }

    // Texture Asset CRUD (shared immutable LDR/HDR images)
    core::TextureId addTexture(Texture texture);
    core::TextureId addTextureWithId(std::shared_ptr<const Texture> texture);
    bool removeTexture(core::TextureId id);
    [[nodiscard]] std::shared_ptr<const Texture> findTexture(core::TextureId id) const noexcept;
    [[nodiscard]] const std::vector<std::shared_ptr<const Texture>>& textures() const noexcept {
        return m_textures;
    }

    // Material CRUD
    core::MaterialId addMaterial(Material material);
    core::MaterialId addMaterialWithId(Material material);
    bool removeMaterial(core::MaterialId id);
    [[nodiscard]] Material* findMaterial(core::MaterialId id) noexcept;
    [[nodiscard]] const Material* findMaterial(core::MaterialId id) const noexcept;
    [[nodiscard]] const Material& resolveMaterial(core::MaterialId id) const noexcept;
    [[nodiscard]] const std::vector<Material>& materials() const noexcept { return m_materials; }
    [[nodiscard]] std::vector<Material>& materials() noexcept { return m_materials; }

    // Light CRUD
    core::LightId addLight(LightType type, std::string name = {}, core::Transform transform = {});
    core::LightId addLightWithId(Light light);
    bool removeLight(core::LightId id);
    core::LightId duplicateLight(core::LightId id);

    [[nodiscard]] Light* findLight(core::LightId id) noexcept;
    [[nodiscard]] const Light* findLight(core::LightId id) const noexcept;
    [[nodiscard]] const std::vector<Light>& lights() const noexcept { return m_lights; }
    [[nodiscard]] std::vector<Light>& lights() noexcept { return m_lights; }

    // Render Camera & Settings
    [[nodiscard]] Camera& renderCamera() noexcept { return m_renderCamera; }
    [[nodiscard]] const Camera& renderCamera() const noexcept { return m_renderCamera; }
    [[nodiscard]] std::string& renderCameraName() noexcept { return m_renderCameraName; }
    [[nodiscard]] const std::string& renderCameraName() const noexcept {
        return m_renderCameraName;
    }

    [[nodiscard]] RenderSettings& renderSettings() noexcept { return m_renderSettings; }
    [[nodiscard]] const RenderSettings& renderSettings() const noexcept { return m_renderSettings; }

    /// Synchronizes monotonic ID counters above all existing entity IDs (called after
    /// deserialization). Never wraps past UINT64_MAX or shrinks below previously issued counters.
    void syncIdCounters() noexcept;

    /// Raises monotonic ID counters to at least `other`'s counters (keeps IDs unique across
    /// Undo/Redo history branching).
    void raiseIdCountersFrom(const Scene& other) noexcept;

    /// Removes unreferenced meshes and textures (keeps all materials intact so material library
    /// slots remain available). Returns total number of pruned assets.
    size_t pruneUnreferencedAssets();

    [[nodiscard]] bool operator==(const Scene& other) const noexcept;

private:
    std::vector<SceneObject> m_objects;
    std::vector<Material> m_materials;
    std::vector<Light> m_lights;
    std::vector<std::shared_ptr<const TriangleMesh>> m_meshes;
    std::vector<std::shared_ptr<const Texture>> m_textures;
    Camera m_renderCamera{};
    std::string m_renderCameraName = "Render Camera";
    RenderSettings m_renderSettings{};

    uint64_t m_nextObjectId = 1;
    uint64_t m_nextMaterialId = 1;
    uint64_t m_nextLightId = 1;
    uint64_t m_nextMeshId = 1;
    uint64_t m_nextTextureId = 1;
};

} // namespace rs::scene
