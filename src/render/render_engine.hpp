#pragma once

#include "core/math.hpp"
#include "core/result.hpp"
#include "core/simd.hpp"
#include "scene/bvh.hpp"
#include "scene/bvh4.hpp"
#include "scene/camera.hpp"
#include "scene/framebuffer.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rs::render {

enum class RenderState {
    Idle,
    Running,
    Completed,
    Cancelled,
    Failed,
};

struct RenderConfig {
    uint32_t width = 3840;
    uint32_t height = 2160;
    uint32_t samplesPerPixel = 16;
    uint32_t maxDepth = 5;
    uint32_t tileSize = 32;
    uint32_t threadCount = 0; // 0 = auto (hardware_concurrency)

    scene::SamplePattern samplePattern = scene::SamplePattern::R2QuasiRandom;
    scene::ReconstructionFilter reconstructionFilter = scene::ReconstructionFilter::Mitchell;
    float filterRadius = 1.5f;
    bool adaptiveSampling = true;
    uint32_t minAdaptiveSamples = 4;
    float adaptiveThreshold = 0.015f;
    bool showSampleHeatmap = false;
    bool enableDof = false;
    float aperture = 0.08f;
    float focusDistance = 7.5f;

    glm::vec3 backgroundColor{0.08f, 0.09f, 0.11f};
    bool useSkyGradient = true;
    float environmentIntensity = 1.0f;
    float environmentRotationDeg = 0.0f;
    float ambientStrength = 0.12f;

    bool enableShadows = true;
    bool enableReflections = true;
    bool enableRefractions = true;

    bool enableFog = false;
    float fogDensity = 0.04f;
    glm::vec3 fogColor{0.10f, 0.12f, 0.16f};

    // Distributed Ray Tracing (Cook-Porter-Carpenter 1984) — Whitted-only extensions
    bool enableSoftShadows = true;
    bool enableGlossyReflRefr = false;
    bool enableAmbientOcclusion = false;
    float aoRadius = 1.5f;
    float aoStrength = 0.65f;
    uint32_t aoSamples = 2u;
    bool enableVolumetricFog = false;
    float fogAnisotropy = 0.55f;
    float fogScatterStrength = 1.0f;
    uint32_t fogSteps = 24u;

    float exposure = 1.0f;
    bool acesToneMap = true;
    bool useBvh = true;

    // Epic 4 Monte Carlo PBR Path Tracer parameters
    uint32_t pathTracerBounces = 8;
    uint32_t russianRouletteDepth = 3;
    float fireflyClamp = 4.0f;
    bool enableNextEventEstimation = true;
    bool enableHdriImportanceSampling = true;
    bool enableDenoise = false;
    scene::DenoiserBackend denoiserBackend = scene::DenoiserBackend::Svgf;
    float denoiseStrength = 1.0f;
    uint32_t denoisePasses = 3u;

    // Issue #79: Unbiased Volumetric Path Tracing (Delta / Ratio Tracking)
    bool ptEnableVolumetricFog = false;
    glm::vec3 ptVolumeScatterAlbedo{0.85f, 0.88f, 0.92f};
    float ptVolumeAnisotropy = 0.55f;
    float ptVolumeHeightFalloff = 0.0f;
    float ptVolumeBaseHeight = 0.0f;
    float ptVolumeNoiseStrength = 0.0f;
    float ptVolumeNoiseScale = 0.5f;
    uint32_t ptMaxVolumeBounces = 4u;

    // Issue #80: Refractive & Reflective Caustics Transport (Caustic Photon Map)
    bool ptEnableCaustics = false;
    uint32_t ptCausticPhotonCount = 100000u;
    float ptCausticGatherRadius = 0.08f;
    float ptCausticIntensity = 1.0f;

    // Issue #81: ReSTIR DI Direct-Lighting Reservoir Resampling
    bool ptEnableRestirDi = false;
    uint32_t ptRestirCandidates = 16u;
    uint32_t ptRestirSpatialPasses = 1u;

    // Issue #82: Online Directional Path Guiding
    bool ptEnablePathGuiding = false;
    float ptGuidingProbability = 0.5f;
    uint32_t ptGuidingTrainingSpp = 4u;

    [[nodiscard]] static RenderConfig fromSceneSettings(const scene::RenderSettings& s,
                                                        std::string_view engineId = {}) noexcept {
        auto safeClamp = [](float v, float lo, float hi, float fallback) noexcept -> float {
            return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
        };
        auto safeNonNeg = [](float v, float fallback) noexcept -> float {
            return (std::isfinite(v) && v >= 0.0f) ? v : fallback;
        };
        auto safeColor = [](const glm::vec3& c, const glm::vec3& fallback) noexcept -> glm::vec3 {
            return glm::vec3{
                (std::isfinite(c.r) && c.r >= 0.0f) ? c.r : fallback.r,
                (std::isfinite(c.g) && c.g >= 0.0f) ? c.g : fallback.g,
                (std::isfinite(c.b) && c.b >= 0.0f) ? c.b : fallback.b,
            };
        };

        const bool isPathTracer = engineId.starts_with("pathtracer_");
        const scene::WhittedSettings& w = s.whitted;
        const scene::PathTracerSettings& pt = s.pathTracer;

        RenderConfig cfg{};
        // Shared output, lens, environment, fog, tone mapping & CPU thread cap
        cfg.width = s.width;
        cfg.height = s.height;
        cfg.threadCount = s.threadCount;
        cfg.enableDof = s.enableDof;
        cfg.aperture = safeClamp(s.aperture, 0.0f, 10.0f, 0.08f);
        cfg.focusDistance = safeClamp(s.focusDistance, 0.05f, 1e6f, 7.5f);
        cfg.backgroundColor = safeColor(s.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
        cfg.useSkyGradient = s.useSkyGradient;
        cfg.environmentIntensity = safeClamp(s.environmentIntensity, 0.0f, 1e4f, 1.0f);
        cfg.environmentRotationDeg =
            std::isfinite(s.environmentRotationDeg) ? s.environmentRotationDeg : 0.0f;
        cfg.enableFog = s.enableFog;
        cfg.fogDensity = safeClamp(s.fogDensity, 0.0f, 10.0f, 0.04f);
        cfg.fogColor = safeColor(s.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});
        cfg.exposure = (std::isfinite(s.exposure) && s.exposure > 0.0f) ? s.exposure : 1.0f;
        cfg.acesToneMap = s.acesToneMap;

        // Engine-selected sampling & transport toggles
        cfg.samplesPerPixel = isPathTracer ? pt.samplesPerPixel : w.samplesPerPixel;
        cfg.samplePattern = isPathTracer ? pt.samplePattern : w.samplePattern;
        cfg.enableShadows = isPathTracer ? pt.enableShadows : w.enableShadows;
        cfg.enableReflections = isPathTracer ? pt.enableReflections : w.enableReflections;
        cfg.enableRefractions = isPathTracer ? pt.enableRefractions : w.enableRefractions;

        // Whitted & Distributed (1984) settings
        cfg.maxDepth = w.maxDepth;
        cfg.reconstructionFilter = w.reconstructionFilter;
        cfg.filterRadius = safeClamp(w.filterRadius, 0.5f, 3.0f, 1.5f);
        cfg.adaptiveSampling = w.adaptiveSampling;
        cfg.minAdaptiveSamples = w.minAdaptiveSamples;
        cfg.adaptiveThreshold = safeClamp(w.adaptiveThreshold, 1e-5f, 1.0f, 0.015f);
        cfg.showSampleHeatmap = w.showSampleHeatmap;
        cfg.ambientStrength = safeClamp(w.ambientStrength, 0.0f, 10.0f, 0.12f);
        cfg.enableSoftShadows = w.enableSoftShadows;
        cfg.enableGlossyReflRefr = w.enableGlossyReflRefr;
        cfg.enableAmbientOcclusion = w.enableAmbientOcclusion;
        cfg.aoRadius = safeClamp(w.aoRadius, 0.05f, 50.0f, 1.5f);
        cfg.aoStrength = safeClamp(w.aoStrength, 0.0f, 1.0f, 0.65f);
        cfg.aoSamples = std::clamp(w.aoSamples, 1u, 16u);
        cfg.enableVolumetricFog = w.enableVolumetricFog;
        cfg.fogAnisotropy = safeClamp(w.fogAnisotropy, -0.9f, 0.9f, 0.55f);
        cfg.fogScatterStrength = safeClamp(w.fogScatterStrength, 0.0f, 10.0f, 1.0f);
        cfg.fogSteps = std::clamp(w.fogSteps, 4u, 128u);

        // Path Tracer (Monte Carlo PBR GI) settings
        cfg.pathTracerBounces = pt.maxBounces;
        cfg.russianRouletteDepth = pt.russianRouletteDepth;
        cfg.fireflyClamp = safeNonNeg(pt.fireflyClamp, 4.0f);
        cfg.enableNextEventEstimation = pt.enableNextEventEstimation;
        cfg.enableHdriImportanceSampling = pt.enableHdriImportanceSampling;
        cfg.enableDenoise = pt.enableDenoise;
        cfg.denoiserBackend = pt.denoiserBackend;
        cfg.denoiseStrength = safeClamp(pt.denoiseStrength, 0.25f, 3.0f, 1.0f);
        cfg.denoisePasses = std::clamp(pt.denoisePasses, 1u, 5u);
        cfg.ptEnableVolumetricFog = pt.enableVolumetricFog;
        cfg.ptVolumeScatterAlbedo =
            glm::clamp(safeColor(pt.volumeScatterAlbedo, glm::vec3{0.85f, 0.88f, 0.92f}),
                       glm::vec3{0.0f}, glm::vec3{0.99f});
        cfg.ptVolumeAnisotropy = safeClamp(pt.volumeAnisotropy, -0.9f, 0.9f, 0.55f);
        cfg.ptVolumeHeightFalloff = safeClamp(pt.volumeHeightFalloff, 0.0f, 5.0f, 0.0f);
        cfg.ptVolumeBaseHeight = safeClamp(pt.volumeBaseHeight, -1000.0f, 1000.0f, 0.0f);
        cfg.ptVolumeNoiseStrength = safeClamp(pt.volumeNoiseStrength, 0.0f, 1.0f, 0.0f);
        cfg.ptVolumeNoiseScale = safeClamp(pt.volumeNoiseScale, 0.01f, 50.0f, 0.5f);
        cfg.ptMaxVolumeBounces = std::clamp(pt.maxVolumeBounces, 1u, 16u);
        cfg.ptEnableCaustics = pt.enableCaustics;
        cfg.ptCausticPhotonCount = std::clamp(pt.causticPhotonCount, 1000u, 2000000u);
        cfg.ptCausticGatherRadius = safeClamp(pt.causticGatherRadius, 0.005f, 2.0f, 0.08f);
        cfg.ptCausticIntensity = safeClamp(pt.causticIntensity, 0.0f, 5.0f, 1.0f);
        cfg.ptEnableRestirDi = pt.enableRestirDi;
        cfg.ptRestirCandidates = std::clamp(pt.restirCandidates, 4u, 64u);
        cfg.ptRestirSpatialPasses = std::clamp(pt.restirSpatialPasses, 0u, 3u);
        cfg.ptEnablePathGuiding = pt.enablePathGuiding;
        cfg.ptGuidingProbability = safeClamp(pt.guidingProbability, 0.1f, 0.85f, 0.5f);
        cfg.ptGuidingTrainingSpp = std::clamp(pt.guidingTrainingSpp, 1u, 16u);
        return cfg;
    }
};

struct RenderProgress {
    RenderState state = RenderState::Idle;
    uint32_t tilesCompleted = 0;
    uint32_t tilesTotal = 0;
    uint64_t raysCast = 0;
    uint64_t samplesEvaluated = 0;
    uint64_t pixelsCompleted = 0;
    double elapsedMs = 0.0;
    double setupTimeMs = 0.0;
    bool finalizing = false;
    std::string errorMessage;

    [[nodiscard]] float fraction() const noexcept {
        if (tilesTotal == 0) {
            return state == RenderState::Completed ? 1.0f : 0.0f;
        }
        return static_cast<float>(tilesCompleted) / static_cast<float>(tilesTotal);
    }

    [[nodiscard]] float avgSamplesPerPixel() const noexcept {
        if (pixelsCompleted == 0) {
            return 0.0f;
        }
        return static_cast<float>(static_cast<double>(samplesEvaluated) /
                                  static_cast<double>(pixelsCompleted));
    }
};

/// Precompiled renderable primitive with cached compact 3x4 affine inverse, normal matrix,
/// world AABB, and resolved material so ray traversal avoids per-ray matrix inversions and
/// wasted 4th-row multiplies.
struct CompiledObject {
    core::ObjectId sourceObjectId{};
    std::string sourceObjectName;
    scene::PrimitiveType primitive = scene::PrimitiveType::Sphere;
    int32_t meshIndex = -1; // Index into SceneSnapshot::meshes (-1 for analytic primitives)
    glm::mat4 modelMatrix{1.0f};
    glm::mat4 invModelMatrix{1.0f};
    glm::mat3 invLinear{1.0f};      // Upper-left 3x3 of invModelMatrix (3x4 affine)
    glm::vec3 invTranslation{0.0f}; // Translation column of invModelMatrix
    glm::mat3 normalMatrix{1.0f};
    core::Aabb worldAabb{};
    scene::Material material{};
    int32_t albedoTexIndex = -1;               // Index into SceneSnapshot::textures (-1 = unset)
    int32_t normalTexIndex = -1;               // Index into SceneSnapshot::textures (-1 = unset)
    int32_t metallicRoughnessTexIndex = -1;    // Index into SceneSnapshot::textures (-1 = unset)
    int32_t emissiveTexIndex = -1;             // Index into SceneSnapshot::textures (-1 = unset)
    int32_t sheenColorTexIndex = -1;           // Index into SceneSnapshot::textures (-1 = unset)
    int32_t sheenRoughnessTexIndex = -1;       // Index into SceneSnapshot::textures (-1 = unset)
    int32_t iridescenceTexIndex = -1;          // Index into SceneSnapshot::textures (-1 = unset)
    int32_t iridescenceThicknessTexIndex = -1; // Index into SceneSnapshot::textures (-1 = unset)
    uint16_t intShininess = 0; // Non-zero when material.shininess is an exact integer in [2, 512]
};

/// Precompiled light with cached direction/position and radiance so ray shading never recomputes
/// Euler-to-quaternion trigonometry per hit.
struct CompiledLight {
    scene::LightType type = scene::LightType::Point;
    glm::vec3 position{0.0f};
    glm::vec3 dirToLight{0.0f, 1.0f, 0.0f};  // Normalized direction TOWARD a directional light
    glm::vec3 emitNormal{0.0f, -1.0f, 0.0f}; // Normalized emission direction for Area lights
    glm::vec3 axisU{1.0f, 0.0f, 0.0f};       // Unit local U axis for Area lights
    glm::vec3 axisV{0.0f, 0.0f, 1.0f};       // Unit local V axis for Area lights
    float width = 2.0f;
    float height = 2.0f;
    float area = 4.0f;
    float radius = 0.0f;           // Point light soft sphere radius
    float angularRadiusRad = 0.0f; // Directional light sun disk half-angle (radians)
    bool doubleSided = false;      // Area light two-sided emission flag
    glm::vec3 radiance{0.0f};      // max(color, 0) * intensity
};

/// Precomputed 2D piecewise-constant CDF over an equirectangular HDRI environment texture
/// (weighted by luminance * sin(theta)) for low-variance Monte Carlo importance sampling + MIS.
/// Shared identically by both PathTracerCpuEngine and PathTracerMetalEngine.
struct HdriImportanceTable {
    uint32_t width = 0;
    uint32_t height = 0;
    float totalWeight = 0.0f;
    std::vector<float> marginalCdf;    // size == height + 1, monotonic in [0, 1]
    std::vector<float> conditionalCdf; // size == height * (width + 1), per-row monotonic in [0, 1]
    std::vector<float> pixelPdf;       // size == width * height, discrete p(x, y) = w(x,y)/totalW

    [[nodiscard]] bool valid() const noexcept {
        return width > 0u && height > 0u && totalWeight > 0.0f &&
               marginalCdf.size() == static_cast<size_t>(height) + 1u &&
               conditionalCdf.size() ==
                   static_cast<size_t>(height) * (static_cast<size_t>(width) + 1u) &&
               pixelPdf.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

/// Precompiled emissive geometry emitter entry (one entry per emissive analytic primitive, or one
/// entry per triangle of an emissive triangle mesh) for power-weighted NEE + Veach MIS.
/// Strictly 16 bytes so it uploads directly to Metal compute shaders without repacking.
struct EmissiveEmitter {
    uint32_t objectIndex = 0u;   // Index into SceneSnapshot::objects
    uint32_t triangleIndex = 0u; // Triangle index within mesh (0 for analytic primitives)
    float pmf = 0.0f;            // Exact quantized float32 selection probability from CDF
    float invAreaOrScale = 0.0f; // 1/worldArea (Mesh/Plane/Box) or 1/(A_local * |det(L)|)
};

/// Power-weighted (`flux = area * emissiveLuminance`) 1D CDF over all visible emissive scene
/// geometry (analytic primitives and mesh triangles) with O(1) `(objectIndex, triIndex)` lookup
/// for exact BSDF-hit Veach MIS PDF evaluation.
struct EmissiveTable {
    std::vector<EmissiveEmitter> emitters;
    std::vector<float> cdf;             // size == emitters.size() + 1, monotonic in [0, 1]
    std::vector<int32_t> objectOffsets; // 1:1 parallel to SceneSnapshot::objects (-1 = none)
    float totalWeight = 0.0f;

    [[nodiscard]] bool valid() const noexcept {
        return !emitters.empty() && totalWeight > 0.0f && cdf.size() == emitters.size() + 1u;
    }
};

/// Immutable, self-contained render scene frozen when clicking Render.
/// Safe to read concurrently across worker threads while the user continues browsing the editor.
struct SceneSnapshot {
    scene::Camera camera{};
    std::vector<CompiledObject> objects;
    std::vector<core::ObjectId> objectIds; // 1:1 parallel to `objects` for diagnostics/AOVs
    std::vector<std::shared_ptr<const scene::TriangleMesh>> meshes;
    std::vector<std::shared_ptr<const scene::Texture>> textures;
    int32_t environmentTexIndex = -1; // Index into `textures` (-1 = procedural sky/bg)
    HdriImportanceTable hdriImportance{};
    EmissiveTable emissiveTable{};
    std::vector<core::Aabb> worldAabbs;         // Contiguous copy of objects[i].worldAabb
    std::vector<core::simd::Aabb4Block> aabb4s; // 4-wide SoA AABB blocks for SIMD small-scene scan
    std::vector<scene::Light> lights;
    std::vector<CompiledLight> compiledLights;
    scene::Bvh bvh{};
    scene::Bvh4 bvh4{};
    bool hasTransmissiveObjects = false;
    bool hasAreaLights = false;
    bool hasAlphaObjects = false;

    [[nodiscard]] static std::shared_ptr<const SceneSnapshot>
    buildFromScene(const scene::Scene& scene);
};

/// Pluggable ray-tracing engine boundary (Render-Delegate seam).
/// Zero SDL, ImGui, or viewport GPU dependencies; writes tiles asynchronously into a Framebuffer.
class IRenderEngine {
public:
    virtual ~IRenderEngine() = default;

    [[nodiscard]] virtual const char* id() const noexcept = 0;
    [[nodiscard]] virtual const char* displayName() const noexcept = 0;

    /// Launches an asynchronous render into `targetFramebuffer` (which must outlive the render
    /// until `wait()` completes). Returns error if inputs are invalid or a render is already
    /// active.
    [[nodiscard]] virtual core::Result<void>
    startRender(std::shared_ptr<const SceneSnapshot> snapshot, const RenderConfig& config,
                scene::Framebuffer& targetFramebuffer) = 0;

    /// Requests cooperative cancellation of an active render (non-blocking).
    virtual void cancel() noexcept = 0;

    /// Blocks until any active worker threads finish and joins them cleanly.
    virtual void wait() = 0;

    [[nodiscard]] virtual RenderProgress progress() const = 0;
    [[nodiscard]] virtual bool isRunning() const noexcept = 0;
};

} // namespace rs::render
