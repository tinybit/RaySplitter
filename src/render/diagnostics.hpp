#pragma once

#include "core/math.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rs::render {

enum class DiagnosticAovMode {
    Albedo,
    ShadingNormals,
    GeomNormals,
    NormalDeviation,
    Depth,
    ObjectId,
};

[[nodiscard]] bool parseDiagnosticAovMode(std::string_view name,
                                          DiagnosticAovMode& outMode) noexcept;

struct ImageQualityStats {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t pixelCount = 0;
    uint64_t nanInfPixels = 0;
    uint64_t clippedWhitePixels = 0;
    double clippedWhitePct = 0.0;
    double minLuminance = 0.0;
    double meanLuminance = 0.0;
    double p50Luminance = 0.0;
    double p95Luminance = 0.0;
    double maxLuminance = 0.0;
    glm::dvec3 meanRgb{0.0};
    uint64_t fireflySpeckleCount = 0;
    double laplacianSharpness = 0.0;
};

struct ImageDiffStats {
    uint32_t width = 0;
    uint32_t height = 0;
    double mae = 0.0;
    double rmse = 0.0;
    double psnrDb = 0.0;
    double maxChannelDelta = 0.0;
    double meanLumRatio = 1.0;
    uint64_t differentPixels = 0;
};

struct ObjectHealthInfo {
    uint64_t id = 0;
    std::string name;
    std::string primitive;
    uint64_t materialId = 0;
    std::string materialName;
    bool visible = true;
    core::Aabb worldBounds{};
    uint32_t triangleCount = 0;
    uint32_t vertexCount = 0;
    uint32_t tiltedNormalVertices = 0;
    double tiltedNormalPct = 0.0;
    uint32_t nonFiniteVertices = 0;
    bool missingMesh = false;
    bool missingMaterial = false;
};

struct SceneHealthReport {
    size_t objectCount = 0;
    size_t visibleObjectCount = 0;
    size_t materialCount = 0;
    size_t lightCount = 0;
    size_t meshCount = 0;
    size_t textureCount = 0;
    core::Aabb sceneBounds{};
    std::vector<ObjectHealthInfo> objects;
    std::vector<std::string> warnings;
};

struct PixelBounceDebug {
    uint32_t depth = 0;
    bool hit = false;
    uint64_t objectId = 0;
    std::string objectName;
    std::string materialName;
    glm::vec3 hitPos{0.0f};
    float hitT = 0.0f;
    bool frontFace = true;
    glm::vec3 geomN{0.0f};
    glm::vec3 shadingN{0.0f};
    glm::vec3 rawShadingN{0.0f};
    float vDotGeomN = 0.0f;
    float vDotRawShadingN = 0.0f;
    float vDotShadingN = 0.0f;
    std::string bsdfBranch;
    glm::vec3 nextDir{0.0f};
    float nextDirDotGeomN = 0.0f;
    glm::vec3 throughput{1.0f};
    glm::vec3 directRadiance{0.0f};
};

struct PixelTraceDebug {
    uint32_t px = 0;
    uint32_t py = 0;
    glm::vec3 rayOrigin{0.0f};
    glm::vec3 rayDir{0.0f};
    glm::vec3 finalRadiance{0.0f};
    std::string terminatedReason;
    std::vector<PixelBounceDebug> bounces;
};

/// Computes quantitative image statistics (luminance distribution, NaN/Inf count, clipped white %,
/// 3x3-median firefly/speckle detector, and Laplacian edge sharpness) directly on a Framebuffer.
[[nodiscard]] ImageQualityStats computeFramebufferStats(const scene::Framebuffer& fb);

/// Computes identical quantitative image statistics on top-down RGBA8 pixel buffers (works for
/// both saved PNGs and live Metal/OpenGL GUI swapchain screenshots!).
[[nodiscard]] ImageQualityStats computeRgba8Stats(std::span<const uint8_t> rgba8, uint32_t width,
                                                  uint32_t height);

/// Computes exact MAE, RMSE, PSNR, max channel delta, and mean luminance ratio between two equal-
/// sized RGBA8 images, optionally writing an amplified false-color error heatmap to `outDiffRgba8`.
[[nodiscard]] ImageDiffStats computeRgba8Diff(std::span<const uint8_t> aRgba8,
                                              std::span<const uint8_t> bRgba8, uint32_t width,
                                              uint32_t height, float amplify = 8.0f,
                                              std::vector<uint8_t>* outDiffRgba8 = nullptr);

/// Inspects every object, world AABB, material, and triangle mesh normal/finiteness health.
[[nodiscard]] SceneHealthReport inspectSceneHealth(const scene::Scene& scene);

/// Deterministic single-pixel path debugger tracing pixel `(px, py)` step-by-step through the
/// scene's BVH4 + Principled BSDF, reporting exact normals, branches, and termination reason.
[[nodiscard]] PixelTraceDebug tracePixelDebug(const scene::Scene& scene, const RenderConfig& config,
                                              uint32_t px, uint32_t py, uint32_t sampleIndex = 0u);

/// Batch single-pixel debugger building `SceneSnapshot` / BVH4 once and tracing all requested
/// `(px, py)` pixels cleanly with zero per-pixel snapshot rebuild overhead.
[[nodiscard]] std::vector<PixelTraceDebug> tracePixelsDebug(const scene::Scene& scene,
                                                            const RenderConfig& config,
                                                            std::span<const glm::uvec2> pixels,
                                                            uint32_t sampleIndex = 0u);

/// Renders a diagnostic false-color AOV buffer (`albedo`, `shading-normals`, `geom-normals`,
/// `normal-deviation`, `depth`, `object-id`) directly into `outFramebuffer`.
void renderDiagnosticAov(const scene::Scene& scene, const RenderConfig& config,
                         DiagnosticAovMode mode, scene::Framebuffer& outFramebuffer);

} // namespace rs::render
