#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/log.hpp"
#include "pathtracer_metal_shader_src.hpp"
#include "render/caustic_photon_map.hpp"
#include "render/denoiser.hpp"
#include "render/engines/pathtracer_metal/pathtracer_metal_engine.hpp"
#include "render/path_guiding.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace rs::render::pathtracer_metal {

namespace {

constexpr uint32_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 65536;
constexpr uint32_t kMinBounces = 0;
constexpr uint32_t kMaxBounces = 32;
constexpr uint32_t kMinRrDepth = 1;
constexpr uint32_t kMaxRrDepth = 32;
constexpr uint32_t kMaxDirectLoopLights = 8;
constexpr uint32_t kRestirMinCandidates = 4u;
constexpr uint32_t kRestirMaxCandidates = 64u;
constexpr uint32_t kRestirMaxSpatialPasses = 3u;
constexpr size_t kGpuRestirPixelBytes = 240u;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint64_t kMaxFramebufferBytes = 8ull * 1024ull * 1024ull * 1024ull;
// Keep each Metal command buffer well below macOS's ~2s GUI GPU watchdog even on complex meshes
// and 32-bounce scenes, and ensure < 50 ms cooperative cancellation responsiveness.
constexpr uint64_t kMaxPixelsPerSingleStrip = 4ull * 1024ull * 1024ull;
constexpr uint64_t kTargetPathsPerDispatch = 8ull * 1024ull * 1024ull;
constexpr uint64_t kTargetRayUnitsPerDispatch = 64ull * 1024ull * 1024ull;
constexpr uint64_t kMinPathsPerDispatch = 65536ull;
constexpr NSUInteger kBlasScratchAlignment = 256u;
constexpr const char* kOomErrorMsg = "Metal path-tracer out of memory";
constexpr const char* kUnknownErrorMsg = "Metal path-tracer engine encountered an unknown error";

struct alignas(16) GpuPtObject {
    float invRow0[4];
    float invRow1[4];
    float invRow2[4];
    float normRow0[4];      // xyz = normalMatrix row 0, w = opacity
    float normRow1[4];      // xyz = normalMatrix row 1, w = alphaCutoff
    float normRow2[4];      // xyz = normalMatrix row 2, w = subsurfaceAnisotropy ([-0.9, 0.9])
    float modelRow0[4];
    float modelRow1[4];
    float modelRow2[4];
    float aabbMin[4];       // xyz = world AABB min, w = dispersion ([0, 5.0])
    float aabbMax[4];       // xyz = world AABB max, w = float(mediumPriority) ([-100, 100])
    float albedoMetallic[4];
    float emissionRoughness[4];
    float pbrParams[4];     // x = transmission, y = ior, z = anisotropy, w = anisotropyRotRad
    float coatParams[4];    // x = clearcoat, y = clearcoatRoughness, z = normalStrength, w = emissiveStrength
    float volumeParams[4];  // rgb = volumeAttenuationColor, w = volumeAttenuationDistance
    int32_t meshAndTex0[4]; // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int32_t primAndTex1[4]; // x = emissiveTex, y = primitiveType, z = emissiveOffset, w = alphaMode
    float sheenParams[4];   // rgb = sheenColor ([0, 1]), w = sheenRoughness ([0.01, 1])
    float iridescenceParams[4]; // x = iridescence ([0, 1]), y = iridescenceIor ([1, 3]), z = thickMin ([0, 2000]), w = thickMax ([0, 2000])
    int32_t tex2[4];        // x = sheenColorTex, y = sheenRoughnessTex, z = iridescenceTex, w = iridescenceThicknessTex
    float sssParams[4];     // xyz = subsurfaceRadius ([0.001, 100]), w = subsurfaceWeight ([0, 1])
};
static_assert(sizeof(GpuPtObject) == 352, "GpuPtObject must match Metal layout (352 bytes)");

struct alignas(16) GpuEmissiveEmitter {
    uint32_t objectIndex;
    uint32_t triangleIndex;
    float pmf;
    float invAreaOrScale;
};
static_assert(sizeof(GpuEmissiveEmitter) == 16,
              "GpuEmissiveEmitter must match Metal layout (16 bytes)");

struct alignas(16) GpuPtLight {
    float posAndType[4];       // xyz = position, w = type (0 = Point, 1 = Directional, 2 = Area)
    float dirAndRadius[4];     // xyz = dirToLight / emitNormal, w = radius / angularRadiusRad
    float axisUAndWidth[4];    // xyz = axisU, w = width
    float axisVAndHeight[4];   // xyz = axisV, w = height
    float radianceAndFlags[4]; // rgb = radiance, w = doubleSided ? 1.0f : 0.0f
};
static_assert(sizeof(GpuPtLight) == 80, "GpuPtLight must match Metal layout (80 bytes)");

struct alignas(16) GpuBvhNode {
    float boundsMinAndChild[4];
    float boundsMaxAndCount[4];
};
static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode must match Metal layout (32 bytes)");

struct alignas(16) GpuMeshDesc {
    uint32_t vertexOffset;
    uint32_t indexOffset;
    uint32_t triangleCount;
    uint32_t blasNodeOffset;
    uint32_t blasNodeCount;
    uint32_t blasPrimOffset;
    uint32_t flags; // bit 0 = hasTexCoords, bit 1 = hasTangents
    uint32_t pad;
};
static_assert(sizeof(GpuMeshDesc) == 32, "GpuMeshDesc must match Metal layout (32 bytes)");

struct alignas(16) GpuMeshVertex {
    float posAndU[4];  // xyz = position, w = texCoord.x
    float normAndV[4]; // xyz = normal, w = texCoord.y
    float tangent[4];  // xyz = tangent, w = handedness
};
static_assert(sizeof(GpuMeshVertex) == 48, "GpuMeshVertex must match Metal layout (48 bytes)");

struct alignas(16) GpuTextureDesc {
    uint32_t width;
    uint32_t height;
    uint32_t pixelOffset; // Offset into texLdrPixels (uint32_t) or texHdrPixels (float4)
    uint32_t format;      // 0 = Srgb RGBA8, 1 = Linear RGBA8, 2 = HdrFloat float4
};
static_assert(sizeof(GpuTextureDesc) == 16, "GpuTextureDesc must match Metal layout (16 bytes)");

struct alignas(16) GpuHdrPixel {
    float rgba[4];
};
static_assert(sizeof(GpuHdrPixel) == 16, "GpuHdrPixel must match Metal float4 layout (16 bytes)");
static_assert(sizeof(glm::vec3) == 12, "glm::vec3 must match Metal packed_float3 (12 bytes)");

struct alignas(16) GpuPtRenderParams {
    uint32_t width;
    uint32_t height;
    uint32_t stripY;
    uint32_t stripHeight;

    uint32_t sampleOffset;
    uint32_t samplesPerPass;
    uint32_t totalSpp;
    uint32_t maxBounces;

    uint32_t russianRouletteDepth;
    float fireflyClamp;
    uint32_t enableNee;
    uint32_t enableHdriImportance;

    uint32_t samplePattern;
    uint32_t gridDim;
    uint32_t isPerspective;
    uint32_t dofActive;

    float aperture;
    float focusDistance;
    uint32_t useSkyGradient;
    uint32_t enableShadows;

    uint32_t enableReflections;
    uint32_t enableRefractions;
    uint32_t enableFog;
    uint32_t acesToneMap;

    float fogDensity;
    float exposure;
    uint32_t objectCount;
    uint32_t lightCount;

    uint32_t useBvh;
    uint32_t hasAreaLights;
    uint32_t meshCount;
    uint32_t textureCount;

    int32_t environmentTexIndex;
    float environmentIntensity;
    float environmentRotationDeg;
    uint32_t hdriCdfWidth;

    uint32_t hdriCdfHeight;
    uint32_t hdriCdfValid;
    uint32_t hasTransmissiveObjects;
    uint32_t bvhNodeCount;

    uint32_t enableAuxAov;
    uint32_t useHwRt;
    uint32_t hwInstanceCount;
    float orthoNear;

    uint32_t gridDimY;
    uint32_t emissiveCount;
    uint32_t hasAlphaObjects;
    uint32_t enableVolumetricFog;

    float backgroundColor[4];
    float fogColor[4];
    float camOrigin[4];
    float camForward[4];
    float camRight[4];
    float camUp[4];
    float camTopLeft[4];
    float camStepU[4];
    float camStepV[4];
    float volumeScatterAndAniso[4]; // rgb = ptVolumeScatterAlbedo, w = ptVolumeAnisotropy
    float volumeHeteroParams[4];    // x = heightFalloff, y = baseHeight, z = noiseStrength, w = noiseScale
    float volumeExtraParams[4];     // x = float(ptMaxVolumeBounces), y = causticGatherRadius, z = causticIntensity, w = float(causticHashMask)
    uint32_t restirParams[4];       // x = enableRestirDi, y = restirCandidates, z = restirSpatialPasses, w = restirSpatialIter
    float guidingOriginAndInvSize[4]; // xyz = field.origin, w = guidingValid ? field.invCellSize : 0.0f
    float guidingExtra[4];            // x = guidingValid ? field.guidingProbability : 0.0f, y/z/w = 0
};
static_assert(offsetof(GpuPtRenderParams, backgroundColor) == 192,
              "GpuPtRenderParams float4 block must start on a 16-byte boundary matching MSL");
static_assert(sizeof(GpuPtRenderParams) == 432,
              "GpuPtRenderParams must match Metal layout (432 bytes)");
static_assert(sizeof(GpuPtRenderParams) % 16 == 0, "GpuPtRenderParams must be 16-byte aligned");

struct alignas(16) GpuPtCounters {
    uint32_t passRaysLo;
    uint32_t passRaysHi;
    uint32_t passSamplesLo;
    uint32_t passSamplesHi;
};
static_assert(sizeof(GpuPtCounters) == 16, "GpuPtCounters must match Metal layout (16 bytes)");

using MtlDevice = id<MTLDevice>;
using MtlCommandQueue = id<MTLCommandQueue>;
using MtlBuffer = id<MTLBuffer>;
using MtlCommandBuffer = id<MTLCommandBuffer>;
using MtlComputeCommandEncoder = id<MTLComputeCommandEncoder>;
using MtlAccelStruct = id<MTLAccelerationStructure>;
using MtlAccelCommandEncoder = id<MTLAccelerationStructureCommandEncoder>;
using MtlUnretainedResource = __unsafe_unretained id<MTLResource>;

[[nodiscard]] float uintBitsToFloat(uint32_t bits) noexcept {
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

[[nodiscard]] uint32_t primitiveTypeToU32(scene::PrimitiveType p) noexcept {
    switch (p) {
    case scene::PrimitiveType::Sphere:
        return 0u;
    case scene::PrimitiveType::Box:
        return 1u;
    case scene::PrimitiveType::Cylinder:
        return 2u;
    case scene::PrimitiveType::Cone:
        return 3u;
    case scene::PrimitiveType::Plane:
        return 4u;
    case scene::PrimitiveType::Mesh:
        return 5u;
    }
    return 0u;
}

[[nodiscard]] uint32_t alphaModeToU32(scene::AlphaMode m) noexcept {
    switch (m) {
    case scene::AlphaMode::Opaque:
        return 0u;
    case scene::AlphaMode::Mask:
        return 1u;
    case scene::AlphaMode::Blend:
        return 2u;
    }
    return 0u;
}

[[nodiscard]] uint32_t samplePatternToU32(scene::SamplePattern p) noexcept {
    switch (p) {
    case scene::SamplePattern::R2QuasiRandom:
        return 0u;
    case scene::SamplePattern::Stratified:
        return 1u;
    case scene::SamplePattern::UniformGrid:
        return 2u;
    case scene::SamplePattern::Random:
        return 3u;
    }
    return 0u;
}

[[nodiscard]] float sanitizeFinite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] glm::vec3 sanitizeColorNonNeg(const glm::vec3& c) noexcept {
    return glm::vec3{
        (std::isfinite(c.r) && c.r > 0.0f) ? c.r : 0.0f,
        (std::isfinite(c.g) && c.g > 0.0f) ? c.g : 0.0f,
        (std::isfinite(c.b) && c.b > 0.0f) ? c.b : 0.0f,
    };
}

[[nodiscard]] std::string nsErrorToString(NSError* error) {
    if (error == nil || error.localizedDescription == nil) {
        return "unknown";
    }
    const char* utf8 = [error.localizedDescription UTF8String];
    return utf8 != nullptr ? std::string{utf8} : std::string{"unknown"};
}

[[nodiscard]] NSUInteger alignUp(NSUInteger value, NSUInteger alignment) noexcept {
    const NSUInteger safeVal = std::max<NSUInteger>(alignment, value);
    const NSUInteger rem = safeVal % alignment;
    return (rem == 0u) ? safeVal : (safeVal + (alignment - rem));
}

/// Builds a 2D van der Corput / Morton bit-reversed cell order over `[0, gridX) x [0, gridY)`
/// matching `PathTracerCpuEngine` so early progressive Stratified/UniformGrid passes cover all
/// four pixel quadrants evenly instead of only the top row.
[[nodiscard]] std::vector<uint32_t> buildProgressiveGridOrder(uint32_t gridX, uint32_t gridY) {
    const uint32_t maxDim = std::max(gridX, gridY);
    uint32_t pow2 = 1u;
    uint32_t bits = 0u;
    while (pow2 < maxDim) {
        pow2 <<= 1u;
        ++bits;
    }

    const uint32_t totalCells = gridX * gridY;
    std::vector<uint32_t> order;
    order.reserve(totalCells);

    const uint32_t totalPow2 = 1u << (2u * bits);
    for (uint32_t k = 0u; k < totalPow2; ++k) {
        uint32_t sx = 0u;
        uint32_t sy = 0u;
        for (uint32_t b = 0u; b < bits; ++b) {
            const uint32_t destBit = 1u << (bits - 1u - b);
            if (((k >> (2u * b)) & 1u) != 0u) {
                sx |= destBit;
            }
            if (((k >> (2u * b + 1u)) & 1u) != 0u) {
                sy |= destBit;
            }
        }
        if (sx < gridX && sy < gridY) {
            order.push_back(sy * gridX + sx);
        }
    }
    if (order.empty()) {
        order.push_back(0u);
    }
    return order;
}

[[nodiscard]] MTLSize chooseThreadgroupSize(id<MTLComputePipelineState> pipeline) noexcept {
    const NSUInteger maxThreads =
        std::max<NSUInteger>(1u, pipeline.maxTotalThreadsPerThreadgroup);
    const NSUInteger simdW = std::max<NSUInteger>(1u, pipeline.threadExecutionWidth);
    NSUInteger tgW = std::min<NSUInteger>(simdW, maxThreads);
    if (tgW > 32u) {
        tgW = 32u;
    }
    if (maxThreads >= 256u && simdW >= 16u) {
        tgW = 16u;
    }
    NSUInteger tgH = std::max<NSUInteger>(1u, std::min<NSUInteger>(16u, maxThreads / tgW));
    while (tgW * tgH > maxThreads && tgH > 1u) {
        tgH /= 2u;
    }
    while (tgW * tgH > maxThreads && tgW > 1u) {
        tgW /= 2u;
    }
    return MTLSizeMake(tgW, tgH, 1u);
}

[[nodiscard]] MtlBuffer allocTypedBuffer(MtlDevice device, size_t count, size_t elemSize,
                                         MTLResourceOptions options, const char* label,
                                         std::string& outError) {
    const size_t safeCount = std::max<size_t>(1u, count);
    if (elemSize == 0u || safeCount > std::numeric_limits<size_t>::max() / elemSize) {
        outError =
            std::string{"Metal buffer '"} + label + "' byte size overflows host address space";
        return nil;
    }
    const size_t byteLength = std::max<size_t>(16u, safeCount * elemSize);
    const uint64_t maxLen = static_cast<uint64_t>(device.maxBufferLength);
    if (maxLen > 0ull && static_cast<uint64_t>(byteLength) > maxLen) {
        outError = std::string{"Metal buffer '"} + label + "' (" + std::to_string(byteLength) +
                   " bytes) exceeds device maxBufferLength (" + std::to_string(maxLen) + " bytes)";
        return nil;
    }
    MtlBuffer buf = [device newBufferWithLength:static_cast<NSUInteger>(byteLength)
                                        options:options];
    if (buf == nil) {
        outError = std::string{"Metal failed to allocate buffer '"} + label + "' (" +
                   std::to_string(byteLength) + " bytes)";
    }
    return buf;
}

[[nodiscard]] bool checkBufferLengthLimit(MtlDevice device, size_t byteLength) noexcept {
    const uint64_t maxLen = static_cast<uint64_t>(device.maxBufferLength);
    return (maxLen == 0ull) || (static_cast<uint64_t>(byteLength) <= maxLen);
}

/// Computes the per-dispatch primary-path budget scaled inversely with `(maxBounces + 1)` and
/// per-vertex NEE light evaluations so high-bounce/multi-light scenes never exceed the macOS GPU
/// watchdog.
[[nodiscard]] uint64_t computeMaxPathsPerDispatch(uint32_t maxBounces, size_t lightCount,
                                                  bool enableNee, bool hdriNeeActive,
                                                  bool emissiveNeeActive,
                                                  bool hasSssObjects,
                                                  bool volumetricActive,
                                                  bool causticsActive,
                                                  bool guidingActive,
                                                  bool restirDiActive,
                                                  uint32_t restirCandidates,
                                                  uint32_t restirSpatialPasses) noexcept {
    const uint64_t vertices = static_cast<uint64_t>(maxBounces) + 1ull;
    uint64_t neeChecks = 0ull;
    if (enableNee) {
        neeChecks += std::min<uint64_t>(static_cast<uint64_t>(lightCount),
                                        static_cast<uint64_t>(kMaxDirectLoopLights));
        if (hdriNeeActive) {
            neeChecks += 1ull;
        }
        if (emissiveNeeActive) {
            neeChecks += 1ull;
        }
    }
    const uint64_t sssOverhead = hasSssObjects ? 6ull : 0ull;
    const uint64_t volOverhead = volumetricActive ? 4ull : 0ull;
    const uint64_t causticOverhead = causticsActive ? 4ull : 0ull;
    const uint64_t guidingOverhead = guidingActive ? 1ull : 0ull;
    const uint64_t restirOverhead =
        restirDiActive ? (static_cast<uint64_t>(restirCandidates) / 4ull +
                          static_cast<uint64_t>(restirSpatialPasses) * 10ull)
                       : 0ull;
    const uint64_t workPerPath = std::max<uint64_t>(
        1ull,
        vertices * (1ull + neeChecks + sssOverhead + volOverhead + causticOverhead +
                    guidingOverhead) +
            restirOverhead);
    return std::clamp<uint64_t>(kTargetRayUnitsPerDispatch / workPerPath, kMinPathsPerDispatch,
                                kTargetPathsPerDispatch);
}

/// Builds a responsive progressive pass batch schedule summing to `totalSpp`:
/// - For small IPR/draft renders (`<= 4` SPP): executes all samples in 1 single GPU dispatch.
/// - For larger renders (`> 4` SPP): ramps `1, 1, 2, 4, 4, 8, 8, 16, ...` capped by per-dispatch
///   path budget so the frame visibly converges immediately with instant cancel responsiveness.
[[nodiscard]] std::vector<uint32_t> buildProgressiveSchedule(uint32_t totalSpp,
                                                             uint64_t pixelsPerStrip,
                                                             uint64_t maxPathsPerDispatch) {
    std::vector<uint32_t> schedule;
    if (totalSpp == 0u) {
        return schedule;
    }

    const uint64_t safePixels = std::max<uint64_t>(1ull, pixelsPerStrip);
    const uint32_t maxWatchdogBatch = static_cast<uint32_t>(
        std::clamp<uint64_t>(maxPathsPerDispatch / safePixels, 1ull, 8ull));

    if (totalSpp <= 4u && totalSpp <= maxWatchdogBatch) {
        schedule.push_back(totalSpp);
        return schedule;
    }

    static constexpr std::array<uint32_t, 8> kRamp = {1u, 1u, 2u, 4u, 4u, 8u, 8u, 16u};
    uint32_t remaining = totalSpp;
    size_t stepIdx = 0u;
    while (remaining > 0u) {
        const uint32_t requested =
            (stepIdx < kRamp.size()) ? kRamp[stepIdx] : kRamp.back();
        const uint32_t batch = std::min({remaining, requested, maxWatchdogBatch});
        schedule.push_back(std::max(1u, batch));
        remaining -= std::max(1u, batch);
        ++stepIdx;
    }
    return schedule;
}

[[nodiscard]] MTLAccelerationStructureUsage preferredAccelUsage() noexcept
    API_AVAILABLE(macos(12.0)) {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        return MTLAccelerationStructureUsagePreferFastIntersection;
    }
#endif
    return MTLAccelerationStructureUsageNone;
}

[[nodiscard]] uintptr_t meshCacheKey(const scene::TriangleMesh* meshPtr) noexcept {
    return reinterpret_cast<uintptr_t>(meshPtr);
}

struct CachedHwBlas {
    id<MTLAccelerationStructure> blas = nil;
    const scene::TriangleMesh* sourcePtr = nullptr;
    size_t vertexCount = 0u;
    size_t indexCount = 0u;
    std::weak_ptr<const scene::TriangleMesh> sourceWeak;
};

/// Process-wide cached Metal device, command queue, compiled path-tracing compute pipeline,
/// and cached per-mesh hardware ray-tracing BLASes so subsequent renders and live IPR frames
/// incur zero shader-compilation or BLAS-rebuild overhead. Transient initialization failures are
/// never cached permanently.
struct SharedPathTracerMetalRuntime {
    std::mutex mutex;
    bool initialized = false;
    bool hwRtSupported = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> passPipeline = nil;
    id<MTLComputePipelineState> restirSpatialPipeline = nil;
    id<MTLComputePipelineState> restirShadePipeline = nil;
    id<MTLAccelerationStructure> dummyBlas = nil;
    id<MTLAccelerationStructure> dummyTlas = nil;

    std::mutex blasCacheMutex;
    std::unordered_map<uintptr_t, CachedHwBlas> hwBlasCache;

    static SharedPathTracerMetalRuntime& instance() {
        static SharedPathTracerMetalRuntime runtime;
        return runtime;
    }

    struct DummyAccelPair {
        bool ok = false;
        id<MTLAccelerationStructure> blas = nil;
        id<MTLAccelerationStructure> tlas = nil;
    };

    static DummyAccelPair buildDummyAccelerationStructures(id<MTLDevice> dev,
                                                           id<MTLCommandQueue> q) {
        DummyAccelPair out{};
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                const std::array<glm::vec3, 3> dummyVerts = {
                    glm::vec3{0.0f, 0.0f, 0.0f},
                    glm::vec3{0.0f, 0.0f, 0.0f},
                    glm::vec3{0.0f, 0.0f, 0.0f},
                };
                id<MTLBuffer> dummyVertBuf =
                    [dev newBufferWithBytes:dummyVerts.data()
                                     length:sizeof(dummyVerts)
                                    options:MTLResourceStorageModeShared];
                if (dummyVertBuf == nil) {
                    return out;
                }

                MTLAccelerationStructureTriangleGeometryDescriptor* geoDesc =
                    [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                geoDesc.vertexBuffer = dummyVertBuf;
                geoDesc.vertexBufferOffset = 0u;
                geoDesc.vertexStride = sizeof(glm::vec3);
                if (@available(macOS 13.0, *)) {
                    geoDesc.vertexFormat = MTLAttributeFormatFloat3;
                }
                geoDesc.triangleCount = 1u;
                geoDesc.opaque = YES;

                MTLPrimitiveAccelerationStructureDescriptor* primDesc =
                    [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                primDesc.geometryDescriptors = @[ geoDesc ];
                primDesc.usage = preferredAccelUsage();

                const MTLAccelerationStructureSizes blasSizes =
                    [dev accelerationStructureSizesWithDescriptor:primDesc];
                if (blasSizes.accelerationStructureSize == 0u) {
                    return out;
                }

                const NSUInteger blasScratchLen =
                    alignUp(blasSizes.buildScratchBufferSize, kBlasScratchAlignment);
                if (!checkBufferLengthLimit(dev, static_cast<size_t>(blasScratchLen))) {
                    return out;
                }

                id<MTLAccelerationStructure> builtBlas =
                    [dev newAccelerationStructureWithSize:blasSizes.accelerationStructureSize];
                id<MTLBuffer> blasScratch =
                    [dev newBufferWithLength:blasScratchLen options:MTLResourceStorageModePrivate];
                if (builtBlas == nil || blasScratch == nil) {
                    return out;
                }

                id<MTLCommandBuffer> blasCmd = [q commandBuffer];
                if (blasCmd == nil) {
                    return out;
                }
                id<MTLAccelerationStructureCommandEncoder> blasEnc =
                    [blasCmd accelerationStructureCommandEncoder];
                if (blasEnc == nil) {
                    return out;
                }
                [blasEnc buildAccelerationStructure:builtBlas
                                         descriptor:primDesc
                                      scratchBuffer:blasScratch
                                scratchBufferOffset:0u];
                [blasEnc endEncoding];
                [blasCmd commit];
                [blasCmd waitUntilCompleted];
                if (blasCmd.status != MTLCommandBufferStatusCompleted) {
                    return out;
                }

                MTLAccelerationStructureInstanceDescriptor instDesc{};
                instDesc.transformationMatrix.columns[0] = MTLPackedFloat3Make(1.0f, 0.0f, 0.0f);
                instDesc.transformationMatrix.columns[1] = MTLPackedFloat3Make(0.0f, 1.0f, 0.0f);
                instDesc.transformationMatrix.columns[2] = MTLPackedFloat3Make(0.0f, 0.0f, 1.0f);
                instDesc.transformationMatrix.columns[3] = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
                instDesc.options = MTLAccelerationStructureInstanceOptionOpaque |
                                   MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                instDesc.mask = 0u;
                instDesc.intersectionFunctionTableOffset = 0u;
                instDesc.accelerationStructureIndex = 0u;

                id<MTLBuffer> instBuf =
                    [dev newBufferWithBytes:&instDesc
                                     length:sizeof(instDesc)
                                    options:MTLResourceStorageModeShared];
                if (instBuf == nil) {
                    return out;
                }

                MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                    [MTLInstanceAccelerationStructureDescriptor descriptor];
                tlasDesc.instancedAccelerationStructures = @[ builtBlas ];
                tlasDesc.instanceCount = 1u;
                tlasDesc.instanceDescriptorBuffer = instBuf;
                tlasDesc.instanceDescriptorBufferOffset = 0u;
                tlasDesc.usage = preferredAccelUsage();

                const MTLAccelerationStructureSizes tlasSizes =
                    [dev accelerationStructureSizesWithDescriptor:tlasDesc];
                if (tlasSizes.accelerationStructureSize == 0u) {
                    return out;
                }

                const NSUInteger tlasScratchLen =
                    alignUp(tlasSizes.buildScratchBufferSize, kBlasScratchAlignment);
                if (!checkBufferLengthLimit(dev, static_cast<size_t>(tlasScratchLen))) {
                    return out;
                }

                id<MTLAccelerationStructure> builtTlas =
                    [dev newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
                id<MTLBuffer> tlasScratch =
                    [dev newBufferWithLength:tlasScratchLen options:MTLResourceStorageModePrivate];
                if (builtTlas == nil || tlasScratch == nil) {
                    return out;
                }

                id<MTLCommandBuffer> tlasCmd = [q commandBuffer];
                if (tlasCmd == nil) {
                    return out;
                }
                id<MTLAccelerationStructureCommandEncoder> tlasEnc =
                    [tlasCmd accelerationStructureCommandEncoder];
                if (tlasEnc == nil) {
                    return out;
                }
                [tlasEnc buildAccelerationStructure:builtTlas
                                         descriptor:tlasDesc
                                      scratchBuffer:tlasScratch
                                scratchBufferOffset:0u];
                [tlasEnc endEncoding];
                [tlasCmd commit];
                [tlasCmd waitUntilCompleted];
                if (tlasCmd.status != MTLCommandBufferStatusCompleted) {
                    return out;
                }

                out.ok = true;
                out.blas = builtBlas;
                out.tlas = builtTlas;
                return out;
            }
        }
        return out;
    }

    void pruneExpiredBlasCacheLocked() {
        for (auto it = hwBlasCache.begin(); it != hwBlasCache.end();) {
            if (it->second.sourceWeak.expired()) {
                it = hwBlasCache.erase(it);
            } else {
                ++it;
            }
        }
    }

    void pruneExpiredBlasCache() {
        std::scoped_lock lock(blasCacheMutex);
        pruneExpiredBlasCacheLocked();
    }

    bool acquireMeshBlases(const std::vector<std::shared_ptr<const scene::TriangleMesh>>& meshes,
                           const std::vector<bool>& referenced,
                           std::vector<id<MTLAccelerationStructure>>& outMeshBlases) {
        outMeshBlases.assign(meshes.size(), nil);
        if (!hwRtSupported) {
            return false;
        }

        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                std::vector<size_t> missingIndices;
                {
                    std::scoped_lock lock(blasCacheMutex);
                    pruneExpiredBlasCacheLocked();

                    for (size_t i = 0; i < meshes.size(); ++i) {
                        if (i >= referenced.size() || !referenced[i]) {
                            continue;
                        }
                        const auto& meshPtr = meshes[i];
                        if (!meshPtr || meshPtr->empty()) {
                            return false;
                        }
                        const uintptr_t key = meshCacheKey(meshPtr.get());
                        const auto it = hwBlasCache.find(key);
                        if (it != hwBlasCache.end() && it->second.blas != nil &&
                            it->second.sourcePtr == meshPtr.get() &&
                            it->second.vertexCount == meshPtr->positions.size() &&
                            it->second.indexCount == meshPtr->indices.size()) {
                            const auto alive = it->second.sourceWeak.lock();
                            if (alive && alive.get() == meshPtr.get()) {
                                outMeshBlases[i] = it->second.blas;
                                continue;
                            }
                        }
                        missingIndices.push_back(i);
                    }
                }

                if (missingIndices.empty()) {
                    return true;
                }

                struct PendingBlasBuild {
                    size_t meshIdx = 0;
                    id<MTLBuffer> posBuf = nil;
                    id<MTLBuffer> idxBuf = nil;
                    MTLPrimitiveAccelerationStructureDescriptor* primDesc = nil;
                    id<MTLAccelerationStructure> blas = nil;
                    NSUInteger alignedScratchSize = kBlasScratchAlignment;
                };

                std::vector<PendingBlasBuild> pending;
                pending.reserve(missingIndices.size());

                for (const size_t meshIdx : missingIndices) {
                    const auto& meshPtr = meshes[meshIdx];
                    if (!meshPtr || meshPtr->empty()) {
                        return false;
                    }
                    const scene::TriangleMesh& mesh = *meshPtr;
                    const uint32_t triCount = mesh.triangleCount();
                    const size_t indexCount = static_cast<size_t>(triCount) * 3u;
                    if (triCount == 0u || mesh.positions.empty() ||
                        mesh.indices.size() < indexCount) {
                        return false;
                    }

                    const size_t posBytes = mesh.positions.size() * sizeof(glm::vec3);
                    const size_t idxBytes = indexCount * sizeof(uint32_t);
                    if (!checkBufferLengthLimit(device, posBytes) ||
                        !checkBufferLengthLimit(device, idxBytes)) {
                        return false;
                    }

                    id<MTLBuffer> posBuf =
                        [device newBufferWithBytes:mesh.positions.data()
                                            length:static_cast<NSUInteger>(posBytes)
                                           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> idxBuf =
                        [device newBufferWithBytes:mesh.indices.data()
                                            length:static_cast<NSUInteger>(idxBytes)
                                           options:MTLResourceStorageModeShared];
                    if (posBuf == nil || idxBuf == nil) {
                        return false;
                    }

                    MTLAccelerationStructureTriangleGeometryDescriptor* geoDesc =
                        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                    geoDesc.vertexBuffer = posBuf;
                    geoDesc.vertexBufferOffset = 0u;
                    geoDesc.vertexStride = sizeof(glm::vec3);
                    if (@available(macOS 13.0, *)) {
                        geoDesc.vertexFormat = MTLAttributeFormatFloat3;
                    }
                    geoDesc.indexBuffer = idxBuf;
                    geoDesc.indexBufferOffset = 0u;
                    geoDesc.indexType = MTLIndexTypeUInt32;
                    geoDesc.triangleCount = static_cast<NSUInteger>(triCount);
                    geoDesc.opaque = YES;

                    MTLPrimitiveAccelerationStructureDescriptor* primDesc =
                        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                    primDesc.geometryDescriptors = @[ geoDesc ];
                    primDesc.usage = preferredAccelUsage();

                    const MTLAccelerationStructureSizes sizes =
                        [device accelerationStructureSizesWithDescriptor:primDesc];
                    if (sizes.accelerationStructureSize == 0u) {
                        return false;
                    }
                    const NSUInteger alignedScratch =
                        alignUp(sizes.buildScratchBufferSize, kBlasScratchAlignment);
                    if (!checkBufferLengthLimit(device, static_cast<size_t>(alignedScratch))) {
                        return false;
                    }

                    id<MTLAccelerationStructure> blas =
                        [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                    if (blas == nil) {
                        return false;
                    }

                    PendingBlasBuild item{};
                    item.meshIdx = meshIdx;
                    item.posBuf = posBuf;
                    item.idxBuf = idxBuf;
                    item.primDesc = primDesc;
                    item.blas = blas;
                    item.alignedScratchSize = alignedScratch;
                    pending.push_back(std::move(item));
                }

                // Allocate strictly disjoint 256-byte-aligned scratch slices per concurrent BLAS
                // build inside each command encoder batch (never aliasing offset 0), respecting
                // `device.maxBufferLength` (C4-020, C4-034).
                const uint64_t devMaxBuf = static_cast<uint64_t>(device.maxBufferLength);
                const uint64_t batchScratchLimit =
                    (devMaxBuf > 0ull) ? std::min<uint64_t>(devMaxBuf, 256ull * 1024ull * 1024ull)
                                       : (256ull * 1024ull * 1024ull);

                size_t cursor = 0u;
                while (cursor < pending.size()) {
                    @autoreleasepool {
                        size_t batchEnd = cursor;
                        uint64_t batchScratchBytes = 0ull;
                        std::vector<NSUInteger> offsets;
                        while (batchEnd < pending.size()) {
                            const uint64_t itemBytes =
                                static_cast<uint64_t>(pending[batchEnd].alignedScratchSize);
                            if (batchEnd > cursor &&
                                (batchScratchBytes > batchScratchLimit - itemBytes)) {
                                break;
                            }
                            offsets.push_back(static_cast<NSUInteger>(batchScratchBytes));
                            batchScratchBytes += itemBytes;
                            ++batchEnd;
                        }

                        if (!checkBufferLengthLimit(device,
                                                    static_cast<size_t>(batchScratchBytes))) {
                            return false;
                        }
                        id<MTLBuffer> scratchBuf = [device
                            newBufferWithLength:static_cast<NSUInteger>(batchScratchBytes)
                                        options:MTLResourceStorageModePrivate];
                        if (scratchBuf == nil) {
                            return false;
                        }

                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        if (cmd == nil) {
                            return false;
                        }
                        id<MTLAccelerationStructureCommandEncoder> accelEnc =
                            [cmd accelerationStructureCommandEncoder];
                        if (accelEnc == nil) {
                            return false;
                        }

                        for (size_t bi = cursor; bi < batchEnd; ++bi) {
                            [accelEnc buildAccelerationStructure:pending[bi].blas
                                                      descriptor:pending[bi].primDesc
                                                   scratchBuffer:scratchBuf
                                             scratchBufferOffset:offsets[bi - cursor]];
                        }
                        [accelEnc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status != MTLCommandBufferStatusCompleted) {
                            return false;
                        }

                        cursor = batchEnd;
                    }
                }

                {
                    std::scoped_lock lock(blasCacheMutex);
                    pruneExpiredBlasCacheLocked();
                    for (const PendingBlasBuild& item : pending) {
                        const auto& meshPtr = meshes[item.meshIdx];
                        const uintptr_t key = meshCacheKey(meshPtr.get());
                        CachedHwBlas entry{};
                        entry.blas = item.blas;
                        entry.sourcePtr = meshPtr.get();
                        entry.vertexCount = meshPtr->positions.size();
                        entry.indexCount = meshPtr->indices.size();
                        entry.sourceWeak = meshPtr;
                        hwBlasCache[key] = std::move(entry);
                        outMeshBlases[item.meshIdx] = item.blas;
                    }
                }
                return true;
            }
        }
        return false;
    }

    bool ensureInitialized(std::string& outError) {
        std::scoped_lock lock(mutex);
        if (initialized && device != nil && queue != nil && passPipeline != nil &&
            restirSpatialPipeline != nil && restirShadePipeline != nil) {
            return true;
        }

        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                outError = "No Metal GPU device available on this system";
                return false;
            }

            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                outError = "Failed to create Metal command queue for Path Tracer";
                return false;
            }

            bool detectedHwRt = false;
            id<MTLAccelerationStructure> builtDummyBlas = nil;
            id<MTLAccelerationStructure> builtDummyTlas = nil;
            if (@available(macOS 12.0, *)) {
                detectedHwRt = ([dev supportsRaytracing] == YES);
            }
            if (detectedHwRt) {
                DummyAccelPair dummyPair = buildDummyAccelerationStructures(dev, q);
                if (dummyPair.ok) {
                    builtDummyBlas = dummyPair.blas;
                    builtDummyTlas = dummyPair.tlas;
                } else {
                    core::logWarn(
                        "PathTracerMetal",
                        "Failed to build dummy Metal acceleration structures; falling back to software BVH");
                    detectedHwRt = false;
                }
            }

            NSError* error = nil;
            const std::string shaderSrc = pathtracerMetalShaderSource();
            NSString* source = [[NSString alloc] initWithBytes:shaderSrc.data()
                                                        length:shaderSrc.size()
                                                      encoding:NSUTF8StringEncoding];
            if (source == nil) {
                outError = "Failed to encode Metal path-tracing shader source as UTF-8";
                return false;
            }

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.preprocessorMacros = @{@"RS_METAL_HAS_HW_RT" : detectedHwRt ? @1 : @0};
            if (detectedHwRt) {
                if (@available(macOS 13.0, *)) {
                    opts.languageVersion = MTLLanguageVersion3_0;
                } else if (@available(macOS 12.0, *)) {
                    opts.languageVersion = MTLLanguageVersion2_4;
                }
            }
#if defined(__MAC_15_0)
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeRelaxed;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
#endif

            id<MTLLibrary> library = [dev newLibraryWithSource:source options:opts error:&error];
            if (library == nil) {
                outError = std::string{"Failed to compile Metal path-tracing shader: "} +
                           nsErrorToString(error);
                return false;
            }

            id<MTLFunction> passFn = [library newFunctionWithName:@"pathtracePassKernel"];
            id<MTLFunction> restirSpatialFn =
                [library newFunctionWithName:@"restirSpatialReuseKernel"];
            id<MTLFunction> restirShadeFn = [library newFunctionWithName:@"restirShadeKernel"];
            if (passFn == nil || restirSpatialFn == nil || restirShadeFn == nil) {
                outError = "Missing expected Metal path-tracing compute entry point";
                return false;
            }

            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:passFn error:&error];
            if (pso == nil) {
                outError = std::string{"Failed to create Metal path-tracing pipeline: "} +
                           nsErrorToString(error);
                return false;
            }

            id<MTLComputePipelineState> spatialPso =
                [dev newComputePipelineStateWithFunction:restirSpatialFn error:&error];
            if (spatialPso == nil) {
                outError = std::string{"Failed to create Metal ReSTIR spatial pipeline: "} +
                           nsErrorToString(error);
                return false;
            }

            id<MTLComputePipelineState> shadePso =
                [dev newComputePipelineStateWithFunction:restirShadeFn error:&error];
            if (shadePso == nil) {
                outError = std::string{"Failed to create Metal ReSTIR shade pipeline: "} +
                           nsErrorToString(error);
                return false;
            }

            device = dev;
            queue = q;
            passPipeline = pso;
            restirSpatialPipeline = spatialPso;
            restirShadePipeline = shadePso;
            hwRtSupported = detectedHwRt;
            dummyBlas = builtDummyBlas;
            dummyTlas = builtDummyTlas;
            initialized = true;

            const char* devUtf8 = (device.name != nil) ? [device.name UTF8String] : nullptr;
            const std::string devName =
                (devUtf8 != nullptr) ? std::string{devUtf8} : std::string{"Unknown Metal GPU"};
            if (hwRtSupported) {
                core::logInfo("PathTracerMetal",
                              "Hardware Ray Tracing active on " + devName +
                                  " (MTLAccelerationStructure + cached mesh BLASes)");
            } else {
                core::logInfo("PathTracerMetal",
                              "Software BVH traversal active on " + devName +
                                  " (hardware ray tracing unavailable)");
            }
        }
        return true;
    }

    [[nodiscard]] bool hasMetalDevice() noexcept {
        @autoreleasepool {
            return MTLCreateSystemDefaultDevice() != nil;
        }
    }

    [[nodiscard]] std::string queryMetalDeviceName() {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil || dev.name == nil) {
                return {};
            }
            const char* utf8 = [dev.name UTF8String];
            return utf8 != nullptr ? std::string{utf8} : std::string{};
        }
    }
};

} // namespace

struct PathTracerMetalEngine::Impl {
    // Metal runtime objects live in SharedPathTracerMetalRuntime; per-render buffers live inside
    // the worker thread's @autoreleasepool for deterministic deallocation.
};

PathTracerMetalEngine::PathTracerMetalEngine() : m_impl(std::make_unique<Impl>()) {}

PathTracerMetalEngine::~PathTracerMetalEngine() {
    cancel();
    wait();
}

bool PathTracerMetalEngine::isAvailable() noexcept {
    return SharedPathTracerMetalRuntime::instance().hasMetalDevice();
}

std::string PathTracerMetalEngine::deviceName() {
    return SharedPathTracerMetalRuntime::instance().queryMetalDeviceName();
}

core::Result<void>
PathTracerMetalEngine::startRender(std::shared_ptr<const SceneSnapshot> snapshot,
                                   const RenderConfig& config,
                                   scene::Framebuffer& targetFramebuffer) {
    if (!snapshot) {
        return core::Result<void>::err(
            "Cannot start Metal path-tracer render with null scene snapshot");
    }
    if (config.width == 0u || config.height == 0u || config.width > 16384u ||
        config.height > 16384u) {
        return core::Result<void>::err("Render resolution must be in 1..16384");
    }

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Account accurately for unified GPU/CPU peak memory:
    // - Render phase (no denoise): Framebuffer (16 B/px) + GPU accumBuf (16 B/px) + strip staging
    //   (16 B/px on stripPixelCap).
    // - Render phase (denoise): + GPU aux AOV/Welford buffers (40 B/px) + Framebuffer AOVs/variance
    //   (28 B/px) + aux strip staging (28 B/px on stripPixelCap) = 100 B/px + 44 B/stripPx.
    // - Denoise phase (after releasing GPU accum/aux buffers): Framebuffer + AOVs (44 B/px) +
    //   denoiser snapshot/guide/ping-pong buffers (~85 B/px) = ~129 B/px peak (C4-010).
    const uint64_t stripPixelCap = std::min(pixelCount64, kMaxPixelsPerSingleStrip);
    const bool restirSpatialRequested =
        config.ptEnableRestirDi && config.enableNextEventEstimation &&
        (std::clamp(config.ptRestirSpatialPasses, 0u, kRestirMaxSpatialPasses) > 0u) &&
        (!snapshot->compiledLights.empty() || snapshot->emissiveTable.valid());
    const uint64_t restirBytes =
        restirSpatialRequested
            ? (pixelCount64 * 2ull * static_cast<uint64_t>(kGpuRestirPixelBytes))
            : 0ull;
    const uint64_t estimatedBytes =
        config.enableDenoise
            ? std::max(pixelCount64 * 100ull + stripPixelCap * 44ull + restirBytes,
                       pixelCount64 * 129ull)
            : (pixelCount64 * 32ull + stripPixelCap * 16ull + restirBytes);
    if (estimatedBytes > kMaxFramebufferBytes) {
        return core::Result<void>::err(
            "Requested resolution exceeds safe 8 GiB unified GPU/CPU memory budget");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("A Metal path-tracer render is already in progress");
    }

    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }

    std::string runtimeErr;
    if (!SharedPathTracerMetalRuntime::instance().ensureInitialized(runtimeErr)) {
        return core::Result<void>::err(runtimeErr);
    }

    const auto startClock = std::chrono::steady_clock::now();
    m_cancelRequested.store(false, std::memory_order_release);
    m_passesCompleted.store(0u, std::memory_order_release);
    m_raysCast.store(0ull, std::memory_order_release);
    m_samplesEvaluated.store(0ull, std::memory_order_release);
    m_pixelsCompleted.store(0ull, std::memory_order_release);
    m_staticErrorMessage.store(nullptr, std::memory_order_release);

    {
        std::scoped_lock lock(m_stateMutex);
        m_startTime = startClock;
        m_progress = RenderProgress{};
        m_progress.state = RenderState::Running;
    }
    m_running.store(true, std::memory_order_release);

    try {
        m_workerThread = std::thread([this, snapshot = std::move(snapshot), config,
                                      framebuffer = &targetFramebuffer, startClock]() {
            struct RunningGuard {
                std::atomic<bool>& flag;
                ~RunningGuard() noexcept { flag.store(false, std::memory_order_release); }
            } runningGuard{m_running};

            auto isCancelled = [&]() noexcept -> bool {
                return m_cancelRequested.load(std::memory_order_acquire);
            };

            auto markFailedStatic = [&](const char* staticMsg) noexcept {
                const auto now = std::chrono::steady_clock::now();
                m_staticErrorMessage.store(staticMsg, std::memory_order_release);
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage.clear();
                m_progress.elapsedMs =
                    std::chrono::duration<double, std::milli>(now - startClock).count();
                m_progress.finalizing = false;
            };

            auto markFailed = [&](const std::string& msg) noexcept {
                const auto now = std::chrono::steady_clock::now();
                try {
                    m_staticErrorMessage.store(nullptr, std::memory_order_release);
                    std::scoped_lock lock(m_stateMutex);
                    m_progress.state = RenderState::Failed;
                    m_progress.errorMessage = msg;
                    m_progress.elapsedMs =
                        std::chrono::duration<double, std::milli>(now - startClock).count();
                    m_progress.finalizing = false;
                } catch (...) {
                    markFailedStatic(kOomErrorMsg);
                }
            };

            auto markCancelled = [&]() noexcept {
                const auto now = std::chrono::steady_clock::now();
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Cancelled;
                m_progress.finalizing = false;
                m_progress.elapsedMs =
                    std::chrono::duration<double, std::milli>(now - startClock).count();
            };

            try {
                @autoreleasepool {
                    auto& rt = SharedPathTracerMetalRuntime::instance();
                    MtlDevice device = rt.device;
                    MtlCommandQueue queue = rt.queue;
                    std::string bufErr;

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    const float safeExposure =
                        (std::isfinite(config.exposure) && config.exposure > 0.0f)
                            ? config.exposure
                            : 1.0f;
                    const glm::vec3 safeBgColor = sanitizeColorNonNeg(config.backgroundColor);
                    const glm::vec3 safeFogColor = sanitizeColorNonNeg(config.fogColor);

                    const size_t kMaxU32 =
                        static_cast<size_t>(std::numeric_limits<uint32_t>::max());

                    // 1. Pack ALL scene, acceleration, texture, and GPU working buffers BEFORE
                    //    touching `targetFramebuffer` so setup errors or cancellation never wipe
                    //    the previous rendered image (C4-009).
                    const size_t objCount = snapshot->objects.size();
                    const size_t lightCount = snapshot->compiledLights.size();
                    if (objCount > kMaxU32 || lightCount > kMaxU32) {
                        markFailed(
                            "Scene object or light count exceeds 32-bit Metal GPU indexing limits");
                        return;
                    }

                    // 1a. Pack SceneSnapshot objects into Metal shared unified memory.
                    MtlBuffer objBuf = allocTypedBuffer(device, objCount, sizeof(GpuPtObject),
                                                        MTLResourceStorageModeShared, "objects",
                                                        bufErr);
                    if (objBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    auto* gpuObjs = static_cast<GpuPtObject*>(objBuf.contents);
                    if (objCount == 0u) {
                        std::memset(gpuObjs, 0, sizeof(GpuPtObject));
                    }
                    bool anyAlphaObjects = snapshot->hasAlphaObjects;
                    for (size_t i = 0; i < objCount; ++i) {
                        const CompiledObject& src = snapshot->objects[i];
                        GpuPtObject& dst = gpuObjs[i];
                        const uint32_t alphaModeU32 = alphaModeToU32(src.material.alphaMode);
                        if (alphaModeU32 != 0u) {
                            anyAlphaObjects = true;
                        }

                        dst.invRow0[0] = src.invLinear[0][0];
                        dst.invRow0[1] = src.invLinear[1][0];
                        dst.invRow0[2] = src.invLinear[2][0];
                        dst.invRow0[3] = src.invTranslation.x;

                        dst.invRow1[0] = src.invLinear[0][1];
                        dst.invRow1[1] = src.invLinear[1][1];
                        dst.invRow1[2] = src.invLinear[2][1];
                        dst.invRow1[3] = src.invTranslation.y;

                        dst.invRow2[0] = src.invLinear[0][2];
                        dst.invRow2[1] = src.invLinear[1][2];
                        dst.invRow2[2] = src.invLinear[2][2];
                        dst.invRow2[3] = src.invTranslation.z;

                        dst.normRow0[0] = src.normalMatrix[0][0];
                        dst.normRow0[1] = src.normalMatrix[1][0];
                        dst.normRow0[2] = src.normalMatrix[2][0];
                        dst.normRow0[3] =
                            std::clamp(sanitizeFinite(src.material.opacity, 1.0f), 0.0f, 1.0f);

                        dst.normRow1[0] = src.normalMatrix[0][1];
                        dst.normRow1[1] = src.normalMatrix[1][1];
                        dst.normRow1[2] = src.normalMatrix[2][1];
                        dst.normRow1[3] =
                            std::clamp(sanitizeFinite(src.material.alphaCutoff, 0.5f), 0.0f, 1.0f);

                        dst.normRow2[0] = src.normalMatrix[0][2];
                        dst.normRow2[1] = src.normalMatrix[1][2];
                        dst.normRow2[2] = src.normalMatrix[2][2];
                        dst.normRow2[3] = std::clamp(
                            sanitizeFinite(src.material.subsurfaceAnisotropy, 0.0f), -0.9f, 0.9f);

                        dst.modelRow0[0] = src.modelMatrix[0][0];
                        dst.modelRow0[1] = src.modelMatrix[1][0];
                        dst.modelRow0[2] = src.modelMatrix[2][0];
                        dst.modelRow0[3] = src.modelMatrix[3][0];

                        dst.modelRow1[0] = src.modelMatrix[0][1];
                        dst.modelRow1[1] = src.modelMatrix[1][1];
                        dst.modelRow1[2] = src.modelMatrix[2][1];
                        dst.modelRow1[3] = src.modelMatrix[3][1];

                        dst.modelRow2[0] = src.modelMatrix[0][2];
                        dst.modelRow2[1] = src.modelMatrix[1][2];
                        dst.modelRow2[2] = src.modelMatrix[2][2];
                        dst.modelRow2[3] = src.modelMatrix[3][2];

                        dst.aabbMin[0] = src.worldAabb.min.x;
                        dst.aabbMin[1] = src.worldAabb.min.y;
                        dst.aabbMin[2] = src.worldAabb.min.z;
                        dst.aabbMin[3] =
                            std::clamp(sanitizeFinite(src.material.dispersion, 0.0f), 0.0f, 5.0f);

                        dst.aabbMax[0] = src.worldAabb.max.x;
                        dst.aabbMax[1] = src.worldAabb.max.y;
                        dst.aabbMax[2] = src.worldAabb.max.z;
                        dst.aabbMax[3] = static_cast<float>(
                            std::clamp(src.material.mediumPriority, int32_t{-100}, int32_t{100}));

                        // Clamp reflective albedo to [0, 1] for physical energy conservation
                        // (C4-021).
                        dst.albedoMetallic[0] =
                            std::clamp(sanitizeFinite(src.material.albedo.r, 0.0f), 0.0f, 1.0f);
                        dst.albedoMetallic[1] =
                            std::clamp(sanitizeFinite(src.material.albedo.g, 0.0f), 0.0f, 1.0f);
                        dst.albedoMetallic[2] =
                            std::clamp(sanitizeFinite(src.material.albedo.b, 0.0f), 0.0f, 1.0f);
                        dst.albedoMetallic[3] =
                            std::clamp(sanitizeFinite(src.material.metallic, 0.0f), 0.0f, 1.0f);

                        dst.emissionRoughness[0] =
                            std::max(sanitizeFinite(src.material.emission.r, 0.0f), 0.0f);
                        dst.emissionRoughness[1] =
                            std::max(sanitizeFinite(src.material.emission.g, 0.0f), 0.0f);
                        dst.emissionRoughness[2] =
                            std::max(sanitizeFinite(src.material.emission.b, 0.0f), 0.0f);
                        dst.emissionRoughness[3] =
                            std::clamp(sanitizeFinite(src.material.roughness, 0.5f), 0.0f, 1.0f);

                        dst.pbrParams[0] =
                            std::clamp(sanitizeFinite(src.material.transmission, 0.0f), 0.0f, 1.0f);
                        dst.pbrParams[1] =
                            std::max(sanitizeFinite(src.material.ior, 1.5f), 1.0001f);
                        dst.pbrParams[2] =
                            std::clamp(sanitizeFinite(src.material.anisotropy, 0.0f), -1.0f, 1.0f);
                        dst.pbrParams[3] =
                            sanitizeFinite(src.material.anisotropyRotationDeg, 0.0f) *
                            core::kDegToRad;

                        dst.coatParams[0] =
                            std::clamp(sanitizeFinite(src.material.clearcoat, 0.0f), 0.0f, 1.0f);
                        dst.coatParams[1] = std::clamp(
                            sanitizeFinite(src.material.clearcoatRoughness, 0.05f), 0.01f, 1.0f);
                        dst.coatParams[2] = std::clamp(
                            sanitizeFinite(src.material.normalStrength, 1.0f), 0.0f, 4.0f);
                        dst.coatParams[3] =
                            std::max(sanitizeFinite(src.material.emissiveStrength, 1.0f), 0.0f);

                        dst.volumeParams[0] = std::clamp(
                            sanitizeFinite(src.material.volumeAttenuationColor.r, 1.0f), 1e-4f,
                            1.0f);
                        dst.volumeParams[1] = std::clamp(
                            sanitizeFinite(src.material.volumeAttenuationColor.g, 1.0f), 1e-4f,
                            1.0f);
                        dst.volumeParams[2] = std::clamp(
                            sanitizeFinite(src.material.volumeAttenuationColor.b, 1.0f), 1e-4f,
                            1.0f);
                        const float volDist =
                            sanitizeFinite(src.material.volumeAttenuationDistance, 0.0f);
                        dst.volumeParams[3] = (volDist > 0.0f) ? volDist : 0.0f;

                        dst.meshAndTex0[0] = src.meshIndex;
                        dst.meshAndTex0[1] = src.albedoTexIndex;
                        dst.meshAndTex0[2] = src.normalTexIndex;
                        dst.meshAndTex0[3] = src.metallicRoughnessTexIndex;

                        dst.primAndTex1[0] = src.emissiveTexIndex;
                        dst.primAndTex1[1] = static_cast<int32_t>(primitiveTypeToU32(src.primitive));
                        dst.primAndTex1[2] =
                            (i < snapshot->emissiveTable.objectOffsets.size())
                                ? snapshot->emissiveTable.objectOffsets[i]
                                : -1;
                        dst.primAndTex1[3] = static_cast<int32_t>(alphaModeU32);

                        dst.sheenParams[0] = std::clamp(
                            sanitizeFinite(src.material.sheenColor.r, 0.0f), 0.0f, 1.0f);
                        dst.sheenParams[1] = std::clamp(
                            sanitizeFinite(src.material.sheenColor.g, 0.0f), 0.0f, 1.0f);
                        dst.sheenParams[2] = std::clamp(
                            sanitizeFinite(src.material.sheenColor.b, 0.0f), 0.0f, 1.0f);
                        dst.sheenParams[3] = std::clamp(
                            sanitizeFinite(src.material.sheenRoughness, 0.5f), 0.01f, 1.0f);

                        dst.iridescenceParams[0] = std::clamp(
                            sanitizeFinite(src.material.iridescence, 0.0f), 0.0f, 1.0f);
                        dst.iridescenceParams[1] = std::clamp(
                            sanitizeFinite(src.material.iridescenceIor, 1.3f), 1.0f, 3.0f);
                        dst.iridescenceParams[2] = std::clamp(
                            sanitizeFinite(src.material.iridescenceThicknessMin, 100.0f), 0.0f,
                            2000.0f);
                        dst.iridescenceParams[3] = std::clamp(
                            sanitizeFinite(src.material.iridescenceThicknessMax, 400.0f), 0.0f,
                            2000.0f);

                        dst.tex2[0] = src.sheenColorTexIndex;
                        dst.tex2[1] = src.sheenRoughnessTexIndex;
                        dst.tex2[2] = src.iridescenceTexIndex;
                        dst.tex2[3] = src.iridescenceThicknessTexIndex;

                        dst.sssParams[0] = std::clamp(
                            sanitizeFinite(src.material.subsurfaceRadius.r, 1.0f), 0.001f, 100.0f);
                        dst.sssParams[1] = std::clamp(
                            sanitizeFinite(src.material.subsurfaceRadius.g, 0.2f), 0.001f, 100.0f);
                        dst.sssParams[2] = std::clamp(
                            sanitizeFinite(src.material.subsurfaceRadius.b, 0.1f), 0.001f, 100.0f);
                        dst.sssParams[3] = std::clamp(
                            sanitizeFinite(src.material.subsurfaceWeight, 0.0f), 0.0f, 1.0f);
                    }

                    // 1b. Pack Lights (Point, Directional, Rectangular Area).
                    MtlBuffer lightBuf = allocTypedBuffer(device, lightCount, sizeof(GpuPtLight),
                                                          MTLResourceStorageModeShared, "lights",
                                                          bufErr);
                    if (lightBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    auto* gpuLights = static_cast<GpuPtLight*>(lightBuf.contents);
                    if (lightCount == 0u) {
                        std::memset(gpuLights, 0, sizeof(GpuPtLight));
                    }
                    bool anyAreaLights = snapshot->hasAreaLights;
                    for (size_t i = 0; i < lightCount; ++i) {
                        const CompiledLight& src = snapshot->compiledLights[i];
                        GpuPtLight& dst = gpuLights[i];

                        float typeF = 0.0f;
                        if (src.type == scene::LightType::Directional) {
                            typeF = 1.0f;
                        } else if (src.type == scene::LightType::Area) {
                            typeF = 2.0f;
                            anyAreaLights = true;
                        }

                        dst.posAndType[0] = src.position.x;
                        dst.posAndType[1] = src.position.y;
                        dst.posAndType[2] = src.position.z;
                        dst.posAndType[3] = typeF;

                        if (src.type == scene::LightType::Point) {
                            dst.dirAndRadius[0] = 0.0f;
                            dst.dirAndRadius[1] = 0.0f;
                            dst.dirAndRadius[2] = 0.0f;
                            dst.dirAndRadius[3] = std::max(sanitizeFinite(src.radius, 0.0f), 0.0f);
                        } else if (src.type == scene::LightType::Directional) {
                            dst.dirAndRadius[0] = src.dirToLight.x;
                            dst.dirAndRadius[1] = src.dirToLight.y;
                            dst.dirAndRadius[2] = src.dirToLight.z;
                            dst.dirAndRadius[3] = std::clamp(
                                sanitizeFinite(src.angularRadiusRad, 0.0f), 0.0f,
                                45.0f * core::kDegToRad);
                        } else {
                            dst.dirAndRadius[0] = src.emitNormal.x;
                            dst.dirAndRadius[1] = src.emitNormal.y;
                            dst.dirAndRadius[2] = src.emitNormal.z;
                            dst.dirAndRadius[3] = 0.0f;
                        }

                        dst.axisUAndWidth[0] = src.axisU.x;
                        dst.axisUAndWidth[1] = src.axisU.y;
                        dst.axisUAndWidth[2] = src.axisU.z;
                        dst.axisUAndWidth[3] = std::max(sanitizeFinite(src.width, 2.0f), 0.01f);

                        dst.axisVAndHeight[0] = src.axisV.x;
                        dst.axisVAndHeight[1] = src.axisV.y;
                        dst.axisVAndHeight[2] = src.axisV.z;
                        dst.axisVAndHeight[3] = std::max(sanitizeFinite(src.height, 2.0f), 0.01f);

                        dst.radianceAndFlags[0] =
                            std::max(sanitizeFinite(src.radiance.r, 0.0f), 0.0f);
                        dst.radianceAndFlags[1] =
                            std::max(sanitizeFinite(src.radiance.g, 0.0f), 0.0f);
                        dst.radianceAndFlags[2] =
                            std::max(sanitizeFinite(src.radiance.b, 0.0f), 0.0f);
                        dst.radianceAndFlags[3] = src.doubleSided ? 1.0f : 0.0f;
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1c. Hardware Ray Tracing BLAS Cache + Per-Render TLAS (macOS 12+ Apple
                    //     Silicon).
                    const size_t meshCount = snapshot->meshes.size();
                    bool useHwRt = false;
                    uint32_t hwInstanceCount = 0u;
                    MtlAccelStruct activeTlas = nil;
                    std::vector<MtlAccelStruct> activeBlasHolders;
                    std::vector<MtlUnretainedResource> activeBlasResources;
                    MtlBuffer hwInstanceObjBuf = nil;

                    if (rt.hwRtSupported) {
                        activeTlas = rt.dummyTlas;
                        if (rt.dummyBlas != nil) {
                            activeBlasHolders.push_back(rt.dummyBlas);
                        }

                        std::vector<uint32_t> meshObjectIndices;
                        std::vector<bool> meshReferenced(meshCount, false);
                        bool allMeshRefsValid = true;
                        meshObjectIndices.reserve(objCount);
                        for (size_t i = 0; i < objCount; ++i) {
                            const CompiledObject& src = snapshot->objects[i];
                            if (src.primitive != scene::PrimitiveType::Mesh) {
                                continue;
                            }
                            if (src.meshIndex < 0 ||
                                static_cast<size_t>(src.meshIndex) >= meshCount) {
                                allMeshRefsValid = false;
                                break;
                            }
                            const auto& meshPtr =
                                snapshot->meshes[static_cast<size_t>(src.meshIndex)];
                            if (!meshPtr || meshPtr->empty()) {
                                allMeshRefsValid = false;
                                break;
                            }
                            meshReferenced[static_cast<size_t>(src.meshIndex)] = true;
                            meshObjectIndices.push_back(static_cast<uint32_t>(i));
                        }

                        if (!config.useBvh || meshObjectIndices.empty() || !allMeshRefsValid) {
                            // Prune expired BLAS entries even on pure-analytic scenes so deleted
                            // models free GPU memory immediately.
                            rt.pruneExpiredBlasCache();
                        } else {
                            if (@available(macOS 12.0, *)) {
                                @autoreleasepool {
                                    std::vector<MtlAccelStruct> meshBlases;
                                    if (rt.acquireMeshBlases(snapshot->meshes, meshReferenced,
                                                             meshBlases)) {
                                        NSMutableArray<MtlAccelStruct>* uniqueBlases =
                                            [NSMutableArray arrayWithCapacity:meshCount];
                                        std::vector<MtlAccelStruct> sceneBlasHolders;
                                        std::vector<int32_t> meshToBlasIdx(meshCount, -1);
                                        sceneBlasHolders.reserve(meshCount);
                                        for (size_t m = 0; m < meshCount; ++m) {
                                            if (meshReferenced[m] && meshBlases[m] != nil) {
                                                meshToBlasIdx[m] =
                                                    static_cast<int32_t>(sceneBlasHolders.size());
                                                sceneBlasHolders.push_back(meshBlases[m]);
                                                [uniqueBlases addObject:meshBlases[m]];
                                            }
                                        }

                                        const size_t instCount = meshObjectIndices.size();
                                        std::string hwErr;
                                        MtlBuffer instDescBuf = allocTypedBuffer(
                                            device, instCount,
                                            sizeof(MTLAccelerationStructureInstanceDescriptor),
                                            MTLResourceStorageModeShared, "hwInstDescs", hwErr);
                                        MtlBuffer instObjBuf = allocTypedBuffer(
                                            device, instCount, sizeof(uint32_t),
                                            MTLResourceStorageModeShared, "hwInstObjs", hwErr);

                                        if (instDescBuf != nil && instObjBuf != nil &&
                                            !sceneBlasHolders.empty()) {
                                            auto* instDescs = static_cast<
                                                MTLAccelerationStructureInstanceDescriptor*>(
                                                instDescBuf.contents);
                                            auto* instToObj =
                                                static_cast<uint32_t*>(instObjBuf.contents);
                                            for (size_t instIdx = 0; instIdx < instCount;
                                                 ++instIdx) {
                                                const uint32_t objIdx = meshObjectIndices[instIdx];
                                                const CompiledObject& src =
                                                    snapshot->objects[objIdx];
                                                MTLAccelerationStructureInstanceDescriptor& d =
                                                    instDescs[instIdx];
                                                d = MTLAccelerationStructureInstanceDescriptor{};
                                                for (int col = 0; col < 4; ++col) {
                                                    d.transformationMatrix.columns[col] =
                                                        MTLPackedFloat3Make(
                                                            src.modelMatrix[col][0],
                                                            src.modelMatrix[col][1],
                                                            src.modelMatrix[col][2]);
                                                }
                                                d.options =
                                                    MTLAccelerationStructureInstanceOptionOpaque |
                                                    MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                                                d.mask = 0xFFu;
                                                d.intersectionFunctionTableOffset = 0u;
                                                d.accelerationStructureIndex =
                                                    static_cast<uint32_t>(meshToBlasIdx[static_cast<
                                                        size_t>(src.meshIndex)]);
                                                instToObj[instIdx] = objIdx;
                                            }

                                            MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                                                [MTLInstanceAccelerationStructureDescriptor
                                                    descriptor];
                                            tlasDesc.instancedAccelerationStructures = uniqueBlases;
                                            tlasDesc.instanceCount =
                                                static_cast<NSUInteger>(instCount);
                                            tlasDesc.instanceDescriptorBuffer = instDescBuf;
                                            tlasDesc.instanceDescriptorBufferOffset = 0u;
                                            tlasDesc.usage = preferredAccelUsage();

                                            const MTLAccelerationStructureSizes tlasSizes =
                                                [device
                                                    accelerationStructureSizesWithDescriptor:
                                                        tlasDesc];
                                            const NSUInteger tlasScratchLen =
                                                alignUp(tlasSizes.buildScratchBufferSize,
                                                        kBlasScratchAlignment);
                                            MtlAccelStruct builtTlas =
                                                (tlasSizes.accelerationStructureSize > 0u)
                                                    ? [device
                                                          newAccelerationStructureWithSize:
                                                              tlasSizes.accelerationStructureSize]
                                                    : nil;
                                            MtlBuffer tlasScratch =
                                                checkBufferLengthLimit(
                                                    device, static_cast<size_t>(tlasScratchLen))
                                                    ? [device newBufferWithLength:tlasScratchLen
                                                                          options:
                                                                              MTLResourceStorageModePrivate]
                                                    : nil;

                                            if (builtTlas != nil && tlasScratch != nil) {
                                                MtlCommandBuffer tlasCmd = [queue commandBuffer];
                                                MtlAccelCommandEncoder tlasEnc =
                                                    (tlasCmd != nil)
                                                        ? [tlasCmd
                                                              accelerationStructureCommandEncoder]
                                                        : nil;
                                                if (tlasCmd != nil && tlasEnc != nil) {
                                                    [tlasEnc buildAccelerationStructure:builtTlas
                                                                             descriptor:tlasDesc
                                                                          scratchBuffer:tlasScratch
                                                                    scratchBufferOffset:0u];
                                                    [tlasEnc endEncoding];
                                                    [tlasCmd commit];
                                                    [tlasCmd waitUntilCompleted];
                                                    if (tlasCmd.status ==
                                                        MTLCommandBufferStatusCompleted) {
                                                        useHwRt = true;
                                                        hwInstanceCount =
                                                            static_cast<uint32_t>(instCount);
                                                        activeTlas = builtTlas;
                                                        activeBlasHolders =
                                                            std::move(sceneBlasHolders);
                                                        hwInstanceObjBuf = instObjBuf;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (!useHwRt) {
                                        core::logWarn(
                                            "PathTracerMetal",
                                            "Hardware TLAS/BLAS build failed for scene; falling "
                                            "back to software Metal BVH");
                                    }
                                }
                            }
                        }

                        if (hwInstanceObjBuf == nil) {
                            hwInstanceObjBuf = allocTypedBuffer(device, 1u, sizeof(uint32_t),
                                                                MTLResourceStorageModeShared,
                                                                "hwInstanceDummy", bufErr);
                            if (hwInstanceObjBuf == nil) {
                                markFailed(bufErr);
                                return;
                            }
                            std::memset(hwInstanceObjBuf.contents, 0, sizeof(uint32_t));
                        }

                        activeBlasResources.reserve(activeBlasHolders.size());
                        for (MtlAccelStruct blas : activeBlasHolders) {
                            if (blas != nil) {
                                activeBlasResources.push_back(blas);
                            }
                        }
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1d. Pack TLAS BVH buffers (Hybrid Analytic-only BVH when HW RT is active;
                    //     full scene BVH otherwise).
                    scene::Bvh analyticBvh;
                    std::vector<uint32_t> analyticObjIndices;
                    bool effectiveUseBvh = false;
                    uint32_t bvhNodeCount = 0u;
                    std::span<const scene::BvhNode> bvhNodesSpan;
                    std::span<const uint32_t> bvhPrimsSpan;

                    if (useHwRt) {
                        std::vector<core::Aabb> analyticBounds;
                        analyticObjIndices.reserve(objCount);
                        analyticBounds.reserve(objCount);
                        for (size_t i = 0; i < objCount; ++i) {
                            if (snapshot->objects[i].primitive != scene::PrimitiveType::Mesh) {
                                analyticObjIndices.push_back(static_cast<uint32_t>(i));
                                analyticBounds.push_back(snapshot->objects[i].worldAabb);
                            }
                        }
                        if (!analyticBounds.empty()) {
                            scene::BvhBuildOptions bvhOpts{};
                            bvhOpts.maxLeafPrimitives = 1u;
                            bvhOpts.intersectionCost = 6.0f;
                            analyticBvh.build(analyticBounds, bvhOpts);
                            if (!analyticBvh.empty()) {
                                effectiveUseBvh = true;
                                bvhNodesSpan = analyticBvh.nodes();
                                bvhPrimsSpan = analyticBvh.primitiveIndices();
                                bvhNodeCount = static_cast<uint32_t>(bvhNodesSpan.size());
                            }
                        }
                    } else {
                        effectiveUseBvh = config.useBvh && !snapshot->bvh.empty() &&
                                          objCount >= kMinObjectsForBvh;
                        if (effectiveUseBvh) {
                            bvhNodesSpan = snapshot->bvh.nodes();
                            bvhPrimsSpan = snapshot->bvh.primitiveIndices();
                            bvhNodeCount = static_cast<uint32_t>(bvhNodesSpan.size());
                        }
                    }

                    const size_t allocBvhNodes =
                        effectiveUseBvh ? std::max<size_t>(1u, bvhNodesSpan.size()) : 1u;
                    const size_t allocBvhPrims =
                        effectiveUseBvh ? std::max<size_t>(1u, bvhPrimsSpan.size()) : 1u;

                    MtlBuffer bvhNodeBuf = allocTypedBuffer(device, allocBvhNodes,
                                                            sizeof(GpuBvhNode),
                                                            MTLResourceStorageModeShared,
                                                            "bvhNodes", bufErr);
                    MtlBuffer bvhPrimBuf =
                        (bvhNodeBuf != nil)
                            ? allocTypedBuffer(device, allocBvhPrims, sizeof(uint32_t),
                                               MTLResourceStorageModeShared, "bvhPrims", bufErr)
                            : nil;
                    if (bvhNodeBuf == nil || bvhPrimBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    auto* gpuNodes = static_cast<GpuBvhNode*>(bvhNodeBuf.contents);
                    auto* gpuBvhPrims = static_cast<uint32_t*>(bvhPrimBuf.contents);
                    if (effectiveUseBvh) {
                        for (size_t i = 0; i < bvhNodesSpan.size(); ++i) {
                            const scene::BvhNode& n = bvhNodesSpan[i];
                            gpuNodes[i].boundsMinAndChild[0] = n.boundsMin.x;
                            gpuNodes[i].boundsMinAndChild[1] = n.boundsMin.y;
                            gpuNodes[i].boundsMinAndChild[2] = n.boundsMin.z;
                            gpuNodes[i].boundsMinAndChild[3] = uintBitsToFloat(n.firstOrRightChild);
                            gpuNodes[i].boundsMaxAndCount[0] = n.boundsMax.x;
                            gpuNodes[i].boundsMaxAndCount[1] = n.boundsMax.y;
                            gpuNodes[i].boundsMaxAndCount[2] = n.boundsMax.z;
                            gpuNodes[i].boundsMaxAndCount[3] = uintBitsToFloat(n.primitiveCount);
                        }
                        if (useHwRt) {
                            for (size_t i = 0; i < bvhPrimsSpan.size(); ++i) {
                                gpuBvhPrims[i] = analyticObjIndices[bvhPrimsSpan[i]];
                            }
                        } else {
                            std::memcpy(gpuBvhPrims, bvhPrimsSpan.data(),
                                        bvhPrimsSpan.size() * sizeof(uint32_t));
                        }
                    } else {
                        std::memset(gpuNodes, 0, sizeof(GpuBvhNode));
                        std::memset(gpuBvhPrims, 0, sizeof(uint32_t));
                    }

                    // 1e. Pack flat Mesh & optional software per-mesh BLAS buffers (>= 1 dummy
                    //     element). When HW RT is active, still upload software BLAS for meshes
                    //     referenced by SSS objects so `intersectCompiledObject` can trace
                    //     self-contained internal random walks without touching the TLAS.
                    std::vector<uint8_t> meshNeedsSwBlas(meshCount, 0u);
                    if (useHwRt) {
                        for (size_t i = 0; i < objCount; ++i) {
                            const CompiledObject& src = snapshot->objects[i];
                            const float sssW = std::clamp(
                                sanitizeFinite(src.material.subsurfaceWeight, 0.0f), 0.0f, 1.0f);
                            if (sssW > 1e-4f && src.primitive == scene::PrimitiveType::Mesh &&
                                src.meshIndex >= 0 &&
                                static_cast<size_t>(src.meshIndex) < meshCount) {
                                meshNeedsSwBlas[static_cast<size_t>(src.meshIndex)] = 1u;
                            }
                        }
                    }

                    size_t totalMeshVerts = 0;
                    size_t totalMeshIndices = 0;
                    size_t totalBlasNodes = 0;
                    size_t totalBlasPrims = 0;
                    for (size_t i = 0; i < meshCount; ++i) {
                        const auto& meshPtr = snapshot->meshes[i];
                        if (!meshPtr || meshPtr->empty()) {
                            continue;
                        }
                        totalMeshVerts += meshPtr->positions.size();
                        totalMeshIndices += static_cast<size_t>(meshPtr->triangleCount()) * 3u;
                        if (!useHwRt || meshNeedsSwBlas[i] != 0u) {
                            totalBlasNodes += meshPtr->blas.nodes().size();
                            totalBlasPrims += meshPtr->blas.primitiveIndices().size();
                        }
                    }

                    if (meshCount > kMaxU32 || totalMeshVerts > kMaxU32 ||
                        totalMeshIndices > kMaxU32 || totalBlasNodes > kMaxU32 ||
                        totalBlasPrims > kMaxU32) {
                        markFailed(
                            "Scene mesh data exceeds 32-bit Metal GPU buffer indexing limits");
                        return;
                    }

                    MtlBuffer meshDescBuf = allocTypedBuffer(device, meshCount, sizeof(GpuMeshDesc),
                                                             MTLResourceStorageModeShared,
                                                             "meshDescs", bufErr);
                    MtlBuffer meshVertBuf =
                        (meshDescBuf != nil)
                            ? allocTypedBuffer(device, totalMeshVerts, sizeof(GpuMeshVertex),
                                               MTLResourceStorageModeShared, "meshVerts", bufErr)
                            : nil;
                    MtlBuffer meshIdxBuf =
                        (meshVertBuf != nil)
                            ? allocTypedBuffer(device, totalMeshIndices, sizeof(uint32_t),
                                               MTLResourceStorageModeShared, "meshIndices", bufErr)
                            : nil;
                    MtlBuffer blasNodeBuf =
                        (meshIdxBuf != nil)
                            ? allocTypedBuffer(device, totalBlasNodes, sizeof(GpuBvhNode),
                                               MTLResourceStorageModeShared, "blasNodes", bufErr)
                            : nil;
                    MtlBuffer blasPrimBuf =
                        (blasNodeBuf != nil)
                            ? allocTypedBuffer(device, totalBlasPrims, sizeof(uint32_t),
                                               MTLResourceStorageModeShared, "blasPrims", bufErr)
                            : nil;
                    if (meshDescBuf == nil || meshVertBuf == nil || meshIdxBuf == nil ||
                        blasNodeBuf == nil || blasPrimBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    auto* gpuMeshDescs = static_cast<GpuMeshDesc*>(meshDescBuf.contents);
                    auto* gpuMeshVerts = static_cast<GpuMeshVertex*>(meshVertBuf.contents);
                    auto* gpuMeshIndices = static_cast<uint32_t*>(meshIdxBuf.contents);
                    auto* gpuBlasNodes = static_cast<GpuBvhNode*>(blasNodeBuf.contents);
                    auto* gpuBlasPrims = static_cast<uint32_t*>(blasPrimBuf.contents);

                    if (meshCount == 0u) {
                        std::memset(gpuMeshDescs, 0, sizeof(GpuMeshDesc));
                    }
                    if (totalMeshVerts == 0u) {
                        std::memset(gpuMeshVerts, 0, sizeof(GpuMeshVertex));
                    }
                    if (totalMeshIndices == 0u) {
                        std::memset(gpuMeshIndices, 0, sizeof(uint32_t));
                    }
                    if (totalBlasNodes == 0u) {
                        std::memset(gpuBlasNodes, 0, sizeof(GpuBvhNode));
                    }
                    if (totalBlasPrims == 0u) {
                        std::memset(gpuBlasPrims, 0, sizeof(uint32_t));
                    }

                    size_t vertCursor = 0;
                    size_t idxCursor = 0;
                    size_t blasNodeCursor = 0;
                    size_t blasPrimCursor = 0;
                    for (size_t i = 0; i < meshCount; ++i) {
                        GpuMeshDesc& desc = gpuMeshDescs[i];
                        desc = GpuMeshDesc{};
                        const auto& meshPtr = snapshot->meshes[i];
                        if (!meshPtr || meshPtr->empty()) {
                            continue;
                        }
                        const scene::TriangleMesh& mesh = *meshPtr;
                        const size_t vCount = mesh.positions.size();
                        const uint32_t triCount = mesh.triangleCount();
                        const size_t iCount = static_cast<size_t>(triCount) * 3u;
                        const auto blasNodesSpan = mesh.blas.nodes();
                        const auto blasPrimsSpan = mesh.blas.primitiveIndices();
                        const bool uploadSwBlas = (!useHwRt || meshNeedsSwBlas[i] != 0u);

                        desc.vertexOffset = static_cast<uint32_t>(vertCursor);
                        desc.indexOffset = static_cast<uint32_t>(idxCursor);
                        desc.triangleCount = triCount;
                        desc.blasNodeOffset =
                            uploadSwBlas ? static_cast<uint32_t>(blasNodeCursor) : 0u;
                        desc.blasNodeCount =
                            uploadSwBlas ? static_cast<uint32_t>(blasNodesSpan.size()) : 0u;
                        desc.blasPrimOffset =
                            uploadSwBlas ? static_cast<uint32_t>(blasPrimCursor) : 0u;
                        desc.flags = (mesh.hasTexCoords ? 1u : 0u) | (mesh.hasTangents ? 2u : 0u);
                        desc.pad = 0u;

                        const bool hasNormals = (mesh.normals.size() == vCount);
                        const bool hasUvs = (mesh.texCoords.size() == vCount);
                        const bool hasTans = (mesh.tangents.size() == vCount);
                        for (size_t v = 0; v < vCount; ++v) {
                            GpuMeshVertex& dstV = gpuMeshVerts[vertCursor + v];
                            const glm::vec3& p = mesh.positions[v];
                            const glm::vec3 n =
                                hasNormals ? mesh.normals[v] : glm::vec3{0.0f, 1.0f, 0.0f};
                            const glm::vec2 uv = hasUvs ? mesh.texCoords[v] : glm::vec2{0.0f, 0.0f};
                            const glm::vec4 tan =
                                hasTans ? mesh.tangents[v] : glm::vec4{1.0f, 0.0f, 0.0f, 1.0f};
                            dstV.posAndU[0] = p.x;
                            dstV.posAndU[1] = p.y;
                            dstV.posAndU[2] = p.z;
                            dstV.posAndU[3] = uv.x;
                            dstV.normAndV[0] = n.x;
                            dstV.normAndV[1] = n.y;
                            dstV.normAndV[2] = n.z;
                            dstV.normAndV[3] = uv.y;
                            dstV.tangent[0] = tan.x;
                            dstV.tangent[1] = tan.y;
                            dstV.tangent[2] = tan.z;
                            dstV.tangent[3] = tan.w;
                        }

                        if (iCount > 0u) {
                            std::memcpy(gpuMeshIndices + idxCursor, mesh.indices.data(),
                                        iCount * sizeof(uint32_t));
                        }

                        if (uploadSwBlas) {
                            for (size_t n = 0; n < blasNodesSpan.size(); ++n) {
                                const scene::BvhNode& srcN = blasNodesSpan[n];
                                GpuBvhNode& dstN = gpuBlasNodes[blasNodeCursor + n];
                                dstN.boundsMinAndChild[0] = srcN.boundsMin.x;
                                dstN.boundsMinAndChild[1] = srcN.boundsMin.y;
                                dstN.boundsMinAndChild[2] = srcN.boundsMin.z;
                                dstN.boundsMinAndChild[3] = uintBitsToFloat(srcN.firstOrRightChild);
                                dstN.boundsMaxAndCount[0] = srcN.boundsMax.x;
                                dstN.boundsMaxAndCount[1] = srcN.boundsMax.y;
                                dstN.boundsMaxAndCount[2] = srcN.boundsMax.z;
                                dstN.boundsMaxAndCount[3] = uintBitsToFloat(srcN.primitiveCount);
                            }

                            if (!blasPrimsSpan.empty()) {
                                std::memcpy(gpuBlasPrims + blasPrimCursor, blasPrimsSpan.data(),
                                            blasPrimsSpan.size() * sizeof(uint32_t));
                            }

                            blasNodeCursor += blasNodesSpan.size();
                            blasPrimCursor += blasPrimsSpan.size();
                        }

                        vertCursor += vCount;
                        idxCursor += iCount;
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1f. Pack flat Texture buffers (LDR RGBA8 + HDR float4, >= 1 dummy element).
                    const size_t texCount = snapshot->textures.size();
                    size_t totalLdrPixels = 0;
                    size_t totalHdrPixels = 0;
                    for (const auto& texPtr : snapshot->textures) {
                        if (!texPtr || !texPtr->valid()) {
                            continue;
                        }
                        const size_t pxCount = static_cast<size_t>(texPtr->width) *
                                               static_cast<size_t>(texPtr->height);
                        if (texPtr->isHdr()) {
                            totalHdrPixels += pxCount;
                        } else {
                            totalLdrPixels += pxCount;
                        }
                    }

                    if (texCount > kMaxU32 || totalLdrPixels > kMaxU32 ||
                        totalHdrPixels > kMaxU32) {
                        markFailed(
                            "Scene texture data exceeds 32-bit Metal GPU buffer indexing limits");
                        return;
                    }

                    MtlBuffer texDescBuf = allocTypedBuffer(device, texCount,
                                                            sizeof(GpuTextureDesc),
                                                            MTLResourceStorageModeShared,
                                                            "texDescs", bufErr);
                    MtlBuffer texLdrBuf =
                        (texDescBuf != nil)
                            ? allocTypedBuffer(device, totalLdrPixels, sizeof(uint32_t),
                                               MTLResourceStorageModeShared, "texLdrPixels", bufErr)
                            : nil;
                    MtlBuffer texHdrBuf =
                        (texLdrBuf != nil)
                            ? allocTypedBuffer(device, totalHdrPixels, sizeof(GpuHdrPixel),
                                               MTLResourceStorageModeShared, "texHdrPixels", bufErr)
                            : nil;
                    if (texDescBuf == nil || texLdrBuf == nil || texHdrBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    auto* gpuTexDescs = static_cast<GpuTextureDesc*>(texDescBuf.contents);
                    auto* gpuTexLdr = static_cast<uint32_t*>(texLdrBuf.contents);
                    auto* gpuTexHdr = static_cast<GpuHdrPixel*>(texHdrBuf.contents);

                    if (texCount == 0u) {
                        std::memset(gpuTexDescs, 0, sizeof(GpuTextureDesc));
                    }
                    if (totalLdrPixels == 0u) {
                        std::memset(gpuTexLdr, 0, sizeof(uint32_t));
                    }
                    if (totalHdrPixels == 0u) {
                        std::memset(gpuTexHdr, 0, sizeof(GpuHdrPixel));
                    }

                    size_t ldrCursor = 0;
                    size_t hdrCursor = 0;
                    for (size_t i = 0; i < texCount; ++i) {
                        GpuTextureDesc& desc = gpuTexDescs[i];
                        desc = GpuTextureDesc{};
                        const auto& texPtr = snapshot->textures[i];
                        if (!texPtr || !texPtr->valid()) {
                            continue;
                        }
                        const scene::Texture& tex = *texPtr;
                        const size_t pxCount =
                            static_cast<size_t>(tex.width) * static_cast<size_t>(tex.height);
                        desc.width = tex.width;
                        desc.height = tex.height;

                        if (tex.colorSpace == scene::TextureColorSpace::HdrFloat) {
                            desc.pixelOffset = static_cast<uint32_t>(hdrCursor);
                            desc.format = 2u;
                            const float* srcRgb = tex.rgbFloat.data();
                            for (size_t p = 0; p < pxCount; ++p) {
                                GpuHdrPixel& dstP = gpuTexHdr[hdrCursor + p];
                                dstP.rgba[0] = srcRgb[p * 3u + 0u];
                                dstP.rgba[1] = srcRgb[p * 3u + 1u];
                                dstP.rgba[2] = srcRgb[p * 3u + 2u];
                                dstP.rgba[3] = 1.0f;
                            }
                            hdrCursor += pxCount;
                        } else {
                            desc.pixelOffset = static_cast<uint32_t>(ldrCursor);
                            desc.format =
                                (tex.colorSpace == scene::TextureColorSpace::Srgb) ? 0u : 1u;
                            const uint8_t* srcRgba = tex.rgba8.data();
                            for (size_t p = 0; p < pxCount; ++p) {
                                const uint32_t r = static_cast<uint32_t>(srcRgba[p * 4u + 0u]);
                                const uint32_t g = static_cast<uint32_t>(srcRgba[p * 4u + 1u]);
                                const uint32_t b = static_cast<uint32_t>(srcRgba[p * 4u + 2u]);
                                const uint32_t a = static_cast<uint32_t>(srcRgba[p * 4u + 3u]);
                                gpuTexLdr[ldrCursor + p] =
                                    r | (g << 8u) | (b << 16u) | (a << 24u);
                            }
                            ldrCursor += pxCount;
                        }
                    }

                    // 1g. Pack merged HDRI 2D CDF Importance Table buffer (`[marginal | cond |
                    //     pixelPdf]`, >= 1 dummy float).
                    const int32_t validEnvTexIndex =
                        (snapshot->environmentTexIndex >= 0 &&
                         static_cast<size_t>(snapshot->environmentTexIndex) < texCount &&
                         snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)] &&
                         snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)]
                             ->valid())
                            ? snapshot->environmentTexIndex
                            : -1;
                    const bool hdriCdfRawValid =
                        (validEnvTexIndex >= 0 && snapshot->hdriImportance.valid());
                    const size_t marginalN =
                        hdriCdfRawValid ? snapshot->hdriImportance.marginalCdf.size() : 0u;
                    const size_t condN =
                        hdriCdfRawValid ? snapshot->hdriImportance.conditionalCdf.size() : 0u;
                    const size_t pdfN =
                        hdriCdfRawValid ? snapshot->hdriImportance.pixelPdf.size() : 0u;
                    const bool hdriCdfValid = hdriCdfRawValid && (marginalN <= kMaxU32) &&
                                              (condN <= kMaxU32 - marginalN) &&
                                              (pdfN <= kMaxU32 - marginalN - condN);
                    const size_t allocHdriCdf =
                        hdriCdfValid ? std::max<size_t>(1u, marginalN + condN + pdfN) : 1u;

                    MtlBuffer hdriCdfBuf = allocTypedBuffer(device, allocHdriCdf, sizeof(float),
                                                            MTLResourceStorageModeShared, "hdriCdf",
                                                            bufErr);
                    if (hdriCdfBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    if (hdriCdfValid) {
                        auto* dst = static_cast<float*>(hdriCdfBuf.contents);
                        std::memcpy(dst, snapshot->hdriImportance.marginalCdf.data(),
                                    marginalN * sizeof(float));
                        std::memcpy(dst + marginalN, snapshot->hdriImportance.conditionalCdf.data(),
                                    condN * sizeof(float));
                        std::memcpy(dst + marginalN + condN,
                                    snapshot->hdriImportance.pixelPdf.data(), pdfN * sizeof(float));
                    } else {
                        std::memset(hdriCdfBuf.contents, 0, sizeof(float));
                    }

                    // 1h. Pack Power-Weighted Emissive Geometry NEE+MIS buffers (>= 1 dummy elem).
                    const bool emissiveTableValid = snapshot->emissiveTable.valid();
                    const uint32_t emissiveCount =
                        emissiveTableValid
                            ? static_cast<uint32_t>(snapshot->emissiveTable.emitters.size())
                            : 0u;
                    const size_t allocEmissiveEmitters =
                        std::max<size_t>(1u, static_cast<size_t>(emissiveCount));
                    const size_t allocEmissiveCdf =
                        emissiveTableValid
                            ? std::max<size_t>(1u, snapshot->emissiveTable.cdf.size())
                            : 1u;

                    MtlBuffer emissiveEmitterBuf = allocTypedBuffer(
                        device, allocEmissiveEmitters, sizeof(GpuEmissiveEmitter),
                        MTLResourceStorageModeShared, "emissiveEmitters", bufErr);
                    MtlBuffer emissiveCdfBuf =
                        (emissiveEmitterBuf != nil)
                            ? allocTypedBuffer(device, allocEmissiveCdf, sizeof(float),
                                               MTLResourceStorageModeShared, "emissiveCdf", bufErr)
                            : nil;
                    if (emissiveEmitterBuf == nil || emissiveCdfBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    if (emissiveTableValid) {
                        static_assert(sizeof(EmissiveEmitter) == sizeof(GpuEmissiveEmitter),
                                      "EmissiveEmitter must match GpuEmissiveEmitter layout");
                        auto* gpuEm = static_cast<GpuEmissiveEmitter*>(emissiveEmitterBuf.contents);
                        for (size_t i = 0; i < static_cast<size_t>(emissiveCount); ++i) {
                            const EmissiveEmitter& src = snapshot->emissiveTable.emitters[i];
                            gpuEm[i].objectIndex = src.objectIndex;
                            gpuEm[i].triangleIndex = src.triangleIndex;
                            gpuEm[i].pmf = src.pmf;
                            gpuEm[i].invAreaOrScale = src.invAreaOrScale;
                        }
                        std::memcpy(emissiveCdfBuf.contents, snapshot->emissiveTable.cdf.data(),
                                    snapshot->emissiveTable.cdf.size() * sizeof(float));
                    } else {
                        std::memset(emissiveEmitterBuf.contents, 0, sizeof(GpuEmissiveEmitter));
                        std::memset(emissiveCdfBuf.contents, 0, sizeof(float));
                    }

                    // 1i. Build & pack Caustic Photon Map spatial-hash buffers (Issue #80, >= 1
                    //     dummy elem).
                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }
                    CausticPhotonMap causticMap = config.ptEnableCaustics
                                                      ? buildCausticPhotonMap(*snapshot, config)
                                                      : CausticPhotonMap{};
                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }
                    const bool causticsValid =
                        causticMap.valid() && causticMap.hashMask <= 0x00FFFFFFu &&
                        causticMap.photons.size() <= kMaxU32 &&
                        causticMap.cellOffsets.size() <= kMaxU32 &&
                        std::isfinite(causticMap.gatherRadius) &&
                        std::isfinite(causticMap.intensity);
                    const size_t allocCausticPhotons =
                        causticsValid ? std::max<size_t>(1u, causticMap.photons.size()) : 1u;
                    const size_t allocCausticOffsets =
                        causticsValid ? std::max<size_t>(1u, causticMap.cellOffsets.size()) : 1u;

                    static_assert(
                        sizeof(CausticPhoton) == 48u,
                        "CausticPhoton must match Metal GpuCausticPhoton layout (48 bytes)");
                    MtlBuffer causticPhotonBuf = allocTypedBuffer(
                        device, allocCausticPhotons, sizeof(CausticPhoton),
                        MTLResourceStorageModeShared, "causticPhotons", bufErr);
                    MtlBuffer causticCellOffsetsBuf =
                        (causticPhotonBuf != nil)
                            ? allocTypedBuffer(device, allocCausticOffsets, sizeof(uint32_t),
                                               MTLResourceStorageModeShared, "causticCellOffsets",
                                               bufErr)
                            : nil;
                    if (causticPhotonBuf == nil || causticCellOffsetsBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    if (causticsValid) {
                        std::memcpy(causticPhotonBuf.contents, causticMap.photons.data(),
                                    causticMap.photons.size() * sizeof(CausticPhoton));
                        std::memcpy(causticCellOffsetsBuf.contents, causticMap.cellOffsets.data(),
                                    causticMap.cellOffsets.size() * sizeof(uint32_t));
                    } else {
                        std::memset(causticPhotonBuf.contents, 0, sizeof(CausticPhoton));
                        std::memset(causticCellOffsetsBuf.contents, 0, sizeof(uint32_t));
                    }
                    const float causticGatherRadius =
                        causticsValid ? causticMap.gatherRadius : 0.0f;
                    const float causticIntensity = causticsValid ? causticMap.intensity : 0.0f;
                    const float causticHashMaskF =
                        causticsValid ? static_cast<float>(causticMap.hashMask) : 0.0f;
                    causticMap = {};

                    // 1j. Build & pack Online Directional Path Guiding spatial-hash field
                    //     (Issue #82, >= 1 dummy elem).
                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }
                    PathGuidingField guidingField = config.ptEnablePathGuiding
                                                        ? buildPathGuidingField(*snapshot, config)
                                                        : PathGuidingField{};
                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }
                    const bool guidingValid =
                        guidingField.valid() &&
                        std::isfinite(guidingField.origin.x) &&
                        std::isfinite(guidingField.origin.y) &&
                        std::isfinite(guidingField.origin.z) &&
                        std::isfinite(guidingField.invCellSize) &&
                        guidingField.invCellSize > 0.0f &&
                        std::isfinite(guidingField.guidingProbability) &&
                        guidingField.guidingProbability > 0.0f;
                    const size_t allocGuidingCells =
                        guidingValid ? std::max<size_t>(1u, guidingField.cells.size()) : 1u;

                    static_assert(
                        sizeof(GuidingCell) == 272u,
                        "GuidingCell must match Metal GpuGuidingCell layout (272 bytes)");
                    MtlBuffer guidingCellBuf = allocTypedBuffer(
                        device, allocGuidingCells, sizeof(GuidingCell),
                        MTLResourceStorageModeShared, "guidingCells", bufErr);
                    if (guidingCellBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    if (guidingValid) {
                        std::memcpy(guidingCellBuf.contents, guidingField.cells.data(),
                                    guidingField.cells.size() * sizeof(GuidingCell));
                    } else {
                        std::memset(guidingCellBuf.contents, 0, sizeof(GuidingCell));
                    }
                    const glm::vec3 guidingOrigin =
                        guidingValid ? guidingField.origin : glm::vec3{0.0f};
                    const float guidingInvCellSize =
                        guidingValid ? guidingField.invCellSize : 0.0f;
                    const float guidingProbability =
                        guidingValid ? std::clamp(guidingField.guidingProbability, 0.1f, 0.85f)
                                     : 0.0f;
                    guidingField = {};

                    // 2. Build sampling schedule, progressive Morton grid table, and GPU
                    //    accumulation/output buffers (scaled inversely with bounce & light work
                    //    budget to stay well inside the GPU watchdog — C4-018, C4-033, C4-041).
                    const uint32_t totalSpp =
                        std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
                    const uint32_t clampedMaxBounces =
                        std::clamp(config.pathTracerBounces, kMinBounces, kMaxBounces);
                    const bool fogActive = config.enableFog && std::isfinite(config.fogDensity) &&
                                           config.fogDensity > 0.0f;
                    const bool volumetricActive = fogActive && config.ptEnableVolumetricFog;
                    const bool hdriNeeActive = config.enableNextEventEstimation &&
                                               config.enableHdriImportanceSampling &&
                                               hdriCdfValid && (!fogActive || volumetricActive);
                    const bool emissiveNeeActive =
                        config.enableNextEventEstimation && emissiveTableValid;
                    const uint32_t restirCandidates =
                        std::clamp(config.ptRestirCandidates, kRestirMinCandidates,
                                   kRestirMaxCandidates);
                    const uint32_t restirSpatialPasses =
                        std::clamp(config.ptRestirSpatialPasses, 0u, kRestirMaxSpatialPasses);
                    const bool restirDiActive =
                        config.ptEnableRestirDi && config.enableNextEventEstimation &&
                        (lightCount > 0u || emissiveCount > 0u);
                    const bool restirSpatialMode =
                        restirDiActive && (restirSpatialPasses > 0u);

                    const uint32_t gridDimX =
                        (totalSpp > 1u)
                            ? static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(totalSpp))))
                            : 1u;
                    const uint32_t gridDimY =
                        (totalSpp > 1u) ? ((totalSpp + gridDimX - 1u) / gridDimX) : 1u;
                    const bool needProgressiveGrid =
                        (config.samplePattern == scene::SamplePattern::Stratified ||
                         config.samplePattern == scene::SamplePattern::UniformGrid) &&
                        (gridDimX > 1u || gridDimY > 1u);
                    std::vector<uint32_t> progressiveOrder =
                        needProgressiveGrid ? buildProgressiveGridOrder(gridDimX, gridDimY)
                                            : std::vector<uint32_t>{0u};

                    MtlBuffer progressiveCellsBuf = allocTypedBuffer(
                        device, progressiveOrder.size(), sizeof(uint32_t),
                        MTLResourceStorageModeShared, "progressiveCells", bufErr);
                    if (progressiveCellsBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    std::memcpy(progressiveCellsBuf.contents, progressiveOrder.data(),
                                progressiveOrder.size() * sizeof(uint32_t));
                    progressiveOrder = {};

                    bool hasSssObjects = false;
                    for (const CompiledObject& co : snapshot->objects) {
                        if (co.material.subsurfaceWeight > 1e-4f) {
                            hasSssObjects = true;
                            break;
                        }
                    }

                    const size_t fullPixels =
                        static_cast<size_t>(config.width) * static_cast<size_t>(config.height);
                    const uint64_t maxPathsPerDispatch = computeMaxPathsPerDispatch(
                        clampedMaxBounces, lightCount, config.enableNextEventEstimation,
                        hdriNeeActive, emissiveNeeActive, hasSssObjects, volumetricActive,
                        causticsValid, guidingValid, restirDiActive, restirCandidates,
                        restirSpatialMode ? restirSpatialPasses : 0u);
                    const uint64_t stripPixelLimit =
                        std::min<uint64_t>(kMaxPixelsPerSingleStrip, maxPathsPerDispatch);
                    const uint32_t stripRows =
                        (static_cast<uint64_t>(fullPixels) <= stripPixelLimit)
                            ? config.height
                            : static_cast<uint32_t>(std::clamp<uint64_t>(
                                  stripPixelLimit / std::max<uint32_t>(1u, config.width), 16ull,
                                  static_cast<uint64_t>(config.height)));
                    const uint32_t stripsPerPass = (config.height + stripRows - 1u) / stripRows;
                    const size_t maxStripPixels =
                        static_cast<size_t>(config.width) * static_cast<size_t>(stripRows);

                    const bool enableAuxAov = config.enableDenoise;
                    const size_t allocAuxPixels = enableAuxAov ? fullPixels : 1u;
                    const size_t allocRestirPixels = restirSpatialMode ? fullPixels : 1u;

                    MtlBuffer accumBuf = allocTypedBuffer(device, fullPixels, 4u * sizeof(float),
                                                          MTLResourceStorageModePrivate, "accum",
                                                          bufErr);
                    MtlBuffer linearOutBuf =
                        (accumBuf != nil)
                            ? allocTypedBuffer(device, maxStripPixels, sizeof(glm::vec3),
                                               MTLResourceStorageModeShared, "linearOut", bufErr)
                            : nil;
                    MtlBuffer rgba8OutBuf =
                        (linearOutBuf != nil)
                            ? allocTypedBuffer(device, maxStripPixels, 4u * sizeof(uint8_t),
                                               MTLResourceStorageModeShared, "rgba8Out", bufErr)
                            : nil;
                    MtlBuffer counterBuf =
                        (rgba8OutBuf != nil)
                            ? allocTypedBuffer(device, 1u, sizeof(GpuPtCounters),
                                               MTLResourceStorageModeShared, "counters", bufErr)
                            : nil;
                    MtlBuffer auxAlbedoAccumBuf =
                        (counterBuf != nil)
                            ? allocTypedBuffer(device, allocAuxPixels, 4u * sizeof(float),
                                               MTLResourceStorageModeShared, "auxAlbedo", bufErr)
                            : nil;
                    MtlBuffer auxNormalAccumBuf =
                        (auxAlbedoAccumBuf != nil)
                            ? allocTypedBuffer(device, allocAuxPixels, 4u * sizeof(float),
                                               MTLResourceStorageModeShared, "auxNormal", bufErr)
                            : nil;
                    MtlBuffer auxMomentBuf =
                        (auxNormalAccumBuf != nil)
                            ? allocTypedBuffer(device, allocAuxPixels, 2u * sizeof(float),
                                               MTLResourceStorageModeShared, "auxMoments", bufErr)
                            : nil;
                    MtlBuffer restirBufA =
                        (auxMomentBuf != nil)
                            ? allocTypedBuffer(
                                  device, allocRestirPixels, kGpuRestirPixelBytes,
                                  restirSpatialMode ? MTLResourceStorageModePrivate
                                                    : MTLResourceStorageModeShared,
                                  "restirBufA", bufErr)
                            : nil;
                    MtlBuffer restirBufB =
                        (restirBufA != nil)
                            ? allocTypedBuffer(
                                  device, allocRestirPixels, kGpuRestirPixelBytes,
                                  restirSpatialMode ? MTLResourceStorageModePrivate
                                                    : MTLResourceStorageModeShared,
                                  "restirBufB", bufErr)
                            : nil;
                    if (accumBuf == nil || linearOutBuf == nil || rgba8OutBuf == nil ||
                        counterBuf == nil || auxAlbedoAccumBuf == nil || auxNormalAccumBuf == nil ||
                        auxMomentBuf == nil || restirBufA == nil || restirBufB == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    if (!enableAuxAov) {
                        std::memset(auxAlbedoAccumBuf.contents, 0, 4u * sizeof(float));
                        std::memset(auxNormalAccumBuf.contents, 0, 4u * sizeof(float));
                        std::memset(auxMomentBuf.contents, 0, 16u);
                    }
                    if (!restirSpatialMode) {
                        std::memset(restirBufA.contents, 0, kGpuRestirPixelBytes);
                        std::memset(restirBufB.contents, 0, kGpuRestirPixelBytes);
                    }

                    // 3. Populate immutable camera & path-tracing render parameters.
                    // When ReSTIR spatial reuse is active, execute strictly 1 SPP per pass so
                    // per-sample reservoirs share across spatial neighbors before shading.
                    const std::vector<uint32_t> schedule =
                        restirSpatialMode
                            ? std::vector<uint32_t>(totalSpp, 1u)
                            : buildProgressiveSchedule(
                                  totalSpp, static_cast<uint64_t>(maxStripPixels),
                                  maxPathsPerDispatch);

                    GpuPtRenderParams params{};
                    params.width = config.width;
                    params.height = config.height;
                    params.stripY = 0u;
                    params.stripHeight = config.height;
                    params.sampleOffset = 0u;
                    params.samplesPerPass = 1u;
                    params.totalSpp = totalSpp;
                    params.maxBounces = clampedMaxBounces;
                    params.russianRouletteDepth =
                        std::clamp(config.russianRouletteDepth, kMinRrDepth, kMaxRrDepth);
                    params.fireflyClamp =
                        (std::isfinite(config.fireflyClamp) && config.fireflyClamp > 0.0f)
                            ? config.fireflyClamp
                            : 0.0f;
                    params.enableNee = config.enableNextEventEstimation ? 1u : 0u;
                    params.enableHdriImportance = config.enableHdriImportanceSampling ? 1u : 0u;
                    params.samplePattern = samplePatternToU32(config.samplePattern);
                    params.gridDim = gridDimX;

                    const bool isPerspective =
                        (snapshot->camera.projection == scene::ProjectionType::Perspective);
                    const float safeAperture = std::isfinite(config.aperture)
                                                   ? std::clamp(config.aperture, 0.0f, kMaxAperture)
                                                   : 0.0f;
                    params.isPerspective = isPerspective ? 1u : 0u;
                    params.dofActive =
                        (config.enableDof && isPerspective && safeAperture > 1e-5f) ? 1u : 0u;
                    params.aperture = safeAperture;
                    params.focusDistance = std::isfinite(config.focusDistance)
                                               ? std::max(config.focusDistance, kMinFocusDistance)
                                               : 7.5f;
                    params.useSkyGradient = config.useSkyGradient ? 1u : 0u;
                    params.enableShadows = config.enableShadows ? 1u : 0u;
                    params.enableReflections = config.enableReflections ? 1u : 0u;
                    params.enableRefractions = config.enableRefractions ? 1u : 0u;
                    params.enableFog = fogActive ? 1u : 0u;
                    params.acesToneMap = config.acesToneMap ? 1u : 0u;
                    params.fogDensity =
                        std::isfinite(config.fogDensity) ? std::max(config.fogDensity, 0.0f) : 0.0f;
                    params.exposure = safeExposure;
                    params.objectCount = static_cast<uint32_t>(objCount);
                    params.lightCount = static_cast<uint32_t>(lightCount);
                    params.useBvh = effectiveUseBvh ? 1u : 0u;
                    params.hasAreaLights = anyAreaLights ? 1u : 0u;
                    params.meshCount = static_cast<uint32_t>(meshCount);
                    params.textureCount = static_cast<uint32_t>(texCount);
                    params.environmentTexIndex = validEnvTexIndex;
                    params.environmentIntensity = std::isfinite(config.environmentIntensity)
                                                      ? std::max(config.environmentIntensity, 0.0f)
                                                      : 1.0f;
                    params.environmentRotationDeg = std::isfinite(config.environmentRotationDeg)
                                                        ? config.environmentRotationDeg
                                                        : 0.0f;
                    params.hdriCdfWidth = hdriCdfValid ? snapshot->hdriImportance.width : 0u;
                    params.hdriCdfHeight = hdriCdfValid ? snapshot->hdriImportance.height : 0u;
                    params.hdriCdfValid = hdriCdfValid ? 1u : 0u;
                    params.hasTransmissiveObjects = snapshot->hasTransmissiveObjects ? 1u : 0u;
                    params.bvhNodeCount = bvhNodeCount;
                    params.enableAuxAov = enableAuxAov ? 1u : 0u;
                    params.useHwRt = useHwRt ? 1u : 0u;
                    params.hwInstanceCount = hwInstanceCount;

                    const glm::vec3 camForward = snapshot->camera.forward();
                    const glm::vec3 camRight = snapshot->camera.right();
                    const glm::vec3 camUp = snapshot->camera.orthoUp();
                    const float invW = 1.0f / static_cast<float>(config.width);
                    const float invH = 1.0f / static_cast<float>(config.height);
                    const float aspect =
                        static_cast<float>(config.width) / static_cast<float>(config.height);

                    glm::vec3 camTopLeft{0.0f};
                    glm::vec3 camStepU{0.0f};
                    glm::vec3 camStepV{0.0f};
                    float orthoNear = 0.0f;
                    if (isPerspective) {
                        const float fovDeg =
                            std::isfinite(snapshot->camera.fovYDeg)
                                ? std::clamp(snapshot->camera.fovYDeg, 1.0f, 179.0f)
                                : 45.0f;
                        const float halfH = std::tan(0.5f * fovDeg * core::kDegToRad);
                        const float halfW = halfH * aspect;
                        camTopLeft = camForward - halfW * camRight + halfH * camUp;
                        camStepU = (2.0f * halfW * invW) * camRight;
                        camStepV = (-2.0f * halfH * invH) * camUp;
                    } else {
                        const float halfH =
                            std::isfinite(snapshot->camera.orthoHalfHeight)
                                ? std::max(snapshot->camera.orthoHalfHeight, core::kMinScale)
                                : core::kMinScale;
                        const float halfW = halfH * aspect;
                        orthoNear = std::isfinite(snapshot->camera.orthoNear)
                                        ? snapshot->camera.orthoNear
                                        : -500.0f;
                        camTopLeft = snapshot->camera.position + camForward * orthoNear -
                                     halfW * camRight + halfH * camUp;
                        camStepU = (2.0f * halfW * invW) * camRight;
                        camStepV = (-2.0f * halfH * invH) * camUp;
                    }

                    params.orthoNear = orthoNear;
                    params.gridDimY = gridDimY;
                    params.emissiveCount = emissiveCount;
                    params.hasAlphaObjects = anyAlphaObjects ? 1u : 0u;
                    params.enableVolumetricFog = volumetricActive ? 1u : 0u;

                    params.backgroundColor[0] = safeBgColor.r;
                    params.backgroundColor[1] = safeBgColor.g;
                    params.backgroundColor[2] = safeBgColor.b;
                    params.backgroundColor[3] = 0.0f;

                    params.fogColor[0] = safeFogColor.r;
                    params.fogColor[1] = safeFogColor.g;
                    params.fogColor[2] = safeFogColor.b;
                    params.fogColor[3] = 0.0f;

                    auto copyVec3 = [](float dst[4], const glm::vec3& v) {
                        dst[0] = v.x;
                        dst[1] = v.y;
                        dst[2] = v.z;
                        dst[3] = 0.0f;
                    };
                    copyVec3(params.camOrigin, snapshot->camera.position);
                    copyVec3(params.camForward, camForward);
                    copyVec3(params.camRight, camRight);
                    copyVec3(params.camUp, camUp);
                    copyVec3(params.camTopLeft, camTopLeft);
                    copyVec3(params.camStepU, camStepU);
                    copyVec3(params.camStepV, camStepV);

                    const glm::vec3 safeVolAlbedo = glm::clamp(
                        sanitizeColorNonNeg(config.ptVolumeScatterAlbedo), glm::vec3{0.0f},
                        glm::vec3{0.99f});
                    const float safeVolAniso =
                        std::clamp(sanitizeFinite(config.ptVolumeAnisotropy, 0.55f), -0.9f, 0.9f);
                    const float safeVolHeightFalloff =
                        std::clamp(sanitizeFinite(config.ptVolumeHeightFalloff, 0.0f), 0.0f, 5.0f);
                    const float safeVolBaseHeight = std::clamp(
                        sanitizeFinite(config.ptVolumeBaseHeight, 0.0f), -1000.0f, 1000.0f);
                    const float safeVolNoiseStrength =
                        std::clamp(sanitizeFinite(config.ptVolumeNoiseStrength, 0.0f), 0.0f, 1.0f);
                    const float safeVolNoiseScale =
                        std::clamp(sanitizeFinite(config.ptVolumeNoiseScale, 0.5f), 0.01f, 50.0f);
                    const uint32_t safeMaxVolBounces =
                        std::clamp(config.ptMaxVolumeBounces, 1u, 16u);

                    params.volumeScatterAndAniso[0] = safeVolAlbedo.r;
                    params.volumeScatterAndAniso[1] = safeVolAlbedo.g;
                    params.volumeScatterAndAniso[2] = safeVolAlbedo.b;
                    params.volumeScatterAndAniso[3] = safeVolAniso;

                    params.volumeHeteroParams[0] = safeVolHeightFalloff;
                    params.volumeHeteroParams[1] = safeVolBaseHeight;
                    params.volumeHeteroParams[2] = safeVolNoiseStrength;
                    params.volumeHeteroParams[3] = safeVolNoiseScale;

                    params.volumeExtraParams[0] = static_cast<float>(safeMaxVolBounces);
                    params.volumeExtraParams[1] = causticGatherRadius;
                    params.volumeExtraParams[2] = causticIntensity;
                    params.volumeExtraParams[3] = causticHashMaskF;

                    params.restirParams[0] = restirDiActive ? 1u : 0u;
                    params.restirParams[1] = restirCandidates;
                    params.restirParams[2] = restirSpatialMode ? restirSpatialPasses : 0u;
                    params.restirParams[3] = 0u;

                    params.guidingOriginAndInvSize[0] = guidingOrigin.x;
                    params.guidingOriginAndInvSize[1] = guidingOrigin.y;
                    params.guidingOriginAndInvSize[2] = guidingOrigin.z;
                    params.guidingOriginAndInvSize[3] = guidingInvCellSize;

                    params.guidingExtra[0] = guidingProbability;
                    params.guidingExtra[1] = 0.0f;
                    params.guidingExtra[2] = 0.0f;
                    params.guidingExtra[3] = 0.0f;

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 4. All fallible GPU setup succeeded — now safely resize & clear destination
                    //    framebuffer before streaming rendered strips (C4-009).
                    framebuffer->resizeAndClear(config.width, config.height, safeBgColor,
                                                safeExposure, config.acesToneMap);
                    framebuffer->clearAuxBuffers();

                    const uint64_t totalWorkUnits64 =
                        static_cast<uint64_t>(totalSpp) * static_cast<uint64_t>(stripsPerPass);
                    const uint32_t tilesTotal = static_cast<uint32_t>(std::min<uint64_t>(
                        totalWorkUnits64,
                        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
                    const auto setupDoneClock = std::chrono::steady_clock::now();
                    const double setupMs =
                        std::chrono::duration<double, std::milli>(setupDoneClock - startClock)
                            .count();
                    {
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.tilesTotal = tilesTotal;
                        m_progress.setupTimeMs = setupMs;
                    }

                    // 5. Progressive Monte Carlo Passes (accumulate on GPU + stream resolved
                    //    strips). Each strip executes inside its own inner @autoreleasepool
                    //    (C4-010) and updates partial progress counters immediately (C4-041).
                    uint64_t totalRays = 0ull;
                    uint64_t totalSamples = 0ull;
                    uint64_t pixelsDone = 0ull;
                    uint32_t workUnitsDone = 0u;
                    uint32_t sampleCursor = 0u;
                    const MTLSize tgSize = chooseThreadgroupSize(rt.passPipeline);
                    const MTLSize tgSpatialSize = chooseThreadgroupSize(rt.restirSpatialPipeline);
                    const MTLSize tgShadeSize = chooseThreadgroupSize(rt.restirShadePipeline);

                    auto encodePassKernel = [&](MtlComputeCommandEncoder enc,
                                                const GpuPtRenderParams& p, uint32_t h) {
                        [enc setComputePipelineState:rt.passPipeline];
                        [enc setBuffer:objBuf offset:0 atIndex:0];
                        [enc setBuffer:lightBuf offset:0 atIndex:1];
                        [enc setBuffer:bvhNodeBuf offset:0 atIndex:2];
                        [enc setBuffer:bvhPrimBuf offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc setBuffer:accumBuf offset:0 atIndex:5];
                        [enc setBuffer:linearOutBuf offset:0 atIndex:6];
                        [enc setBuffer:rgba8OutBuf offset:0 atIndex:7];
                        [enc setBuffer:counterBuf offset:0 atIndex:8];
                        [enc setBuffer:meshDescBuf offset:0 atIndex:9];
                        [enc setBuffer:meshVertBuf offset:0 atIndex:10];
                        [enc setBuffer:meshIdxBuf offset:0 atIndex:11];
                        [enc setBuffer:blasNodeBuf offset:0 atIndex:12];
                        [enc setBuffer:blasPrimBuf offset:0 atIndex:13];
                        [enc setBuffer:texDescBuf offset:0 atIndex:14];
                        [enc setBuffer:texLdrBuf offset:0 atIndex:15];
                        [enc setBuffer:texHdrBuf offset:0 atIndex:16];
                        [enc setBuffer:hdriCdfBuf offset:0 atIndex:17];
                        [enc setBuffer:guidingCellBuf offset:0 atIndex:18];
                        [enc setBuffer:auxAlbedoAccumBuf offset:0 atIndex:20];
                        [enc setBuffer:auxNormalAccumBuf offset:0 atIndex:21];
                        if (rt.hwRtSupported) {
                            if (@available(macOS 12.0, *)) {
                                [enc setAccelerationStructure:activeTlas atBufferIndex:22];
                                [enc setBuffer:hwInstanceObjBuf offset:0 atIndex:23];
                                if (!activeBlasResources.empty()) {
                                    [enc useResources:activeBlasResources.data()
                                                count:static_cast<NSUInteger>(
                                                          activeBlasResources.size())
                                                usage:MTLResourceUsageRead];
                                }
                            }
                        }
                        [enc setBuffer:auxMomentBuf offset:0 atIndex:24];
                        [enc setBuffer:progressiveCellsBuf offset:0 atIndex:25];
                        [enc setBuffer:emissiveEmitterBuf offset:0 atIndex:26];
                        [enc setBuffer:emissiveCdfBuf offset:0 atIndex:27];
                        [enc setBuffer:causticPhotonBuf offset:0 atIndex:28];
                        [enc setBuffer:causticCellOffsetsBuf offset:0 atIndex:29];
                        [enc setBuffer:restirBufA offset:0 atIndex:30];

                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1u);
                        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
                    };

                    auto encodeRestirSpatialKernel = [&](MtlComputeCommandEncoder enc,
                                                         const GpuPtRenderParams& p,
                                                         MtlBuffer inBuf, MtlBuffer outBuf,
                                                         uint32_t h) {
                        [enc setComputePipelineState:rt.restirSpatialPipeline];
                        [enc setBuffer:objBuf offset:0 atIndex:0];
                        [enc setBuffer:lightBuf offset:0 atIndex:1];
                        [enc setBuffer:bvhNodeBuf offset:0 atIndex:2];
                        [enc setBuffer:bvhPrimBuf offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc setBuffer:inBuf offset:0 atIndex:5];
                        [enc setBuffer:outBuf offset:0 atIndex:6];
                        [enc setBuffer:counterBuf offset:0 atIndex:7];
                        [enc setBuffer:meshDescBuf offset:0 atIndex:8];
                        [enc setBuffer:meshVertBuf offset:0 atIndex:9];
                        [enc setBuffer:meshIdxBuf offset:0 atIndex:10];
                        [enc setBuffer:blasNodeBuf offset:0 atIndex:11];
                        [enc setBuffer:blasPrimBuf offset:0 atIndex:12];
                        [enc setBuffer:texDescBuf offset:0 atIndex:13];
                        [enc setBuffer:texLdrBuf offset:0 atIndex:14];
                        [enc setBuffer:texHdrBuf offset:0 atIndex:15];
                        if (rt.hwRtSupported) {
                            if (@available(macOS 12.0, *)) {
                                [enc setAccelerationStructure:activeTlas atBufferIndex:16];
                                [enc setBuffer:hwInstanceObjBuf offset:0 atIndex:17];
                                if (!activeBlasResources.empty()) {
                                    [enc useResources:activeBlasResources.data()
                                                count:static_cast<NSUInteger>(
                                                          activeBlasResources.size())
                                                usage:MTLResourceUsageRead];
                                }
                            }
                        }

                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1u);
                        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSpatialSize];
                    };

                    auto encodeRestirShadeKernel = [&](MtlComputeCommandEncoder enc,
                                                       const GpuPtRenderParams& p,
                                                       MtlBuffer finalBuf, uint32_t h) {
                        [enc setComputePipelineState:rt.restirShadePipeline];
                        [enc setBytes:&p length:sizeof(p) atIndex:0];
                        [enc setBuffer:finalBuf offset:0 atIndex:1];
                        [enc setBuffer:accumBuf offset:0 atIndex:2];
                        [enc setBuffer:linearOutBuf offset:0 atIndex:3];
                        [enc setBuffer:rgba8OutBuf offset:0 atIndex:4];
                        [enc setBuffer:auxNormalAccumBuf offset:0 atIndex:5];
                        [enc setBuffer:auxMomentBuf offset:0 atIndex:6];

                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1u);
                        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgShadeSize];
                    };

                    auto runSingleStageCmd = [&](auto&& encodeFn, std::string& outErr) -> bool {
                        bool ok = true;
                        @autoreleasepool {
                            MtlCommandBuffer cmd = [queue commandBuffer];
                            if (cmd == nil) {
                                ok = false;
                                outErr = "Metal failed to create path-tracer command buffer";
                            } else {
                                MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
                                if (enc == nil) {
                                    ok = false;
                                    outErr =
                                        "Metal failed to create path-tracer compute command "
                                        "encoder";
                                } else {
                                    encodeFn(enc);
                                    [enc endEncoding];
                                    [cmd commit];
                                    [cmd waitUntilCompleted];
                                    if (cmd.status != MTLCommandBufferStatusCompleted) {
                                        ok = false;
                                        outErr =
                                            "Metal GPU path-tracer command buffer did not "
                                            "complete (status=" +
                                            std::to_string(
                                                static_cast<unsigned long>(cmd.status)) +
                                            ")";
                                        if (cmd.error != nil) {
                                            outErr += ": ";
                                            outErr += nsErrorToString(cmd.error);
                                        }
                                    }
                                }
                            }
                        }
                        return ok;
                    };

                    auto* counters = static_cast<GpuPtCounters*>(counterBuf.contents);
                    auto resetCounters = [&]() {
                        counters->passRaysLo = 0u;
                        counters->passRaysHi = 0u;
                        counters->passSamplesLo = 0u;
                        counters->passSamplesHi = 0u;
                    };
                    auto harvestCounters = [&]() {
                        const uint64_t stripRays64 =
                            static_cast<uint64_t>(counters->passRaysLo) |
                            (static_cast<uint64_t>(counters->passRaysHi) << 32u);
                        const uint64_t stripSamples64 =
                            static_cast<uint64_t>(counters->passSamplesLo) |
                            (static_cast<uint64_t>(counters->passSamplesHi) << 32u);
                        totalRays += stripRays64;
                        totalSamples += stripSamples64;
                    };

                    for (size_t passIdx = 0; passIdx < schedule.size(); ++passIdx) {
                        if (isCancelled()) {
                            break;
                        }

                        const uint32_t batchSpp = schedule[passIdx];
                        params.sampleOffset = sampleCursor;
                        params.samplesPerPass = batchSpp;
                        params.restirParams[3] = 0u;

                        if (restirSpatialMode && stripsPerPass == 1u) {
                            // Fast single-strip ReSTIR spatial path: encode primary+RIS ->
                            // spatial reuse ping-pong -> shade+resolve into one command buffer.
                            params.stripY = 0u;
                            params.stripHeight = config.height;
                            resetCounters();

                            bool cmdFailed = false;
                            std::string cmdError;
                            @autoreleasepool {
                                MtlCommandBuffer cmd = [queue commandBuffer];
                                if (cmd == nil) {
                                    cmdFailed = true;
                                    cmdError =
                                        "Metal failed to create ReSTIR path-tracer command buffer";
                                } else {
                                    MtlComputeCommandEncoder enc1 = [cmd computeCommandEncoder];
                                    if (enc1 == nil) {
                                        cmdFailed = true;
                                        cmdError =
                                            "Metal failed to create ReSTIR pass compute encoder";
                                    } else {
                                        encodePassKernel(enc1, params, config.height);
                                        [enc1 endEncoding];
                                    }

                                    MtlBuffer curIn = restirBufA;
                                    MtlBuffer curOut = restirBufB;
                                    for (uint32_t iter = 0u;
                                         !cmdFailed && iter < restirSpatialPasses; ++iter) {
                                        params.restirParams[3] = iter;
                                        MtlComputeCommandEncoder encSp =
                                            [cmd computeCommandEncoder];
                                        if (encSp == nil) {
                                            cmdFailed = true;
                                            cmdError =
                                                "Metal failed to create ReSTIR spatial compute "
                                                "encoder";
                                            break;
                                        }
                                        encodeRestirSpatialKernel(encSp, params, curIn, curOut,
                                                                  config.height);
                                        [encSp endEncoding];
                                        std::swap(curIn, curOut);
                                    }

                                    if (!cmdFailed) {
                                        params.restirParams[3] = 0u;
                                        MtlComputeCommandEncoder encSh =
                                            [cmd computeCommandEncoder];
                                        if (encSh == nil) {
                                            cmdFailed = true;
                                            cmdError =
                                                "Metal failed to create ReSTIR shade compute "
                                                "encoder";
                                        } else {
                                            encodeRestirShadeKernel(encSh, params, curIn,
                                                                    config.height);
                                            [encSh endEncoding];
                                        }
                                    }

                                    if (!cmdFailed) {
                                        [cmd commit];
                                        [cmd waitUntilCompleted];
                                        if (cmd.status != MTLCommandBufferStatusCompleted) {
                                            cmdFailed = true;
                                            cmdError =
                                                "Metal GPU ReSTIR command buffer did not complete "
                                                "(status=" +
                                                std::to_string(
                                                    static_cast<unsigned long>(cmd.status)) +
                                                ")";
                                            if (cmd.error != nil) {
                                                cmdError += ": ";
                                                cmdError += nsErrorToString(cmd.error);
                                            }
                                        }
                                    }
                                }
                            }

                            if (cmdFailed) {
                                markFailed(cmdError);
                                return;
                            }

                            framebuffer->writePreResolvedStrip(
                                0u, config.height,
                                std::span<const glm::vec3>(
                                    static_cast<const glm::vec3*>(linearOutBuf.contents),
                                    fullPixels),
                                std::span<const uint8_t>(
                                    static_cast<const uint8_t*>(rgba8OutBuf.contents),
                                    fullPixels * 4u),
                                config.width);

                            harvestCounters();
                            pixelsDone = static_cast<uint64_t>(fullPixels);
                            workUnitsDone = static_cast<uint32_t>(std::min<uint64_t>(
                                static_cast<uint64_t>(tilesTotal),
                                static_cast<uint64_t>(workUnitsDone) +
                                    static_cast<uint64_t>(batchSpp)));

                            m_raysCast.store(totalRays, std::memory_order_release);
                            m_samplesEvaluated.store(totalSamples, std::memory_order_release);
                            m_pixelsCompleted.store(pixelsDone, std::memory_order_release);

                            const auto now = std::chrono::steady_clock::now();
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.tilesCompleted = workUnitsDone;
                            m_progress.raysCast = totalRays;
                            m_progress.samplesEvaluated = totalSamples;
                            m_progress.pixelsCompleted = pixelsDone;
                            m_progress.elapsedMs =
                                std::chrono::duration<double, std::milli>(now - startClock).count();
                        } else if (restirSpatialMode) {
                            // Multi-strip ReSTIR spatial path: finish all strips of each stage
                            // before the next so 12 px spatial reuse is 100% seam-free across
                            // strip boundaries while respecting the macOS GPU watchdog.
                            std::string stripError;

                            // Stage 1: Primary + indirect GI + initial RIS into full-frame bufA.
                            for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
                                if (isCancelled()) {
                                    break;
                                }
                                const uint32_t y0 = stripIdx * stripRows;
                                const uint32_t h = std::min(stripRows, config.height - y0);
                                params.stripY = y0;
                                params.stripHeight = h;
                                params.restirParams[3] = 0u;
                                resetCounters();
                                if (!runSingleStageCmd(
                                        [&](MtlComputeCommandEncoder enc) {
                                            encodePassKernel(enc, params, h);
                                        },
                                        stripError)) {
                                    markFailed(stripError);
                                    return;
                                }
                                harvestCounters();
                            }

                            // Stage 2: Spatial reuse ping-pong (`restirBufA <-> restirBufB`).
                            MtlBuffer curIn = restirBufA;
                            MtlBuffer curOut = restirBufB;
                            for (uint32_t iter = 0u;
                                 !isCancelled() && iter < restirSpatialPasses; ++iter) {
                                params.restirParams[3] = iter;
                                for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
                                    if (isCancelled()) {
                                        break;
                                    }
                                    const uint32_t y0 = stripIdx * stripRows;
                                    const uint32_t h = std::min(stripRows, config.height - y0);
                                    params.stripY = y0;
                                    params.stripHeight = h;
                                    resetCounters();
                                    if (!runSingleStageCmd(
                                            [&](MtlComputeCommandEncoder enc) {
                                                encodeRestirSpatialKernel(enc, params, curIn,
                                                                          curOut, h);
                                            },
                                            stripError)) {
                                        markFailed(stripError);
                                        return;
                                    }
                                    harvestCounters();
                                }
                                std::swap(curIn, curOut);
                            }

                            // Stage 3: Final shade + accumulate + Welford + strip resolve.
                            params.restirParams[3] = 0u;
                            for (uint32_t stripIdx = 0u;
                                 !isCancelled() && stripIdx < stripsPerPass; ++stripIdx) {
                                const uint32_t y0 = stripIdx * stripRows;
                                const uint32_t h = std::min(stripRows, config.height - y0);
                                params.stripY = y0;
                                params.stripHeight = h;
                                if (!runSingleStageCmd(
                                        [&](MtlComputeCommandEncoder enc) {
                                            encodeRestirShadeKernel(enc, params, curIn, h);
                                        },
                                        stripError)) {
                                    markFailed(stripError);
                                    return;
                                }

                                const size_t stripPixelCount =
                                    static_cast<size_t>(config.width) * static_cast<size_t>(h);
                                framebuffer->writePreResolvedStrip(
                                    y0, h,
                                    std::span<const glm::vec3>(
                                        static_cast<const glm::vec3*>(linearOutBuf.contents),
                                        stripPixelCount),
                                    std::span<const uint8_t>(
                                        static_cast<const uint8_t*>(rgba8OutBuf.contents),
                                        stripPixelCount * 4u),
                                    config.width);

                                pixelsDone = std::min<uint64_t>(
                                    static_cast<uint64_t>(fullPixels),
                                    pixelsDone + static_cast<uint64_t>(stripPixelCount));
                                workUnitsDone = static_cast<uint32_t>(std::min<uint64_t>(
                                    static_cast<uint64_t>(tilesTotal),
                                    static_cast<uint64_t>(workUnitsDone) +
                                        static_cast<uint64_t>(batchSpp)));

                                m_raysCast.store(totalRays, std::memory_order_release);
                                m_samplesEvaluated.store(totalSamples, std::memory_order_release);
                                m_pixelsCompleted.store(pixelsDone, std::memory_order_release);

                                const auto now = std::chrono::steady_clock::now();
                                std::scoped_lock lock(m_stateMutex);
                                m_progress.tilesCompleted = workUnitsDone;
                                m_progress.raysCast = totalRays;
                                m_progress.samplesEvaluated = totalSamples;
                                m_progress.pixelsCompleted = pixelsDone;
                                m_progress.elapsedMs =
                                    std::chrono::duration<double, std::milli>(now - startClock)
                                        .count();
                            }
                        } else {
                            // Standard path tracer (or Case A Inline RIS with 0 spatial passes).
                            for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
                                if (isCancelled()) {
                                    break;
                                }

                                const uint32_t y0 = stripIdx * stripRows;
                                const uint32_t h = std::min(stripRows, config.height - y0);
                                params.stripY = y0;
                                params.stripHeight = h;

                                resetCounters();
                                std::string stripError;
                                if (!runSingleStageCmd(
                                        [&](MtlComputeCommandEncoder enc) {
                                            encodePassKernel(enc, params, h);
                                        },
                                        stripError)) {
                                    markFailed(stripError);
                                    return;
                                }

                                const size_t stripPixelCount =
                                    static_cast<size_t>(config.width) * static_cast<size_t>(h);
                                framebuffer->writePreResolvedStrip(
                                    y0, h,
                                    std::span<const glm::vec3>(
                                        static_cast<const glm::vec3*>(linearOutBuf.contents),
                                        stripPixelCount),
                                    std::span<const uint8_t>(
                                        static_cast<const uint8_t*>(rgba8OutBuf.contents),
                                        stripPixelCount * 4u),
                                    config.width);

                                harvestCounters();
                                pixelsDone = std::min<uint64_t>(
                                    static_cast<uint64_t>(fullPixels),
                                    pixelsDone + static_cast<uint64_t>(stripPixelCount));
                                workUnitsDone = static_cast<uint32_t>(std::min<uint64_t>(
                                    static_cast<uint64_t>(tilesTotal),
                                    static_cast<uint64_t>(workUnitsDone) +
                                        static_cast<uint64_t>(batchSpp)));

                                m_raysCast.store(totalRays, std::memory_order_release);
                                m_samplesEvaluated.store(totalSamples, std::memory_order_release);
                                m_pixelsCompleted.store(pixelsDone, std::memory_order_release);

                                const auto now = std::chrono::steady_clock::now();
                                std::scoped_lock lock(m_stateMutex);
                                m_progress.tilesCompleted = workUnitsDone;
                                m_progress.raysCast = totalRays;
                                m_progress.samplesEvaluated = totalSamples;
                                m_progress.pixelsCompleted = pixelsDone;
                                m_progress.elapsedMs =
                                    std::chrono::duration<double, std::milli>(now - startClock)
                                        .count();
                            }
                        }

                        if (isCancelled()) {
                            break;
                        }

                        sampleCursor += batchSpp;
                        m_passesCompleted.store(static_cast<uint32_t>(passIdx + 1u),
                                                std::memory_order_release);
                    }

                    // Release all GPU rendering & scene buffers BEFORE aux resolve / denoising so
                    // peak unified memory stays minimal on high-resolution renders (C4-010).
                    accumBuf = nil;
                    linearOutBuf = nil;
                    rgba8OutBuf = nil;
                    counterBuf = nil;
                    restirBufA = nil;
                    restirBufB = nil;
                    objBuf = nil;
                    lightBuf = nil;
                    bvhNodeBuf = nil;
                    bvhPrimBuf = nil;
                    meshDescBuf = nil;
                    meshVertBuf = nil;
                    meshIdxBuf = nil;
                    blasNodeBuf = nil;
                    blasPrimBuf = nil;
                    texDescBuf = nil;
                    texLdrBuf = nil;
                    texHdrBuf = nil;
                    hdriCdfBuf = nil;
                    guidingCellBuf = nil;
                    emissiveEmitterBuf = nil;
                    emissiveCdfBuf = nil;
                    causticPhotonBuf = nil;
                    causticCellOffsetsBuf = nil;
                    progressiveCellsBuf = nil;
                    activeTlas = nil;
                    activeBlasResources.clear();
                    activeBlasHolders.clear();
                    hwInstanceObjBuf = nil;

                    // 6. Optional aux AOV + online Welford perceptual luminance variance resolve +
                    //    joint-bilateral HDR denoise after all passes complete cleanly.
                    if (!isCancelled() && config.enableDenoise) {
                        {
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.finalizing = true;
                        }
                        if (enableAuxAov) {
                            const auto* albSrc =
                                static_cast<const float*>(auxAlbedoAccumBuf.contents);
                            const auto* nrmSrc =
                                static_cast<const float*>(auxNormalAccumBuf.contents);
                            const auto* momSrc = static_cast<const float*>(auxMomentBuf.contents);
                            std::vector<glm::vec3> albedoStrip;
                            std::vector<glm::vec3> normalStrip;
                            std::vector<float> varianceStrip;
                            albedoStrip.reserve(maxStripPixels);
                            normalStrip.reserve(maxStripPixels);
                            varianceStrip.reserve(maxStripPixels);

                            for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
                                if (isCancelled()) {
                                    break;
                                }
                                const uint32_t y0 = stripIdx * stripRows;
                                const uint32_t h = std::min(stripRows, config.height - y0);
                                const size_t stripPixelCount =
                                    static_cast<size_t>(config.width) * static_cast<size_t>(h);
                                const size_t basePixel =
                                    static_cast<size_t>(y0) * static_cast<size_t>(config.width);

                                albedoStrip.resize(stripPixelCount);
                                normalStrip.resize(stripPixelCount);
                                varianceStrip.resize(stripPixelCount);

                                for (size_t i = 0; i < stripPixelCount; ++i) {
                                    const size_t pixelIdx = basePixel + i;
                                    const size_t srcOff = pixelIdx * 4u;
                                    const size_t momOff = pixelIdx * 2u;

                                    // `auxAlbedoAccumBuf.w` holds the shared valid AOV sample count
                                    // for both albedo and normal; `auxNormalAccumBuf.w` carries the
                                    // exact finite-radiance sample count matching Welford
                                    // `auxMomentBuf` `(meanY, m2Y)`.
                                    const float aovCnt = albSrc[srcOff + 3u];
                                    glm::vec3 alb{0.0f};
                                    glm::vec3 nrm{0.0f};
                                    if (aovCnt > 0.0f && std::isfinite(aovCnt)) {
                                        const float invCnt = 1.0f / aovCnt;
                                        const float ar = albSrc[srcOff + 0u] * invCnt;
                                        const float ag = albSrc[srcOff + 1u] * invCnt;
                                        const float ab = albSrc[srcOff + 2u] * invCnt;
                                        alb = glm::vec3{
                                            std::isfinite(ar) ? std::clamp(ar, 0.0f, 1.0f) : 0.0f,
                                            std::isfinite(ag) ? std::clamp(ag, 0.0f, 1.0f) : 0.0f,
                                            std::isfinite(ab) ? std::clamp(ab, 0.0f, 1.0f) : 0.0f,
                                        };

                                        const glm::vec3 avgN{
                                            nrmSrc[srcOff + 0u] * invCnt,
                                            nrmSrc[srcOff + 1u] * invCnt,
                                            nrmSrc[srcOff + 2u] * invCnt,
                                        };
                                        const float lenSq = glm::dot(avgN, avgN);
                                        if (lenSq > 1e-6f && std::isfinite(lenSq)) {
                                            nrm = avgN / std::sqrt(lenSq);
                                        }
                                    }
                                    albedoStrip[i] = alb;
                                    normalStrip[i] = nrm;

                                    // Unbiased Welford variance of the sample mean:
                                    // `m2Y / (N * (N - 1))`, with `-1.0f` sentinel for `N <= 1`
                                    // (C4-022).
                                    const float sampleCnt = nrmSrc[srcOff + 3u];
                                    float vMean = -1.0f;
                                    if (sampleCnt >= 1.5f && std::isfinite(sampleCnt)) {
                                        const float m2Y = momSrc[momOff + 1u];
                                        if (std::isfinite(m2Y) && m2Y >= 0.0f) {
                                            const double n = static_cast<double>(sampleCnt);
                                            const double varMean =
                                                static_cast<double>(m2Y) / (n * (n - 1.0));
                                            if (std::isfinite(varMean)) {
                                                vMean = static_cast<float>(std::max(0.0, varMean));
                                            }
                                        }
                                    }
                                    varianceStrip[i] = vMean;
                                }

                                framebuffer->writeAuxStrip(y0, h, albedoStrip, normalStrip,
                                                           varianceStrip, config.width);
                            }
                        }

                        // Release aux GPU buffers BEFORE denoising so peak unified RAM stays
                        // minimal (C4-010).
                        auxAlbedoAccumBuf = nil;
                        auxNormalAccumBuf = nil;
                        auxMomentBuf = nil;

                        if (!isCancelled()) {
                            const float denoiseAspect =
                                (config.height > 0u) ? (static_cast<float>(config.width) /
                                                        static_cast<float>(config.height))
                                                     : 1.0f;
                            DenoiserParams denoiseParams{};
                            denoiseParams.backend = config.denoiserBackend;
                            denoiseParams.exposure = safeExposure;
                            denoiseParams.acesToneMap = config.acesToneMap;
                            denoiseParams.iterations = config.denoisePasses;
                            denoiseParams.strength = config.denoiseStrength;
                            denoiseParams.worldToView = snapshot->camera.viewMatrix();
                            denoiseParams.viewToClip =
                                snapshot->camera.projectionMatrixZO(denoiseAspect);
                            denoiseParams.cancelFlag = &m_cancelRequested;
                            (void)applyDenoiser(*framebuffer, denoiseParams);
                        }
                    } else {
                        auxAlbedoAccumBuf = nil;
                        auxNormalAccumBuf = nil;
                        auxMomentBuf = nil;
                    }

                    const auto endClock = std::chrono::steady_clock::now();
                    const bool wasCancelled = isCancelled();
                    {
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.state =
                            wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                        m_progress.finalizing = false;
                        m_progress.elapsedMs =
                            std::chrono::duration<double, std::milli>(endClock - startClock)
                                .count();
                    }
                }
            } catch (const std::bad_alloc&) {
                markFailedStatic(kOomErrorMsg);
            } catch (const std::exception& ex) {
                try {
                    markFailed(std::string{"Metal path-tracer engine error: "} + ex.what());
                } catch (...) {
                    markFailedStatic(kOomErrorMsg);
                }
            } catch (...) {
                markFailedStatic(kUnknownErrorMsg);
            }
        });
    } catch (const std::bad_alloc&) {
        m_staticErrorMessage.store(kOomErrorMsg, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage.clear();
            m_progress.finalizing = false;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err("Out of memory");
    } catch (const std::exception& ex) {
        std::string errMsg;
        try {
            errMsg = std::string{"Failed to start Metal path-tracer thread: "} + ex.what();
        } catch (...) {
            m_staticErrorMessage.store(kOomErrorMsg, std::memory_order_release);
        }
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = errMsg;
            m_progress.finalizing = false;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(errMsg.empty() ? std::string{"Out of memory"}
                                                      : std::move(errMsg));
    } catch (...) {
        m_staticErrorMessage.store(kUnknownErrorMsg, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage.clear();
            m_progress.finalizing = false;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err("Thread error");
    }

    return core::Result<void>::ok();
}

void PathTracerMetalEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void PathTracerMetalEngine::wait() {
    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }
}

RenderProgress PathTracerMetalEngine::progress() const {
    std::scoped_lock lock(m_stateMutex);
    RenderProgress copy = m_progress;
    copy.raysCast = m_raysCast.load(std::memory_order_acquire);
    copy.samplesEvaluated = m_samplesEvaluated.load(std::memory_order_acquire);
    copy.pixelsCompleted = m_pixelsCompleted.load(std::memory_order_acquire);
    if (copy.state == RenderState::Running) {
        const auto now = std::chrono::steady_clock::now();
        copy.elapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
    }
    if (copy.errorMessage.empty()) {
        const char* staticErr = m_staticErrorMessage.load(std::memory_order_acquire);
        if (staticErr != nullptr) {
            try {
                copy.errorMessage = staticErr;
            } catch (...) {
                // Leave empty if caller is also under OOM pressure.
            }
        }
    }
    return copy;
}

} // namespace rs::render::pathtracer_metal
