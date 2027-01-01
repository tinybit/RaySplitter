#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/log.hpp"
#include "render/engines/whitted_metal/whitted_metal_engine.hpp"
#include "whitted_metal_shader_src.hpp"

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
#include <string>
#include <unordered_map>
#include <vector>

namespace rs::render::whitted_metal {

namespace {

constexpr uint32_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 1024;
constexpr uint32_t kHardMaxDepth = 32; // Matches CPU Whitted max depth & GPU work stack depth
constexpr float kMinFilterRadius = 0.5f;
constexpr float kMinMitchellRadius = 1.0f;
constexpr float kMaxFilterRadius = 3.0f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint64_t kMaxFramebufferBytes = 8ull * 1024ull * 1024ull * 1024ull;
constexpr NSUInteger kBlasScratchAlignment = 256u;

struct alignas(16) GpuObject {
    float invRow0[4];
    float invRow1[4];
    float invRow2[4];
    float normRow0[4];
    float normRow1[4];
    float normRow2[4];
    float modelRow0[4];
    float modelRow1[4];
    float modelRow2[4];
    float aabbMin[4];
    float aabbMax[4];
    float albedoRefl[4];
    float specShininess[4];
    float emissionTrans[4];
    float matParams[4];     // x = metallic, y = ior, z = roughness, w = normalStrength
    int32_t meshAndTex0[4]; // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int32_t primAndTex1[4]; // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuObject) == 272, "GpuObject must match Metal layout (272 bytes)");

struct alignas(16) GpuLight {
    float posOrDir[4];          // xyz = pos (Point/Area) or dirToLight (Dir), w = type (0/1/2)
    float radiance[4];          // rgb = max(color, 0) * intensity, w = doubleSided ? 1.0f : 0.0f
    float emitNormalAndArea[4]; // xyz = normalized emitNormal (Area), w = safeArea
    float axisUAndWidth[4];     // xyz = axisU (Area), w = width (Area) or radius (Point)
    float axisVAndHeight[4];    // xyz = axisV (Area), w = height (Area) or angularRadiusRad (Dir)
};
static_assert(sizeof(GpuLight) == 80, "GpuLight must match Metal layout (80 bytes)");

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

struct alignas(16) GpuRenderParams {
    uint32_t width;
    uint32_t height;
    uint32_t stripY;
    uint32_t stripHeight;

    uint32_t spp;
    uint32_t maxDepth;
    uint32_t samplePattern;
    uint32_t filterType;

    float filterRadius;
    uint32_t adaptiveActive;
    uint32_t minAdaptiveSamples;
    float adaptiveThreshold;

    uint32_t showSampleHeatmap;
    uint32_t dofActive;
    float aperture;
    float focusDistance;

    uint32_t isPerspective;
    uint32_t gridDim;
    uint32_t useSkyGradient;
    uint32_t enableShadows;

    uint32_t enableReflections;
    uint32_t enableRefractions;
    uint32_t enableFog;
    uint32_t acesToneMap;

    float fogDensity;
    float ambientStrength;
    float exposure;
    uint32_t objectCount;

    uint32_t lightCount;
    uint32_t useBvh;
    uint32_t hasTransmissiveObjects;
    uint32_t directResolve;

    int32_t environmentTexIndex;
    float environmentIntensity;
    float environmentRotationDeg;
    uint32_t meshCount;

    uint32_t textureCount;
    float orthoNear;
    uint32_t gridDimY;
    uint32_t bvhNodeCount;

    uint32_t enableSoftShadows;
    uint32_t enableGlossyReflRefr;
    uint32_t enableAmbientOcclusion;
    uint32_t aoSamples;

    float aoRadius;
    float aoStrength;
    uint32_t enableVolumetricFog;
    uint32_t fogSteps;

    float fogAnisotropy;
    float fogScatterStrength;
    uint32_t useHwRt;
    uint32_t hwInstanceCount;

    float backgroundColor[4];
    float fogColor[4];
    float camOrigin[4];
    float camForward[4];
    float camRight[4];
    float camUp[4];
    float camTopLeft[4];
    float camStepU[4];
    float camStepV[4];
};
static_assert(offsetof(GpuRenderParams, backgroundColor) == 208,
              "GpuRenderParams float4 block must start on a 16-byte boundary matching MSL");
static_assert(sizeof(GpuRenderParams) == 352,
              "GpuRenderParams must match Metal layout (352 bytes)");
static_assert(sizeof(GpuRenderParams) % 16 == 0, "GpuRenderParams must be 16-byte aligned");

struct alignas(16) GpuCounters {
    uint32_t stripRaysLo;
    uint32_t stripRaysHi;
    uint32_t stripSamplesLo;
    uint32_t stripSamplesHi;
};
static_assert(sizeof(GpuCounters) == 16, "GpuCounters must match Metal layout (16 bytes)");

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

[[nodiscard]] uint32_t filterToU32(scene::ReconstructionFilter f) noexcept {
    switch (f) {
    case scene::ReconstructionFilter::Mitchell:
        return 0u;
    case scene::ReconstructionFilter::BlackmanHarris:
        return 1u;
    case scene::ReconstructionFilter::Gaussian:
        return 2u;
    case scene::ReconstructionFilter::Tent:
        return 3u;
    case scene::ReconstructionFilter::Box:
        return 4u;
    }
    return 0u;
}

[[nodiscard]] float effectiveFilterRadius(scene::ReconstructionFilter filter,
                                          float requestedRadius) noexcept {
    if (filter == scene::ReconstructionFilter::Box) {
        return 0.5f;
    }
    const float safeRadius = std::isfinite(requestedRadius) ? requestedRadius : 1.5f;
    const float minRadius = (filter == scene::ReconstructionFilter::Mitchell) ? kMinMitchellRadius
                                                                              : kMinFilterRadius;
    return std::clamp(safeRadius, minRadius, kMaxFilterRadius);
}

[[nodiscard]] glm::vec3 safeNonNegColor(const glm::vec3& c, const glm::vec3& fallback) noexcept {
    return glm::vec3{
        (std::isfinite(c.r) && c.r >= 0.0f) ? c.r : fallback.r,
        (std::isfinite(c.g) && c.g >= 0.0f) ? c.g : fallback.g,
        (std::isfinite(c.b) && c.b >= 0.0f) ? c.b : fallback.b,
    };
}

[[nodiscard]] std::string nsErrorToString(NSError* error) {
    if (error == nil || error.localizedDescription == nil) {
        return "unknown";
    }
    const char* utf8 = [error.localizedDescription UTF8String];
    return utf8 != nullptr ? std::string{utf8} : std::string{"unknown"};
}

/// Builds a 2D van der Corput / Morton bit-reversed cell order over [0, gridX) x [0, gridY)
/// matching WhittedCpuEngine so early-stopped adaptive Stratified/UniformGrid samples cover all
/// 4 pixel quadrants instead of one top strip and 2-SPP drafts have zero vertical shift.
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
    for (uint32_t k = 0; k < totalPow2; ++k) {
        uint32_t sx = 0u;
        uint32_t sy = 0u;
        for (uint32_t b = 0; b < bits; ++b) {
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

[[nodiscard]] NSUInteger alignUp(NSUInteger value, NSUInteger alignment) noexcept {
    const NSUInteger safeVal = std::max<NSUInteger>(alignment, value);
    const NSUInteger rem = safeVal % alignment;
    return (rem == 0u) ? safeVal : (safeVal + (alignment - rem));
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

struct CachedHdrTexture {
    const scene::Texture* ptr = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::weak_ptr<const scene::Texture> weakRef;
    MtlBuffer buffer = nil;
};

/// Process-wide cached Metal device, command queue, compiled compute pipelines, per-mesh hardware
/// ray-tracing BLAS cache, and packed HDRI buffer cache so subsequent renders and live previews
/// incur zero shader-compile, BLAS-rebuild, or HDRI-repack overhead. Transient initialization
/// failures are never cached permanently.
struct SharedMetalRuntime {
    std::mutex mutex;
    bool initialized = false;
    bool hwRtSupported = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> tracePipeline = nil;
    id<MTLComputePipelineState> filterPipeline = nil;
    id<MTLAccelerationStructure> dummyBlas = nil;
    id<MTLAccelerationStructure> dummyTlas = nil;

    std::mutex blasCacheMutex;
    std::unordered_map<uintptr_t, CachedHwBlas> hwBlasCache;

    std::mutex hdrCacheMutex;
    CachedHdrTexture hdrCache{};

    static SharedMetalRuntime& instance() {
        static SharedMetalRuntime runtime;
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
                // `device.maxBufferLength`.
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
        if (initialized && device != nil && queue != nil && tracePipeline != nil &&
            filterPipeline != nil) {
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
                outError = "Failed to create Metal command queue";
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
                        "WhittedMetal",
                        "Failed to build dummy Metal acceleration structures; falling back to "
                        "software BVH");
                    detectedHwRt = false;
                }
            }

            NSError* error = nil;
            const std::string shaderSrc = whittedMetalShaderSource();
            NSString* source = [[NSString alloc] initWithBytes:shaderSrc.data()
                                                        length:shaderSrc.size()
                                                      encoding:NSUTF8StringEncoding];
            if (source == nil) {
                outError = "Failed to encode Metal ray-tracing shader source as UTF-8";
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
                outError =
                    std::string{"Failed to compile Metal ray-tracing shader: "} +
                    nsErrorToString(error);
                return false;
            }

            id<MTLFunction> traceFn = [library newFunctionWithName:@"whittedTraceKernel"];
            id<MTLFunction> filterFn = [library newFunctionWithName:@"whittedFilterResolveKernel"];
            if (traceFn == nil || filterFn == nil) {
                outError = "Missing expected Metal compute entry points";
                return false;
            }

            id<MTLComputePipelineState> tracePso =
                [dev newComputePipelineStateWithFunction:traceFn error:&error];
            if (tracePso == nil) {
                outError =
                    std::string{"Failed to create Metal trace pipeline: "} +
                    nsErrorToString(error);
                return false;
            }

            id<MTLComputePipelineState> filterPso =
                [dev newComputePipelineStateWithFunction:filterFn error:&error];
            if (filterPso == nil) {
                outError =
                    std::string{"Failed to create Metal filter pipeline: "} +
                    nsErrorToString(error);
                return false;
            }

            device = dev;
            queue = q;
            tracePipeline = tracePso;
            filterPipeline = filterPso;
            hwRtSupported = detectedHwRt;
            dummyBlas = builtDummyBlas;
            dummyTlas = builtDummyTlas;
            initialized = true;

            const char* devUtf8 = (device.name != nil) ? [device.name UTF8String] : nullptr;
            const std::string devName =
                (devUtf8 != nullptr) ? std::string{devUtf8} : std::string{"Unknown Metal GPU"};
            if (hwRtSupported) {
                core::logInfo("WhittedMetal",
                              "Hardware Ray Tracing active on " + devName +
                                  " (MTLAccelerationStructure + cached mesh BLASes)");
            } else {
                core::logInfo("WhittedMetal",
                              "Software BVH traversal active on " + devName +
                                  " (hardware ray tracing unavailable)");
            }
        }
        return true;
    }

    MtlBuffer lookupCachedHdr(const std::shared_ptr<const scene::Texture>& tex) {
        std::scoped_lock lock(hdrCacheMutex);
        if (hdrCache.buffer != nil) {
            const auto alive = hdrCache.weakRef.lock();
            if (!alive) {
                hdrCache = CachedHdrTexture{};
            } else if (tex && alive.get() == tex.get() && hdrCache.ptr == tex.get() &&
                       hdrCache.width == tex->width && hdrCache.height == tex->height) {
                return hdrCache.buffer;
            }
        }
        return nil;
    }

    void storeCachedHdr(const std::shared_ptr<const scene::Texture>& tex, MtlBuffer buf) {
        if (!tex || buf == nil) {
            return;
        }
        std::scoped_lock lock(hdrCacheMutex);
        hdrCache.ptr = tex.get();
        hdrCache.width = tex->width;
        hdrCache.height = tex->height;
        hdrCache.weakRef = tex;
        hdrCache.buffer = buf;
    }

    void pruneExpiredHdrCache() {
        std::scoped_lock lock(hdrCacheMutex);
        if (hdrCache.buffer != nil && hdrCache.weakRef.expired()) {
            hdrCache = CachedHdrTexture{};
        }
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

struct WhittedMetalEngine::Impl {
    // All Metal resources are managed by SharedMetalRuntime + per-render autoreleasepool buffers.
};

WhittedMetalEngine::WhittedMetalEngine() : m_impl(std::make_unique<Impl>()) {}

WhittedMetalEngine::~WhittedMetalEngine() {
    cancel();
    wait();
}

bool WhittedMetalEngine::isAvailable() noexcept {
    return SharedMetalRuntime::instance().hasMetalDevice();
}

std::string WhittedMetalEngine::deviceName() {
    return SharedMetalRuntime::instance().queryMetalDeviceName();
}

core::Result<void> WhittedMetalEngine::startRender(std::shared_ptr<const SceneSnapshot> snapshot,
                                                   const RenderConfig& config,
                                                   scene::Framebuffer& targetFramebuffer) {
    if (!snapshot) {
        return core::Result<void>::err("Cannot start Metal render with null scene snapshot");
    }
    if (config.width == 0 || config.height == 0 || config.width > 16384u ||
        config.height > 16384u) {
        return core::Result<void>::err("Render resolution must be in 1..16384");
    }

    const uint32_t spp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
    const float filterRadius =
        effectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
    const float safeAperture = std::isfinite(config.aperture)
                                   ? std::clamp(config.aperture, 0.0f, kMaxAperture)
                                   : 0.0f;
    const bool isPerspective =
        (snapshot->camera.projection == scene::ProjectionType::Perspective);
    const bool dofActive = (config.enableDof && isPerspective && safeAperture > 1e-5f);
    const bool needsFilterPass =
        (!config.showSampleHeatmap &&
         config.reconstructionFilter != scene::ReconstructionFilter::Box &&
         filterRadius > 0.5f && (spp > 1u || dofActive));

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Account for Framebuffer (16 B/px) + optional Metal hdrAccum (16 B/px when filter pass runs).
    const uint64_t bytesPerPixel = needsFilterPass ? 32ull : 16ull;
    const uint64_t estimatedBytes = pixelCount64 * bytesPerPixel;
    if (estimatedBytes > kMaxFramebufferBytes) {
        return core::Result<void>::err(
            "Requested resolution exceeds safe 8 GiB unified GPU/CPU memory budget");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("A Metal render is already in progress");
    }

    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }

    std::string runtimeErr;
    if (!SharedMetalRuntime::instance().ensureInitialized(runtimeErr)) {
        return core::Result<void>::err(runtimeErr);
    }

    const auto startClock = std::chrono::steady_clock::now();
    m_cancelRequested.store(false, std::memory_order_release);
    {
        std::scoped_lock lock(m_progressMutex);
        m_startTime = startClock;
        m_progress = RenderProgress{};
        m_progress.state = RenderState::Running;
    }
    m_running.store(true, std::memory_order_release);

    try {
        m_workerThread = std::thread([this, snapshot = std::move(snapshot), config,
                                      framebuffer = &targetFramebuffer, startClock, spp,
                                      filterRadius, safeAperture, isPerspective, dofActive,
                                      needsFilterPass]() {
            struct RunningGuard {
                std::atomic<bool>& flag;
                ~RunningGuard() noexcept { flag.store(false, std::memory_order_release); }
            } runningGuard{m_running};

            auto markFailed = [&](const std::string& msg) {
                const auto now = std::chrono::steady_clock::now();
                std::scoped_lock lock(m_progressMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage = msg;
                m_progress.elapsedMs =
                    std::chrono::duration<double, std::milli>(now - startClock).count();
                m_progress.finalizing = false;
            };

            auto markCancelled = [&]() {
                const auto now = std::chrono::steady_clock::now();
                std::scoped_lock lock(m_progressMutex);
                m_progress.state = RenderState::Cancelled;
                m_progress.finalizing = false;
                m_progress.elapsedMs =
                    std::chrono::duration<double, std::milli>(now - startClock).count();
            };

            auto isCancelled = [&]() noexcept -> bool {
                return m_cancelRequested.load(std::memory_order_acquire);
            };

            try {
                @autoreleasepool {
                    auto& rt = SharedMetalRuntime::instance();
                    MtlDevice device = rt.device;
                    MtlCommandQueue queue = rt.queue;
                    std::string bufErr;

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1. Pack SceneSnapshot into Metal-aligned shared unified memory buffers
                    //    BEFORE touching targetFramebuffer (so failures or setup cancel never wipe
                    //    the previous rendered image).
                    const size_t objCount = snapshot->objects.size();
                    const size_t kMaxU32 =
                        static_cast<size_t>(std::numeric_limits<uint32_t>::max());
                    if (objCount > kMaxU32) {
                        markFailed("Scene object count exceeds 32-bit Metal GPU indexing limits");
                        return;
                    }

                    MtlBuffer objBuf = allocTypedBuffer(device, objCount, sizeof(GpuObject),
                                                        MTLResourceStorageModeShared, "objects",
                                                        bufErr);
                    if (objBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    auto* gpuObjs = static_cast<GpuObject*>(objBuf.contents);
                    if (objCount == 0u) {
                        std::memset(gpuObjs, 0, sizeof(GpuObject));
                    }
                    for (size_t i = 0; i < objCount; ++i) {
                        const CompiledObject& src = snapshot->objects[i];
                        GpuObject& dst = gpuObjs[i];
                        // GLM matrices are column-major: m[col][row] -> pack row-major 3x4 affine.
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
                        dst.normRow0[3] = 0.0f;

                        dst.normRow1[0] = src.normalMatrix[0][1];
                        dst.normRow1[1] = src.normalMatrix[1][1];
                        dst.normRow1[2] = src.normalMatrix[2][1];
                        dst.normRow1[3] = 0.0f;

                        dst.normRow2[0] = src.normalMatrix[0][2];
                        dst.normRow2[1] = src.normalMatrix[1][2];
                        dst.normRow2[2] = src.normalMatrix[2][2];
                        dst.normRow2[3] = 0.0f;

                        dst.modelRow0[0] = src.modelMatrix[0][0];
                        dst.modelRow0[1] = src.modelMatrix[1][0];
                        dst.modelRow0[2] = src.modelMatrix[2][0];
                        dst.modelRow0[3] = 0.0f;

                        dst.modelRow1[0] = src.modelMatrix[0][1];
                        dst.modelRow1[1] = src.modelMatrix[1][1];
                        dst.modelRow1[2] = src.modelMatrix[2][1];
                        dst.modelRow1[3] = 0.0f;

                        dst.modelRow2[0] = src.modelMatrix[0][2];
                        dst.modelRow2[1] = src.modelMatrix[1][2];
                        dst.modelRow2[2] = src.modelMatrix[2][2];
                        dst.modelRow2[3] = 0.0f;

                        dst.aabbMin[0] = src.worldAabb.min.x;
                        dst.aabbMin[1] = src.worldAabb.min.y;
                        dst.aabbMin[2] = src.worldAabb.min.z;
                        dst.aabbMin[3] = 0.0f;

                        dst.aabbMax[0] = src.worldAabb.max.x;
                        dst.aabbMax[1] = src.worldAabb.max.y;
                        dst.aabbMax[2] = src.worldAabb.max.z;
                        dst.aabbMax[3] = 0.0f;

                        dst.albedoRefl[0] = src.material.albedo.r;
                        dst.albedoRefl[1] = src.material.albedo.g;
                        dst.albedoRefl[2] = src.material.albedo.b;
                        dst.albedoRefl[3] = src.material.reflectivity;

                        dst.specShininess[0] = src.material.specular.r;
                        dst.specShininess[1] = src.material.specular.g;
                        dst.specShininess[2] = src.material.specular.b;
                        dst.specShininess[3] = src.material.shininess;

                        const float emissiveStrength =
                            std::isfinite(src.material.emissiveStrength)
                                ? std::max(src.material.emissiveStrength, 0.0f)
                                : 1.0f;
                        dst.emissionTrans[0] = src.material.emission.r * emissiveStrength;
                        dst.emissionTrans[1] = src.material.emission.g * emissiveStrength;
                        dst.emissionTrans[2] = src.material.emission.b * emissiveStrength;
                        dst.emissionTrans[3] = src.material.transmission;

                        dst.matParams[0] = std::isfinite(src.material.metallic)
                                               ? std::clamp(src.material.metallic, 0.0f, 1.0f)
                                               : 0.0f;
                        dst.matParams[1] = std::isfinite(src.material.ior)
                                               ? std::max(src.material.ior, 1.0001f)
                                               : 1.5f;
                        dst.matParams[2] = std::isfinite(src.material.roughness)
                                               ? std::clamp(src.material.roughness, 0.0f, 1.0f)
                                               : 0.5f;
                        dst.matParams[3] = std::isfinite(src.material.normalStrength)
                                               ? std::clamp(src.material.normalStrength, 0.0f, 4.0f)
                                               : 1.0f;

                        dst.meshAndTex0[0] = src.meshIndex;
                        dst.meshAndTex0[1] = src.albedoTexIndex;
                        dst.meshAndTex0[2] = src.normalTexIndex;
                        dst.meshAndTex0[3] = src.metallicRoughnessTexIndex;

                        dst.primAndTex1[0] = src.emissiveTexIndex;
                        dst.primAndTex1[1] =
                            static_cast<int32_t>(primitiveTypeToU32(src.primitive));
                        dst.primAndTex1[2] = 0;
                        dst.primAndTex1[3] = 0;
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    const size_t lightCount = snapshot->compiledLights.size();
                    if (lightCount > kMaxU32) {
                        markFailed("Scene light count exceeds 32-bit Metal GPU indexing limits");
                        return;
                    }
                    MtlBuffer lightBuf = allocTypedBuffer(device, lightCount, sizeof(GpuLight),
                                                          MTLResourceStorageModeShared, "lights",
                                                          bufErr);
                    if (lightBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    auto* gpuLights = static_cast<GpuLight*>(lightBuf.contents);
                    if (lightCount == 0u) {
                        std::memset(gpuLights, 0, sizeof(GpuLight));
                    }
                    for (size_t i = 0; i < lightCount; ++i) {
                        const CompiledLight& src = snapshot->compiledLights[i];
                        GpuLight& dst = gpuLights[i];
                        dst = GpuLight{};
                        switch (src.type) {
                        case scene::LightType::Point: {
                            const float safeRadius =
                                (std::isfinite(src.radius) && src.radius > 0.0f) ? src.radius
                                                                                 : 0.0f;
                            dst.posOrDir[0] = src.position.x;
                            dst.posOrDir[1] = src.position.y;
                            dst.posOrDir[2] = src.position.z;
                            dst.posOrDir[3] = 0.0f;
                            dst.emitNormalAndArea[0] = 0.0f;
                            dst.emitNormalAndArea[1] = -1.0f;
                            dst.emitNormalAndArea[2] = 0.0f;
                            dst.emitNormalAndArea[3] = 0.0f;
                            dst.axisUAndWidth[0] = 1.0f;
                            dst.axisUAndWidth[1] = 0.0f;
                            dst.axisUAndWidth[2] = 0.0f;
                            dst.axisUAndWidth[3] = safeRadius;
                            dst.axisVAndHeight[0] = 0.0f;
                            dst.axisVAndHeight[1] = 0.0f;
                            dst.axisVAndHeight[2] = 1.0f;
                            dst.axisVAndHeight[3] = 0.0f;
                            break;
                        }
                        case scene::LightType::Directional: {
                            const float safeAngRad =
                                (std::isfinite(src.angularRadiusRad) &&
                                 src.angularRadiusRad > 0.0f)
                                    ? src.angularRadiusRad
                                    : 0.0f;
                            dst.posOrDir[0] = src.dirToLight.x;
                            dst.posOrDir[1] = src.dirToLight.y;
                            dst.posOrDir[2] = src.dirToLight.z;
                            dst.posOrDir[3] = 1.0f;
                            dst.emitNormalAndArea[0] = src.emitNormal.x;
                            dst.emitNormalAndArea[1] = src.emitNormal.y;
                            dst.emitNormalAndArea[2] = src.emitNormal.z;
                            dst.emitNormalAndArea[3] = 0.0f;
                            dst.axisUAndWidth[0] = 1.0f;
                            dst.axisUAndWidth[1] = 0.0f;
                            dst.axisUAndWidth[2] = 0.0f;
                            dst.axisUAndWidth[3] = 0.0f;
                            dst.axisVAndHeight[0] = 0.0f;
                            dst.axisVAndHeight[1] = 0.0f;
                            dst.axisVAndHeight[2] = 1.0f;
                            dst.axisVAndHeight[3] = safeAngRad;
                            break;
                        }
                        case scene::LightType::Area: {
                            const float safeWidth =
                                (std::isfinite(src.width) && src.width > 0.0f) ? src.width : 0.0f;
                            const float safeHeight =
                                (std::isfinite(src.height) && src.height > 0.0f) ? src.height
                                                                                 : 0.0f;
                            const float safeArea =
                                std::max(std::isfinite(src.area) ? src.area : 0.0f,
                                         safeWidth * safeHeight);
                            dst.posOrDir[0] = src.position.x;
                            dst.posOrDir[1] = src.position.y;
                            dst.posOrDir[2] = src.position.z;
                            dst.posOrDir[3] = 2.0f;
                            dst.emitNormalAndArea[0] = src.emitNormal.x;
                            dst.emitNormalAndArea[1] = src.emitNormal.y;
                            dst.emitNormalAndArea[2] = src.emitNormal.z;
                            dst.emitNormalAndArea[3] = safeArea;
                            dst.axisUAndWidth[0] = src.axisU.x;
                            dst.axisUAndWidth[1] = src.axisU.y;
                            dst.axisUAndWidth[2] = src.axisU.z;
                            dst.axisUAndWidth[3] = safeWidth;
                            dst.axisVAndHeight[0] = src.axisV.x;
                            dst.axisVAndHeight[1] = src.axisV.y;
                            dst.axisVAndHeight[2] = src.axisV.z;
                            dst.axisVAndHeight[3] = safeHeight;
                            break;
                        }
                        }
                        dst.radiance[0] = src.radiance.r;
                        dst.radiance[1] = src.radiance.g;
                        dst.radiance[2] = src.radiance.b;
                        dst.radiance[3] = src.doubleSided ? 1.0f : 0.0f;
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1a. Hardware Ray Tracing BLAS Cache + Per-Render TLAS (macOS 12+ Apple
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
                                            "WhittedMetal",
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

                    // 1b. Pack TLAS BVH buffers (Hybrid Analytic-only BVH when HW RT is active;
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

                    MtlBuffer bvhNodeBuf = allocTypedBuffer(
                        device, allocBvhNodes, sizeof(GpuBvhNode), MTLResourceStorageModeShared,
                        "bvhNodes", bufErr);
                    if (bvhNodeBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer bvhPrimBuf = allocTypedBuffer(device, allocBvhPrims, sizeof(uint32_t),
                                                            MTLResourceStorageModeShared,
                                                            "bvhPrims", bufErr);
                    if (bvhPrimBuf == nil) {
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

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 1c. Pack flat GPU Mesh & optional software per-mesh BLAS buffers (always
                    //     >= 1 dummy element; software BLASes skipped when HW RT is active).
                    size_t totalMeshVerts = 0;
                    size_t totalMeshIndices = 0;
                    size_t totalBlasNodes = 0;
                    size_t totalBlasPrims = 0;
                    for (const auto& meshPtr : snapshot->meshes) {
                        if (!meshPtr || meshPtr->empty()) {
                            continue;
                        }
                        totalMeshVerts += meshPtr->positions.size();
                        totalMeshIndices += static_cast<size_t>(meshPtr->triangleCount()) * 3u;
                        if (!useHwRt) {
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

                    MtlBuffer meshDescBuf = allocTypedBuffer(
                        device, meshCount, sizeof(GpuMeshDesc), MTLResourceStorageModeShared,
                        "meshDescs", bufErr);
                    if (meshDescBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer meshVertBuf = allocTypedBuffer(
                        device, totalMeshVerts, sizeof(GpuMeshVertex), MTLResourceStorageModeShared,
                        "meshVertices", bufErr);
                    if (meshVertBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer meshIdxBuf = allocTypedBuffer(
                        device, totalMeshIndices, sizeof(uint32_t), MTLResourceStorageModeShared,
                        "meshIndices", bufErr);
                    if (meshIdxBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer blasNodeBuf = allocTypedBuffer(
                        device, totalBlasNodes, sizeof(GpuBvhNode), MTLResourceStorageModeShared,
                        "blasNodes", bufErr);
                    if (blasNodeBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer blasPrimBuf = allocTypedBuffer(
                        device, totalBlasPrims, sizeof(uint32_t), MTLResourceStorageModeShared,
                        "blasPrims", bufErr);
                    if (blasPrimBuf == nil) {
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
                        if (isCancelled()) {
                            markCancelled();
                            return;
                        }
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

                        desc.vertexOffset = static_cast<uint32_t>(vertCursor);
                        desc.indexOffset = static_cast<uint32_t>(idxCursor);
                        desc.triangleCount = triCount;
                        desc.blasNodeOffset = useHwRt ? 0u : static_cast<uint32_t>(blasNodeCursor);
                        desc.blasNodeCount =
                            useHwRt ? 0u : static_cast<uint32_t>(blasNodesSpan.size());
                        desc.blasPrimOffset = useHwRt ? 0u : static_cast<uint32_t>(blasPrimCursor);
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

                        if (!useHwRt) {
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

                    // 1c. Pack flat GPU Texture buffers (LDR RGBA8 + cached HDR float4).
                    const size_t texCount = snapshot->textures.size();
                    size_t totalLdrPixels = 0;
                    size_t totalHdrPixels = 0;
                    size_t hdrTexCount = 0;
                    size_t singleHdrIdx = 0;
                    for (size_t i = 0; i < texCount; ++i) {
                        const auto& texPtr = snapshot->textures[i];
                        if (!texPtr || !texPtr->valid()) {
                            continue;
                        }
                        const size_t pxCount =
                            static_cast<size_t>(texPtr->width) *
                            static_cast<size_t>(texPtr->height);
                        if (texPtr->isHdr()) {
                            totalHdrPixels += pxCount;
                            ++hdrTexCount;
                            singleHdrIdx = i;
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

                    MtlBuffer texDescBuf = allocTypedBuffer(
                        device, texCount, sizeof(GpuTextureDesc), MTLResourceStorageModeShared,
                        "texDescs", bufErr);
                    if (texDescBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer texLdrBuf = allocTypedBuffer(
                        device, totalLdrPixels, sizeof(uint32_t), MTLResourceStorageModeShared,
                        "texLdrPixels", bufErr);
                    if (texLdrBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    // Reuse cached packed HDRI Metal buffer across renders/live-preview restarts
                    // keyed by (Texture*, width, height) + weak_ptr liveness (C3-027).
                    MtlBuffer texHdrBuf = nil;
                    bool usedCachedSingleHdr = false;
                    if (hdrTexCount == 1u) {
                        const auto& hdrPtr = snapshot->textures[singleHdrIdx];
                        texHdrBuf = rt.lookupCachedHdr(hdrPtr);
                        if (texHdrBuf != nil) {
                            usedCachedSingleHdr = true;
                        }
                    } else if (hdrTexCount == 0u) {
                        rt.pruneExpiredHdrCache();
                    }

                    if (texHdrBuf == nil) {
                        texHdrBuf = allocTypedBuffer(device, totalHdrPixels, sizeof(GpuHdrPixel),
                                                     MTLResourceStorageModeShared, "texHdrPixels",
                                                     bufErr);
                        if (texHdrBuf == nil) {
                            markFailed(bufErr);
                            return;
                        }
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
                        if (isCancelled()) {
                            markCancelled();
                            return;
                        }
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
                            if (!usedCachedSingleHdr) {
                                const float* srcRgb = tex.rgbFloat.data();
                                const size_t rowW = static_cast<size_t>(tex.width);
                                for (uint32_t row = 0; row < tex.height; ++row) {
                                    if ((row & 63u) == 0u && isCancelled()) {
                                        markCancelled();
                                        return;
                                    }
                                    const size_t rowStart = static_cast<size_t>(row) * rowW;
                                    for (size_t x = 0; x < rowW; ++x) {
                                        const size_t p = rowStart + x;
                                        GpuHdrPixel& dstP = gpuTexHdr[hdrCursor + p];
                                        dstP.rgba[0] = srcRgb[p * 3u + 0u];
                                        dstP.rgba[1] = srcRgb[p * 3u + 1u];
                                        dstP.rgba[2] = srcRgb[p * 3u + 2u];
                                        dstP.rgba[3] = 1.0f;
                                    }
                                }
                            }
                            hdrCursor += pxCount;
                        } else {
                            desc.pixelOffset = static_cast<uint32_t>(ldrCursor);
                            desc.format =
                                (tex.colorSpace == scene::TextureColorSpace::Srgb) ? 0u : 1u;
                            const uint8_t* srcRgba = tex.rgba8.data();
                            const size_t rowW = static_cast<size_t>(tex.width);
                            for (uint32_t row = 0; row < tex.height; ++row) {
                                if ((row & 127u) == 0u && isCancelled()) {
                                    markCancelled();
                                    return;
                                }
                                const size_t rowStart = static_cast<size_t>(row) * rowW;
                                for (size_t x = 0; x < rowW; ++x) {
                                    const size_t p = rowStart + x;
                                    const uint32_t r = static_cast<uint32_t>(srcRgba[p * 4u + 0u]);
                                    const uint32_t g = static_cast<uint32_t>(srcRgba[p * 4u + 1u]);
                                    const uint32_t b = static_cast<uint32_t>(srcRgba[p * 4u + 2u]);
                                    const uint32_t a = static_cast<uint32_t>(srcRgba[p * 4u + 3u]);
                                    gpuTexLdr[ldrCursor + p] =
                                        r | (g << 8u) | (b << 16u) | (a << 24u);
                                }
                            }
                            ldrCursor += pxCount;
                        }
                    }

                    if (hdrTexCount == 1u && !usedCachedSingleHdr) {
                        rt.storeCachedHdr(snapshot->textures[singleHdrIdx], texHdrBuf);
                    }

                    // 1d. Build progressive 2D Morton/van der Corput cell order for Stratified &
                    //     UniformGrid (matching WhittedCpuEngine, C3-009).
                    const uint32_t gridX =
                        (spp > 1u)
                            ? static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(spp))))
                            : 1u;
                    const uint32_t gridY = (spp > 1u) ? ((spp + gridX - 1u) / gridX) : 1u;
                    const std::vector<uint32_t> progressiveCells =
                        buildProgressiveGridOrder(gridX, gridY);
                    MtlBuffer progressiveCellsBuf = allocTypedBuffer(
                        device, progressiveCells.size(), sizeof(uint32_t),
                        MTLResourceStorageModeShared, "progressiveCells", bufErr);
                    if (progressiveCellsBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    std::memcpy(progressiveCellsBuf.contents, progressiveCells.data(),
                                progressiveCells.size() * sizeof(uint32_t));

                    // 2. Allocate optional full-frame HDR accumulation buffer + strip staging.
                    //    Lower strip row floor to 1 so even 16K x 1024 spp stays inside the
                    //    ~64M-ray GPU watchdog budget (C3-011). Skip full-frame hdrAccumBuf when
                    //    directResolve == 1 (Box / 1 spp / heatmap) to save up to 4 GiB VRAM
                    //    (C3-012).
                    const uint64_t targetRaysPerStrip = 64ull * 1024ull * 1024ull;
                    uint64_t approxRaysPerSample = 2ull;
                    if (config.enableAmbientOcclusion) {
                        approxRaysPerSample +=
                            static_cast<uint64_t>(std::clamp(config.aoSamples, 1u, 16u));
                    }
                    if (config.enableFog && config.enableVolumetricFog &&
                        std::isfinite(config.fogDensity) && config.fogDensity > 0.0f &&
                        std::isfinite(config.fogScatterStrength) &&
                        config.fogScatterStrength > 0.0f) {
                        approxRaysPerSample +=
                            static_cast<uint64_t>(std::clamp(config.fogSteps, 4u, 128u)) *
                            std::max<uint64_t>(1ull, static_cast<uint64_t>(lightCount));
                    }
                    const uint64_t approxRaysPerRow = std::max<uint64_t>(
                        1ull, static_cast<uint64_t>(config.width) * static_cast<uint64_t>(spp) *
                                  approxRaysPerSample);
                    const uint32_t computedRows = static_cast<uint32_t>(
                        std::clamp<uint64_t>(targetRaysPerStrip / approxRaysPerRow, 1ull, 512ull));
                    const uint32_t stripRows = std::min(config.height, computedRows);
                    const uint32_t totalStrips = (config.height + stripRows - 1u) / stripRows;

                    const size_t fullPixels =
                        static_cast<size_t>(config.width) * static_cast<size_t>(config.height);
                    const size_t maxStripPixels =
                        static_cast<size_t>(config.width) * static_cast<size_t>(stripRows);

                    const size_t hdrAccumElems = needsFilterPass ? fullPixels : 1u;
                    MtlBuffer hdrAccumBuf = allocTypedBuffer(
                        device, hdrAccumElems, 4u * sizeof(float), MTLResourceStorageModePrivate,
                        "hdrAccum", bufErr);
                    if (hdrAccumBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer stripLinearBuf = allocTypedBuffer(
                        device, maxStripPixels, sizeof(glm::vec3), MTLResourceStorageModeShared,
                        "stripLinear", bufErr);
                    if (stripLinearBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer stripRgbaBuf = allocTypedBuffer(
                        device, maxStripPixels, 4u, MTLResourceStorageModeShared, "stripRgba",
                        bufErr);
                    if (stripRgbaBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }
                    MtlBuffer counterBuf = allocTypedBuffer(device, 1u, sizeof(GpuCounters),
                                                            MTLResourceStorageModeShared,
                                                            "counters", bufErr);
                    if (counterBuf == nil) {
                        markFailed(bufErr);
                        return;
                    }

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 3. Populate immutable camera & render parameters.
                    const glm::vec3 safeBgColor =
                        safeNonNegColor(config.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
                    const glm::vec3 safeFogColor =
                        safeNonNegColor(config.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});

                    GpuRenderParams params{};
                    params.width = config.width;
                    params.height = config.height;
                    params.spp = spp;
                    params.maxDepth = std::min(config.maxDepth, kHardMaxDepth);
                    params.samplePattern = samplePatternToU32(config.samplePattern);
                    params.filterType = filterToU32(config.reconstructionFilter);
                    params.filterRadius = filterRadius;

                    const bool adaptiveActive = (config.adaptiveSampling && spp > 1u);
                    params.adaptiveActive = adaptiveActive ? 1u : 0u;
                    params.minAdaptiveSamples =
                        adaptiveActive ? std::clamp(config.minAdaptiveSamples, 2u, spp) : spp;
                    params.adaptiveThreshold =
                        std::isfinite(config.adaptiveThreshold)
                            ? std::clamp(config.adaptiveThreshold, 1e-5f, 1.0f)
                            : 0.015f;
                    params.showSampleHeatmap = config.showSampleHeatmap ? 1u : 0u;

                    params.dofActive = dofActive ? 1u : 0u;
                    params.aperture = safeAperture;
                    params.focusDistance = std::isfinite(config.focusDistance)
                                               ? std::max(config.focusDistance, kMinFocusDistance)
                                               : 7.5f;

                    params.isPerspective = isPerspective ? 1u : 0u;
                    params.gridDim = gridX;
                    params.gridDimY = gridY;
                    params.useSkyGradient = config.useSkyGradient ? 1u : 0u;
                    params.enableShadows = config.enableShadows ? 1u : 0u;
                    params.enableReflections = config.enableReflections ? 1u : 0u;
                    params.enableRefractions = config.enableRefractions ? 1u : 0u;
                    params.enableFog =
                        (config.enableFog && std::isfinite(config.fogDensity) &&
                         config.fogDensity > 0.0f)
                            ? 1u
                            : 0u;
                    params.acesToneMap = config.acesToneMap ? 1u : 0u;
                    params.fogDensity = std::isfinite(config.fogDensity)
                                            ? std::max(config.fogDensity, 0.0f)
                                            : 0.0f;
                    params.ambientStrength = std::isfinite(config.ambientStrength)
                                                 ? std::max(config.ambientStrength, 0.0f)
                                                 : 0.0f;
                    params.exposure = (std::isfinite(config.exposure) && config.exposure > 0.0f)
                                          ? config.exposure
                                          : 1.0f;
                    params.objectCount = static_cast<uint32_t>(objCount);
                    params.lightCount = static_cast<uint32_t>(lightCount);
                    params.useBvh = effectiveUseBvh ? 1u : 0u;
                    params.hasTransmissiveObjects =
                        (config.enableRefractions && snapshot->hasTransmissiveObjects) ? 1u : 0u;
                    params.directResolve = needsFilterPass ? 0u : 1u;

                    params.environmentTexIndex =
                        (snapshot->environmentTexIndex >= 0 &&
                         static_cast<size_t>(snapshot->environmentTexIndex) < texCount &&
                         snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)] &&
                         snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)]
                             ->valid())
                            ? snapshot->environmentTexIndex
                            : -1;
                    params.environmentIntensity = std::isfinite(config.environmentIntensity)
                                                      ? std::max(config.environmentIntensity, 0.0f)
                                                      : 1.0f;
                    params.environmentRotationDeg = std::isfinite(config.environmentRotationDeg)
                                                        ? config.environmentRotationDeg
                                                        : 0.0f;
                    params.meshCount = static_cast<uint32_t>(meshCount);
                    params.textureCount = static_cast<uint32_t>(texCount);
                    params.bvhNodeCount = bvhNodeCount;

                    params.enableSoftShadows = config.enableSoftShadows ? 1u : 0u;
                    params.enableGlossyReflRefr = config.enableGlossyReflRefr ? 1u : 0u;
                    params.enableAmbientOcclusion = config.enableAmbientOcclusion ? 1u : 0u;
                    params.aoSamples = std::clamp(config.aoSamples, 1u, 16u);
                    params.aoRadius = std::isfinite(config.aoRadius)
                                          ? std::clamp(config.aoRadius, 0.05f, 50.0f)
                                          : 1.5f;
                    params.aoStrength = std::isfinite(config.aoStrength)
                                            ? std::clamp(config.aoStrength, 0.0f, 1.0f)
                                            : 0.65f;
                    params.enableVolumetricFog =
                        (params.enableFog != 0u && config.enableVolumetricFog &&
                         std::isfinite(config.fogScatterStrength) &&
                         config.fogScatterStrength > 0.0f)
                            ? 1u
                            : 0u;
                    params.fogSteps = std::clamp(config.fogSteps, 4u, 128u);
                    params.fogAnisotropy = std::isfinite(config.fogAnisotropy)
                                               ? std::clamp(config.fogAnisotropy, -0.9f, 0.9f)
                                               : 0.55f;
                    params.fogScatterStrength =
                        std::isfinite(config.fogScatterStrength)
                            ? std::clamp(config.fogScatterStrength, 0.0f, 10.0f)
                            : 1.0f;
                    params.useHwRt = useHwRt ? 1u : 0u;
                    params.hwInstanceCount = hwInstanceCount;

                    params.backgroundColor[0] = safeBgColor.r;
                    params.backgroundColor[1] = safeBgColor.g;
                    params.backgroundColor[2] = safeBgColor.b;
                    params.backgroundColor[3] = 0.0f;

                    params.fogColor[0] = safeFogColor.r;
                    params.fogColor[1] = safeFogColor.g;
                    params.fogColor[2] = safeFogColor.b;
                    params.fogColor[3] = 0.0f;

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
                    float orthoNearVal = 0.0f;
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
                        orthoNearVal = std::isfinite(snapshot->camera.orthoNear)
                                           ? snapshot->camera.orthoNear
                                           : -500.0f;
                        camTopLeft = snapshot->camera.position + camForward * orthoNearVal -
                                     halfW * camRight + halfH * camUp;
                        camStepU = (2.0f * halfW * invW) * camRight;
                        camStepV = (-2.0f * halfH * invH) * camUp;
                    }
                    params.orthoNear = orthoNearVal;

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

                    if (isCancelled()) {
                        markCancelled();
                        return;
                    }

                    // 4. All fallible GPU setup succeeded — now safely resize & clear destination
                    //    framebuffer before streaming rendered strips (C3-026).
                    framebuffer->resizeAndClear(config.width, config.height, safeBgColor,
                                                params.exposure, config.acesToneMap);

                    const auto setupDoneClock = std::chrono::steady_clock::now();
                    const double setupMs =
                        std::chrono::duration<double, std::milli>(setupDoneClock - startClock)
                            .count();
                    {
                        std::scoped_lock lock(m_progressMutex);
                        m_progress.tilesTotal = totalStrips;
                        m_progress.setupTimeMs = setupMs;
                    }

                    // 5. Pass 1: Trace horizontal strips on Metal GPU and stream results to
                    //    Framebuffer. Each strip runs inside its own @autoreleasepool (C3-006).
                    uint64_t totalRays = 0;
                    uint64_t totalSamples = 0;
                    uint64_t totalPixels = 0;
                    const MTLSize traceTgSize = chooseThreadgroupSize(rt.tracePipeline);
                    const MTLSize filterTgSize = chooseThreadgroupSize(rt.filterPipeline);

                    for (uint32_t stripIdx = 0; stripIdx < totalStrips; ++stripIdx) {
                        if (isCancelled()) {
                            break;
                        }

                        const uint32_t y0 = stripIdx * stripRows;
                        const uint32_t h = std::min(stripRows, config.height - y0);
                        params.stripY = y0;
                        params.stripHeight = h;

                        auto* counters = static_cast<GpuCounters*>(counterBuf.contents);
                        counters->stripRaysLo = 0u;
                        counters->stripRaysHi = 0u;
                        counters->stripSamplesLo = 0u;
                        counters->stripSamplesHi = 0u;

                        bool stripFailed = false;
                        std::string stripError;
                        @autoreleasepool {
                            MtlCommandBuffer cmd = [queue commandBuffer];
                            if (cmd == nil) {
                                stripFailed = true;
                                stripError = "Metal failed to create trace command buffer";
                            } else {
                                MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
                                if (enc == nil) {
                                    stripFailed = true;
                                    stripError =
                                        "Metal failed to create trace compute command encoder";
                                } else {
                                    [enc setComputePipelineState:rt.tracePipeline];
                                    [enc setBuffer:objBuf offset:0 atIndex:0];
                                    [enc setBuffer:lightBuf offset:0 atIndex:1];
                                    [enc setBuffer:bvhNodeBuf offset:0 atIndex:2];
                                    [enc setBuffer:bvhPrimBuf offset:0 atIndex:3];
                                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                                    [enc setBuffer:hdrAccumBuf offset:0 atIndex:5];
                                    [enc setBuffer:stripLinearBuf offset:0 atIndex:6];
                                    [enc setBuffer:stripRgbaBuf offset:0 atIndex:7];
                                    [enc setBuffer:counterBuf offset:0 atIndex:8];
                                    [enc setBuffer:meshDescBuf offset:0 atIndex:9];
                                    [enc setBuffer:meshVertBuf offset:0 atIndex:10];
                                    [enc setBuffer:meshIdxBuf offset:0 atIndex:11];
                                    [enc setBuffer:blasNodeBuf offset:0 atIndex:12];
                                    [enc setBuffer:blasPrimBuf offset:0 atIndex:13];
                                    [enc setBuffer:texDescBuf offset:0 atIndex:14];
                                    [enc setBuffer:texLdrBuf offset:0 atIndex:15];
                                    [enc setBuffer:texHdrBuf offset:0 atIndex:16];
                                    [enc setBuffer:progressiveCellsBuf offset:0 atIndex:17];
                                    if (rt.hwRtSupported) {
                                        if (@available(macOS 12.0, *)) {
                                            [enc setAccelerationStructure:activeTlas
                                                            atBufferIndex:18];
                                            [enc setBuffer:hwInstanceObjBuf
                                                    offset:0
                                                   atIndex:19];
                                            if (activeTlas != nil) {
                                                [enc useResource:activeTlas
                                                           usage:MTLResourceUsageRead];
                                            }
                                            if (!activeBlasResources.empty()) {
                                                [enc useResources:activeBlasResources.data()
                                                            count:static_cast<NSUInteger>(
                                                                      activeBlasResources.size())
                                                            usage:MTLResourceUsageRead];
                                            }
                                        }
                                    }

                                    const MTLSize gridSize = MTLSizeMake(config.width, h, 1u);
                                    [enc dispatchThreads:gridSize
                                        threadsPerThreadgroup:traceTgSize];
                                    [enc endEncoding];
                                    [cmd commit];
                                    [cmd waitUntilCompleted];

                                    if (cmd.status != MTLCommandBufferStatusCompleted) {
                                        stripFailed = true;
                                        stripError =
                                            "Metal GPU trace command buffer did not complete "
                                            "(status=" +
                                            std::to_string(
                                                static_cast<unsigned long>(cmd.status)) +
                                            ")";
                                        if (cmd.error != nil) {
                                            stripError += ": ";
                                            stripError += nsErrorToString(cmd.error);
                                        }
                                    }
                                }
                            }
                        }

                        if (stripFailed) {
                            markFailed(stripError);
                            return;
                        }

                        const size_t stripPixelCount =
                            static_cast<size_t>(config.width) * static_cast<size_t>(h);
                        framebuffer->writePreResolvedStrip(
                            y0, h,
                            std::span<const glm::vec3>(
                                static_cast<const glm::vec3*>(stripLinearBuf.contents),
                                stripPixelCount),
                            std::span<const uint8_t>(
                                static_cast<const uint8_t*>(stripRgbaBuf.contents),
                                stripPixelCount * 4u),
                            config.width);

                        const uint64_t stripRays64 =
                            static_cast<uint64_t>(counters->stripRaysLo) |
                            (static_cast<uint64_t>(counters->stripRaysHi) << 32u);
                        const uint64_t stripSamples64 =
                            static_cast<uint64_t>(counters->stripSamplesLo) |
                            (static_cast<uint64_t>(counters->stripSamplesHi) << 32u);
                        totalRays += stripRays64;
                        totalSamples += stripSamples64;
                        totalPixels += static_cast<uint64_t>(stripPixelCount);

                        const auto now = std::chrono::steady_clock::now();
                        std::scoped_lock lock(m_progressMutex);
                        m_progress.tilesCompleted = stripIdx + 1u;
                        m_progress.raysCast = totalRays;
                        m_progress.samplesEvaluated = totalSamples;
                        m_progress.pixelsCompleted = totalPixels;
                        m_progress.elapsedMs =
                            std::chrono::duration<double, std::milli>(now - startClock).count();
                    }

                    // 6. Pass 2 (Optional): Seam-free 2D reconstruction filter resolve on GPU.
                    if (needsFilterPass && !isCancelled()) {
                        {
                            std::scoped_lock lock(m_progressMutex);
                            m_progress.finalizing = true;
                        }

                        for (uint32_t stripIdx = 0; stripIdx < totalStrips; ++stripIdx) {
                            if (isCancelled()) {
                                break;
                            }
                            const uint32_t y0 = stripIdx * stripRows;
                            const uint32_t h = std::min(stripRows, config.height - y0);
                            params.stripY = y0;
                            params.stripHeight = h;

                            bool filterFailed = false;
                            std::string filterError;
                            @autoreleasepool {
                                MtlCommandBuffer cmd = [queue commandBuffer];
                                if (cmd == nil) {
                                    filterFailed = true;
                                    filterError = "Metal failed to create filter command buffer";
                                } else {
                                    MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
                                    if (enc == nil) {
                                        filterFailed = true;
                                        filterError =
                                            "Metal failed to create filter compute command encoder";
                                    } else {
                                        [enc setComputePipelineState:rt.filterPipeline];
                                        [enc setBuffer:hdrAccumBuf offset:0 atIndex:0];
                                        [enc setBytes:&params length:sizeof(params) atIndex:1];
                                        [enc setBuffer:stripLinearBuf offset:0 atIndex:2];
                                        [enc setBuffer:stripRgbaBuf offset:0 atIndex:3];

                                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1u);
                                        [enc dispatchThreads:gridSize
                                            threadsPerThreadgroup:filterTgSize];
                                        [enc endEncoding];
                                        [cmd commit];
                                        [cmd waitUntilCompleted];

                                        if (cmd.status != MTLCommandBufferStatusCompleted) {
                                            filterFailed = true;
                                            filterError =
                                                "Metal GPU filter resolve command buffer did not "
                                                "complete (status=" +
                                                std::to_string(
                                                    static_cast<unsigned long>(cmd.status)) +
                                                ")";
                                            if (cmd.error != nil) {
                                                filterError += ": ";
                                                filterError += nsErrorToString(cmd.error);
                                            }
                                        }
                                    }
                                }
                            }

                            if (filterFailed) {
                                markFailed(filterError);
                                return;
                            }

                            const size_t stripPixelCount =
                                static_cast<size_t>(config.width) * static_cast<size_t>(h);
                            framebuffer->writePreResolvedStrip(
                                y0, h,
                                std::span<const glm::vec3>(
                                    static_cast<const glm::vec3*>(stripLinearBuf.contents),
                                    stripPixelCount),
                                std::span<const uint8_t>(
                                    static_cast<const uint8_t*>(stripRgbaBuf.contents),
                                    stripPixelCount * 4u),
                                config.width);
                        }
                    }

                    const auto endClock = std::chrono::steady_clock::now();
                    const bool wasCancelled = isCancelled();
                    {
                        std::scoped_lock lock(m_progressMutex);
                        m_progress.state =
                            wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                        m_progress.finalizing = false;
                        m_progress.elapsedMs =
                            std::chrono::duration<double, std::milli>(endClock - startClock)
                                .count();
                    }
                }
            } catch (const std::exception& ex) {
                markFailed(std::string{"Metal render engine error: "} + ex.what());
            } catch (...) {
                markFailed("Metal render engine encountered an unknown error");
            }
        });
    } catch (const std::exception& ex) {
        std::string errMsg = std::string{"Failed to start Metal render thread: "} + ex.what();
        {
            std::scoped_lock lock(m_progressMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = errMsg;
            m_progress.finalizing = false;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(std::move(errMsg));
    } catch (...) {
        std::string errMsg = "Failed to start Metal render thread: unknown error";
        {
            std::scoped_lock lock(m_progressMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = errMsg;
            m_progress.finalizing = false;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(std::move(errMsg));
    }

    return core::Result<void>::ok();
}

void WhittedMetalEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void WhittedMetalEngine::wait() {
    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }
}

RenderProgress WhittedMetalEngine::progress() const {
    std::scoped_lock lock(m_progressMutex);
    RenderProgress out = m_progress;
    if (out.state == RenderState::Running) {
        const auto now = std::chrono::steady_clock::now();
        out.elapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
    }
    return out;
}

} // namespace rs::render::whitted_metal
