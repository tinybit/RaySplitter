#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/log.hpp"
#include "pathtracer_metal_shader_src.hpp"
#include "render/engines/pathtracer_metal/pathtracer_metal_engine.hpp"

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

namespace rs::render::pathtracer_metal {

namespace {

constexpr uint32_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 65536;
constexpr uint32_t kMinBounces = 1;
constexpr uint32_t kMaxBounces = 32;
constexpr uint32_t kMinRrDepth = 1;
constexpr uint32_t kMaxRrDepth = 16;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint64_t kMaxFramebufferBytes = 8ull * 1024ull * 1024ull * 1024ull;
// Keep each Metal command buffer well below macOS's ~2s GUI GPU watchdog even on complex meshes
// and ensure < 50 ms cooperative cancellation responsiveness.
constexpr uint64_t kMaxPixelsPerSingleStrip = 4ull * 1024ull * 1024ull;
constexpr uint64_t kTargetPathsPerDispatch = 8ull * 1024ull * 1024ull;

struct alignas(16) GpuPtObject {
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
    float albedoMetallic[4];
    float emissionRoughness[4];
    float pbrParams[4];     // x = transmission, y = ior, z = anisotropy, w = anisotropyRotRad
    float coatParams[4];    // x = clearcoat, y = clearcoatRoughness, z = normalStrength, w = emissiveStrength
    float volumeParams[4];  // rgb = volumeAttenuationColor, w = volumeAttenuationDistance
    int32_t meshAndTex0[4]; // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int32_t primAndTex1[4]; // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuPtObject) == 288, "GpuPtObject must match Metal layout (288 bytes)");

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
    uint32_t padHw;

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
static_assert(offsetof(GpuPtRenderParams, backgroundColor) == 176,
              "GpuPtRenderParams float4 block must start on a 16-byte boundary matching MSL");
static_assert(sizeof(GpuPtRenderParams) == 320,
              "GpuPtRenderParams must match Metal layout (320 bytes)");
static_assert(sizeof(GpuPtRenderParams) % 16 == 0, "GpuPtRenderParams must be 16-byte aligned");

struct GpuPtCounters {
    uint32_t passRays;
    uint32_t passSamples;
};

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

[[nodiscard]] float sanitizeFinite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

/// Builds a responsive progressive pass batch schedule summing to `totalSpp`:
/// - For small IPR/draft renders (`<= 4` SPP): executes all samples in 1 single GPU dispatch.
/// - For larger renders (`> 4` SPP): ramps `1, 1, 2, 4, 4, 8, 8, 16, ...` capped by per-dispatch
///   path budget so the frame visibly converges immediately with instant cancel responsiveness.
[[nodiscard]] std::vector<uint32_t> buildProgressiveSchedule(uint32_t totalSpp,
                                                             uint64_t pixelsPerStrip) {
    std::vector<uint32_t> schedule;
    if (totalSpp == 0u) {
        return schedule;
    }

    const uint64_t safePixels = std::max<uint64_t>(1ull, pixelsPerStrip);
    const uint32_t maxWatchdogBatch = static_cast<uint32_t>(
        std::clamp<uint64_t>(kTargetPathsPerDispatch / safePixels, 1ull, 8ull));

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

[[nodiscard]] uint64_t meshCacheKey(const scene::TriangleMesh& mesh) noexcept {
    if (mesh.id.valid()) {
        return mesh.id.value;
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&mesh)) ^ 0x9E3779B97F4A7C15ull;
}

struct CachedHwBlas {
    id<MTLAccelerationStructure> blas = nil;
    const scene::TriangleMesh* sourcePtr = nullptr;
    std::weak_ptr<const scene::TriangleMesh> sourceWeak;
};

/// Process-wide cached Metal device, command queue, compiled path-tracing compute pipeline,
/// and cached per-mesh hardware ray-tracing BLASes so subsequent renders and live IPR frames
/// incur zero shader-compilation or BLAS-rebuild overhead.
struct SharedPathTracerMetalRuntime {
    std::mutex mutex;
    bool initialized = false;
    bool hwRtSupported = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> passPipeline = nil;
    id<MTLAccelerationStructure> dummyBlas = nil;
    id<MTLAccelerationStructure> dummyTlas = nil;
    std::string initError;

    std::mutex blasCacheMutex;
    std::unordered_map<uint64_t, CachedHwBlas> hwBlasCache;

    static SharedPathTracerMetalRuntime& instance() {
        static SharedPathTracerMetalRuntime runtime;
        return runtime;
    }

    bool buildDummyAccelerationStructuresLocked() {
        if (@available(macOS 12.0, *)) {
            const std::array<glm::vec3, 3> dummyVerts = {
                glm::vec3{0.0f, 0.0f, 0.0f},
                glm::vec3{0.0f, 0.0f, 0.0f},
                glm::vec3{0.0f, 0.0f, 0.0f},
            };
            id<MTLBuffer> dummyVertBuf =
                [device newBufferWithBytes:dummyVerts.data()
                                    length:sizeof(dummyVerts)
                                   options:MTLResourceStorageModeShared];
            if (dummyVertBuf == nil) {
                return false;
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
                [device accelerationStructureSizesWithDescriptor:primDesc];
            if (blasSizes.accelerationStructureSize == 0u) {
                return false;
            }

            id<MTLAccelerationStructure> builtBlas =
                [device newAccelerationStructureWithSize:blasSizes.accelerationStructureSize];
            id<MTLBuffer> blasScratch =
                [device newBufferWithLength:std::max<NSUInteger>(256u,
                                                                 blasSizes.buildScratchBufferSize)
                                    options:MTLResourceStorageModePrivate];
            if (builtBlas == nil || blasScratch == nil) {
                return false;
            }

            id<MTLCommandBuffer> blasCmd = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> blasEnc =
                (blasCmd != nil) ? [blasCmd accelerationStructureCommandEncoder] : nil;
            if (blasEnc == nil) {
                return false;
            }
            [blasEnc buildAccelerationStructure:builtBlas
                                     descriptor:primDesc
                                  scratchBuffer:blasScratch
                            scratchBufferOffset:0u];
            [blasEnc endEncoding];
            [blasCmd commit];
            [blasCmd waitUntilCompleted];
            if (blasCmd.status == MTLCommandBufferStatusError) {
                return false;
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
                [device newBufferWithBytes:&instDesc
                                    length:sizeof(instDesc)
                                   options:MTLResourceStorageModeShared];
            if (instBuf == nil) {
                return false;
            }

            MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlasDesc.instancedAccelerationStructures = @[ builtBlas ];
            tlasDesc.instanceCount = 1u;
            tlasDesc.instanceDescriptorBuffer = instBuf;
            tlasDesc.instanceDescriptorBufferOffset = 0u;
            tlasDesc.usage = preferredAccelUsage();

            const MTLAccelerationStructureSizes tlasSizes =
                [device accelerationStructureSizesWithDescriptor:tlasDesc];
            if (tlasSizes.accelerationStructureSize == 0u) {
                return false;
            }

            id<MTLAccelerationStructure> builtTlas =
                [device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
            id<MTLBuffer> tlasScratch =
                [device newBufferWithLength:std::max<NSUInteger>(256u,
                                                                 tlasSizes.buildScratchBufferSize)
                                    options:MTLResourceStorageModePrivate];
            if (builtTlas == nil || tlasScratch == nil) {
                return false;
            }

            id<MTLCommandBuffer> tlasCmd = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> tlasEnc =
                (tlasCmd != nil) ? [tlasCmd accelerationStructureCommandEncoder] : nil;
            if (tlasEnc == nil) {
                return false;
            }
            [tlasEnc buildAccelerationStructure:builtTlas
                                     descriptor:tlasDesc
                                  scratchBuffer:tlasScratch
                            scratchBufferOffset:0u];
            [tlasEnc endEncoding];
            [tlasCmd commit];
            [tlasCmd waitUntilCompleted];
            if (tlasCmd.status == MTLCommandBufferStatusError) {
                return false;
            }

            dummyBlas = builtBlas;
            dummyTlas = builtTlas;
            return true;
        }
        return false;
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
                    const uint64_t key = meshCacheKey(*meshPtr);
                    const auto it = hwBlasCache.find(key);
                    if (it != hwBlasCache.end() && it->second.blas != nil &&
                        it->second.sourcePtr == meshPtr.get()) {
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
            };

            std::vector<PendingBlasBuild> pending;
            pending.reserve(missingIndices.size());
            NSUInteger maxScratchSize = 0u;

            for (const size_t meshIdx : missingIndices) {
                const auto& meshPtr = meshes[meshIdx];
                if (!meshPtr || meshPtr->empty()) {
                    return false;
                }
                const scene::TriangleMesh& mesh = *meshPtr;
                const uint32_t triCount = mesh.triangleCount();
                const size_t indexCount = static_cast<size_t>(triCount) * 3u;
                if (triCount == 0u || mesh.positions.empty() || mesh.indices.size() < indexCount) {
                    return false;
                }

                id<MTLBuffer> posBuf =
                    [device newBufferWithBytes:mesh.positions.data()
                                        length:mesh.positions.size() * sizeof(glm::vec3)
                                       options:MTLResourceStorageModeShared];
                id<MTLBuffer> idxBuf =
                    [device newBufferWithBytes:mesh.indices.data()
                                        length:indexCount * sizeof(uint32_t)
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
                id<MTLAccelerationStructure> blas =
                    [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                if (blas == nil) {
                    return false;
                }

                maxScratchSize = std::max<NSUInteger>(maxScratchSize, sizes.buildScratchBufferSize);
                PendingBlasBuild item{};
                item.meshIdx = meshIdx;
                item.posBuf = posBuf;
                item.idxBuf = idxBuf;
                item.primDesc = primDesc;
                item.blas = blas;
                pending.push_back(std::move(item));
            }

            id<MTLBuffer> scratchBuf =
                [device newBufferWithLength:std::max<NSUInteger>(256u, maxScratchSize)
                                    options:MTLResourceStorageModePrivate];
            if (scratchBuf == nil) {
                return false;
            }

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> accelEnc =
                (cmd != nil) ? [cmd accelerationStructureCommandEncoder] : nil;
            if (accelEnc == nil) {
                return false;
            }

            for (const PendingBlasBuild& item : pending) {
                [accelEnc buildAccelerationStructure:item.blas
                                          descriptor:item.primDesc
                                       scratchBuffer:scratchBuf
                                 scratchBufferOffset:0u];
            }
            [accelEnc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status == MTLCommandBufferStatusError) {
                return false;
            }

            {
                std::scoped_lock lock(blasCacheMutex);
                pruneExpiredBlasCacheLocked();
                for (const PendingBlasBuild& item : pending) {
                    const auto& meshPtr = meshes[item.meshIdx];
                    const uint64_t key = meshCacheKey(*meshPtr);
                    CachedHwBlas entry{};
                    entry.blas = item.blas;
                    entry.sourcePtr = meshPtr.get();
                    entry.sourceWeak = meshPtr;
                    hwBlasCache[key] = std::move(entry);
                    outMeshBlases[item.meshIdx] = item.blas;
                }
            }
            return true;
        }
        return false;
    }

    bool ensureInitialized(std::string& outError) {
        std::scoped_lock lock(mutex);
        if (initialized) {
            if (!initError.empty()) {
                outError = initError;
                return false;
            }
            return device != nil && queue != nil && passPipeline != nil;
        }

        initialized = true;
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                initError = "No Metal GPU device available on this system";
                outError = initError;
                return false;
            }

            queue = [device newCommandQueue];
            if (queue == nil) {
                initError = "Failed to create Metal command queue for Path Tracer";
                outError = initError;
                return false;
            }

            bool detectedHwRt = false;
            if (@available(macOS 12.0, *)) {
                detectedHwRt = ([device supportsRaytracing] == YES);
            }
            if (detectedHwRt && !buildDummyAccelerationStructuresLocked()) {
                core::logWarn(
                    "PathTracerMetal",
                    "Failed to build dummy Metal acceleration structures; falling back to software BVH");
                detectedHwRt = false;
                dummyBlas = nil;
                dummyTlas = nil;
            }
            hwRtSupported = detectedHwRt;

            NSError* error = nil;
            const std::string shaderSrc = pathtracerMetalShaderSource();
            NSString* source = [NSString stringWithUTF8String:shaderSrc.c_str()];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.preprocessorMacros = @{@"RS_METAL_HAS_HW_RT" : hwRtSupported ? @1 : @0};
            if (hwRtSupported) {
                if (@available(macOS 13.0, *)) {
                    opts.languageVersion = MTLLanguageVersion3_0;
                } else if (@available(macOS 12.0, *)) {
                    opts.languageVersion = MTLLanguageVersion2_4;
                }
            }
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }

            id<MTLLibrary> library = [device newLibraryWithSource:source
                                                          options:opts
                                                            error:&error];
            if (library == nil) {
                initError = std::string{"Failed to compile Metal path-tracing shader: "} +
                            (error != nil ? [[error localizedDescription] UTF8String] : "unknown");
                outError = initError;
                return false;
            }

            id<MTLFunction> passFn = [library newFunctionWithName:@"pathtracePassKernel"];
            if (passFn == nil) {
                initError = "Missing expected Metal path-tracing compute entry point";
                outError = initError;
                return false;
            }

            passPipeline = [device newComputePipelineStateWithFunction:passFn error:&error];
            if (passPipeline == nil) {
                initError = std::string{"Failed to create Metal path-tracing pipeline: "} +
                            (error != nil ? [[error localizedDescription] UTF8String] : "unknown");
                outError = initError;
                return false;
            }

            const std::string devName =
                (device.name != nil) ? std::string{[device.name UTF8String]}
                                     : std::string{"Unknown Metal GPU"};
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
            return std::string{[dev.name UTF8String]};
        }
    }
};

using MtlDevice = id<MTLDevice>;
using MtlCommandQueue = id<MTLCommandQueue>;
using MtlBuffer = id<MTLBuffer>;
using MtlCommandBuffer = id<MTLCommandBuffer>;
using MtlComputeCommandEncoder = id<MTLComputeCommandEncoder>;
using MtlAccelStruct = id<MTLAccelerationStructure>;
using MtlAccelCommandEncoder = id<MTLAccelerationStructureCommandEncoder>;
using MtlUnretainedResource = __unsafe_unretained id<MTLResource>;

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
    if (config.samplesPerPixel == 0u) {
        return core::Result<void>::err("Samples per pixel must be at least 1");
    }

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Account for Framebuffer (16 B/px) + GPU accumBuf (16 B/px) + staging output (up to 16 B/px)
    // + optional aux AOV & variance moment GPU buffers (40 B/px), Framebuffer AOVs/variance
    // (28 B/px), and strip staging (28 B/px) when denoise is enabled.
    const uint64_t stripPixelCap = std::min(pixelCount64, kMaxPixelsPerSingleStrip);
    const uint64_t auxBytes =
        config.enableDenoise ? (pixelCount64 * 68ull + stripPixelCap * 28ull) : 0ull;
    const uint64_t estimatedBytes = pixelCount64 * 32ull + stripPixelCap * 16ull + auxBytes;
    if (estimatedBytes > kMaxFramebufferBytes) {
        return core::Result<void>::err(
            "Requested resolution exceeds safe 8 GiB unified GPU/CPU memory budget");
    }

    if (m_running.exchange(true, std::memory_order_acq_rel)) {
        return core::Result<void>::err("A Metal path-tracer render is already in progress");
    }

    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }

    std::string runtimeErr;
    if (!SharedPathTracerMetalRuntime::instance().ensureInitialized(runtimeErr)) {
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(runtimeErr);
    }

    m_cancelRequested.store(false, std::memory_order_release);
    m_passesCompleted.store(0u, std::memory_order_release);
    m_raysCast.store(0ull, std::memory_order_release);
    m_samplesEvaluated.store(0ull, std::memory_order_release);
    m_pixelsCompleted.store(0ull, std::memory_order_release);

    {
        std::scoped_lock lock(m_stateMutex);
        m_progress = RenderProgress{};
        m_progress.state = RenderState::Running;
    }

    m_workerThread = std::thread([this, snapshot = std::move(snapshot), config,
                                  framebuffer = &targetFramebuffer]() {
        const auto startClock = std::chrono::steady_clock::now();

        auto markFailed = [&](const std::string& msg) {
            const auto now = std::chrono::steady_clock::now();
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = msg;
            m_progress.elapsedMs =
                std::chrono::duration<double, std::milli>(now - startClock).count();
            m_progress.finalizing = false;
        };

        try {
            @autoreleasepool {
                auto& rt = SharedPathTracerMetalRuntime::instance();
                MtlDevice device = rt.device;
                MtlCommandQueue queue = rt.queue;

                const float safeExposure =
                    (std::isfinite(config.exposure) && config.exposure > 0.0f) ? config.exposure
                                                                              : 1.0f;

                // 1. Resize & clear destination framebuffer cleanly.
                framebuffer->resizeAndClear(config.width, config.height, config.backgroundColor,
                                            safeExposure, config.acesToneMap);
                framebuffer->clearAuxBuffers();

                // 2a. Pack SceneSnapshot objects into Metal shared unified memory.
                const size_t objCount = snapshot->objects.size();
                const size_t allocObjs = std::max<size_t>(1u, objCount);
                MtlBuffer objBuf =
                    [device newBufferWithLength:allocObjs * sizeof(GpuPtObject)
                                        options:MTLResourceStorageModeShared];
                if (objBuf == nil) {
                    markFailed("Metal failed to allocate path-tracer object buffer");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                auto* gpuObjs = static_cast<GpuPtObject*>(objBuf.contents);
                if (objCount == 0u) {
                    std::memset(gpuObjs, 0, sizeof(GpuPtObject));
                }
                for (size_t i = 0; i < objCount; ++i) {
                    const CompiledObject& src = snapshot->objects[i];
                    GpuPtObject& dst = gpuObjs[i];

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

                    dst.albedoMetallic[0] = std::max(sanitizeFinite(src.material.albedo.r, 0.0f), 0.0f);
                    dst.albedoMetallic[1] = std::max(sanitizeFinite(src.material.albedo.g, 0.0f), 0.0f);
                    dst.albedoMetallic[2] = std::max(sanitizeFinite(src.material.albedo.b, 0.0f), 0.0f);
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
                        std::clamp(sanitizeFinite(src.material.anisotropy, 0.0f), 0.0f, 1.0f);
                    dst.pbrParams[3] =
                        sanitizeFinite(src.material.anisotropyRotationDeg, 0.0f) * core::kDegToRad;

                    dst.coatParams[0] =
                        std::clamp(sanitizeFinite(src.material.clearcoat, 0.0f), 0.0f, 1.0f);
                    dst.coatParams[1] = std::clamp(
                        sanitizeFinite(src.material.clearcoatRoughness, 0.05f), 0.01f, 1.0f);
                    dst.coatParams[2] =
                        std::clamp(sanitizeFinite(src.material.normalStrength, 1.0f), 0.0f, 4.0f);
                    dst.coatParams[3] =
                        std::max(sanitizeFinite(src.material.emissiveStrength, 1.0f), 0.0f);

                    dst.volumeParams[0] = std::clamp(
                        sanitizeFinite(src.material.volumeAttenuationColor.r, 1.0f), 1e-4f, 1.0f);
                    dst.volumeParams[1] = std::clamp(
                        sanitizeFinite(src.material.volumeAttenuationColor.g, 1.0f), 1e-4f, 1.0f);
                    dst.volumeParams[2] = std::clamp(
                        sanitizeFinite(src.material.volumeAttenuationColor.b, 1.0f), 1e-4f, 1.0f);
                    const float volDist =
                        sanitizeFinite(src.material.volumeAttenuationDistance, 0.0f);
                    dst.volumeParams[3] = (volDist > 0.0f) ? volDist : 0.0f;

                    dst.meshAndTex0[0] = src.meshIndex;
                    dst.meshAndTex0[1] = src.albedoTexIndex;
                    dst.meshAndTex0[2] = src.normalTexIndex;
                    dst.meshAndTex0[3] = src.metallicRoughnessTexIndex;

                    dst.primAndTex1[0] = src.emissiveTexIndex;
                    dst.primAndTex1[1] = static_cast<int32_t>(primitiveTypeToU32(src.primitive));
                    dst.primAndTex1[2] = 0;
                    dst.primAndTex1[3] = 0;
                }

                // 2b. Pack Lights (Point, Directional, Rectangular Area).
                const size_t lightCount = snapshot->compiledLights.size();
                const size_t allocLights = std::max<size_t>(1u, lightCount);
                MtlBuffer lightBuf =
                    [device newBufferWithLength:allocLights * sizeof(GpuPtLight)
                                        options:MTLResourceStorageModeShared];
                if (lightBuf == nil) {
                    markFailed("Metal failed to allocate path-tracer light buffer");
                    m_running.store(false, std::memory_order_release);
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

                    dst.radianceAndFlags[0] = std::max(sanitizeFinite(src.radiance.r, 0.0f), 0.0f);
                    dst.radianceAndFlags[1] = std::max(sanitizeFinite(src.radiance.g, 0.0f), 0.0f);
                    dst.radianceAndFlags[2] = std::max(sanitizeFinite(src.radiance.b, 0.0f), 0.0f);
                    dst.radianceAndFlags[3] = src.doubleSided ? 1.0f : 0.0f;
                }

                // 2c. Hardware Ray Tracing BLAS Cache + Per-Render TLAS (macOS 12+ Apple Silicon).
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
                        if (src.meshIndex < 0 || static_cast<size_t>(src.meshIndex) >= meshCount) {
                            allMeshRefsValid = false;
                            break;
                        }
                        const auto& meshPtr = snapshot->meshes[static_cast<size_t>(src.meshIndex)];
                        if (!meshPtr || meshPtr->empty()) {
                            allMeshRefsValid = false;
                            break;
                        }
                        meshReferenced[static_cast<size_t>(src.meshIndex)] = true;
                        meshObjectIndices.push_back(static_cast<uint32_t>(i));
                    }

                    if (!config.useBvh || meshObjectIndices.empty() || !allMeshRefsValid) {
                        // Prune expired BLAS entries even on pure-analytic scenes so deleted models
                        // free GPU memory immediately.
                        rt.pruneExpiredBlasCache();
                    } else {
                        if (@available(macOS 12.0, *)) {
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
                                MtlBuffer instDescBuf = [device
                                    newBufferWithLength:
                                        instCount *
                                        sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                options:MTLResourceStorageModeShared];
                                MtlBuffer instObjBuf =
                                    [device newBufferWithLength:instCount * sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];

                                if (instDescBuf != nil && instObjBuf != nil &&
                                    !sceneBlasHolders.empty()) {
                                    auto* instDescs =
                                        static_cast<MTLAccelerationStructureInstanceDescriptor*>(
                                            instDescBuf.contents);
                                    auto* instToObj = static_cast<uint32_t*>(instObjBuf.contents);
                                    for (size_t instIdx = 0; instIdx < instCount; ++instIdx) {
                                        const uint32_t objIdx = meshObjectIndices[instIdx];
                                        const CompiledObject& src = snapshot->objects[objIdx];
                                        MTLAccelerationStructureInstanceDescriptor& d =
                                            instDescs[instIdx];
                                        d = MTLAccelerationStructureInstanceDescriptor{};
                                        for (int col = 0; col < 4; ++col) {
                                            d.transformationMatrix.columns[col] =
                                                MTLPackedFloat3Make(src.modelMatrix[col][0],
                                                                    src.modelMatrix[col][1],
                                                                    src.modelMatrix[col][2]);
                                        }
                                        d.options =
                                            MTLAccelerationStructureInstanceOptionOpaque |
                                            MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                                        d.mask = 0xFFu;
                                        d.intersectionFunctionTableOffset = 0u;
                                        d.accelerationStructureIndex = static_cast<uint32_t>(
                                            meshToBlasIdx[static_cast<size_t>(src.meshIndex)]);
                                        instToObj[instIdx] = objIdx;
                                    }

                                    MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                                        [MTLInstanceAccelerationStructureDescriptor descriptor];
                                    tlasDesc.instancedAccelerationStructures = uniqueBlases;
                                    tlasDesc.instanceCount = static_cast<NSUInteger>(instCount);
                                    tlasDesc.instanceDescriptorBuffer = instDescBuf;
                                    tlasDesc.instanceDescriptorBufferOffset = 0u;
                                    tlasDesc.usage = preferredAccelUsage();

                                    const MTLAccelerationStructureSizes tlasSizes =
                                        [device accelerationStructureSizesWithDescriptor:tlasDesc];
                                    MtlAccelStruct builtTlas =
                                        (tlasSizes.accelerationStructureSize > 0u)
                                            ? [device
                                                  newAccelerationStructureWithSize:
                                                      tlasSizes.accelerationStructureSize]
                                            : nil;
                                    MtlBuffer tlasScratch =
                                        [device newBufferWithLength:
                                                    std::max<NSUInteger>(
                                                        256u, tlasSizes.buildScratchBufferSize)
                                                            options:MTLResourceStorageModePrivate];

                                    if (builtTlas != nil && tlasScratch != nil) {
                                        MtlCommandBuffer tlasCmd = [queue commandBuffer];
                                        MtlAccelCommandEncoder tlasEnc =
                                            (tlasCmd != nil)
                                                ? [tlasCmd accelerationStructureCommandEncoder]
                                                : nil;
                                        if (tlasEnc != nil) {
                                            [tlasEnc buildAccelerationStructure:builtTlas
                                                                     descriptor:tlasDesc
                                                                  scratchBuffer:tlasScratch
                                                            scratchBufferOffset:0u];
                                            [tlasEnc endEncoding];
                                            [tlasCmd commit];
                                            [tlasCmd waitUntilCompleted];
                                            if (tlasCmd.status != MTLCommandBufferStatusError) {
                                                useHwRt = true;
                                                hwInstanceCount =
                                                    static_cast<uint32_t>(instCount);
                                                activeTlas = builtTlas;
                                                activeBlasHolders = std::move(sceneBlasHolders);
                                                hwInstanceObjBuf = instObjBuf;
                                            }
                                        }
                                    }
                                }
                            }
                            if (!useHwRt) {
                                core::logWarn("PathTracerMetal",
                                              "Hardware TLAS/BLAS build failed for scene; falling "
                                              "back to software Metal BVH");
                            }
                        }
                    }

                    if (hwInstanceObjBuf == nil) {
                        hwInstanceObjBuf =
                            [device newBufferWithLength:sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
                        if (hwInstanceObjBuf == nil) {
                            markFailed("Metal failed to allocate HW RT instance mapping buffer");
                            m_running.store(false, std::memory_order_release);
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

                // 2d. Pack TLAS BVH buffers (Hybrid Analytic-only BVH when HW RT is active;
                // full scene BVH otherwise).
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
                    effectiveUseBvh =
                        config.useBvh && !snapshot->bvh.empty() && objCount >= kMinObjectsForBvh;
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

                MtlBuffer bvhNodeBuf =
                    [device newBufferWithLength:allocBvhNodes * sizeof(GpuBvhNode)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer bvhPrimBuf =
                    [device newBufferWithLength:allocBvhPrims * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
                if (bvhNodeBuf == nil || bvhPrimBuf == nil) {
                    markFailed("Metal failed to allocate TLAS BVH buffers");
                    m_running.store(false, std::memory_order_release);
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

                // 2e. Pack flat Mesh & optional software per-mesh BLAS buffers (>= 1 dummy element).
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

                const size_t kMaxU32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
                if (meshCount > kMaxU32 || totalMeshVerts > kMaxU32 ||
                    totalMeshIndices > kMaxU32 || totalBlasNodes > kMaxU32 ||
                    totalBlasPrims > kMaxU32) {
                    markFailed("Scene mesh data exceeds 32-bit Metal GPU buffer indexing limits");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                const size_t allocMeshDescs = std::max<size_t>(1u, meshCount);
                const size_t allocMeshVerts = std::max<size_t>(1u, totalMeshVerts);
                const size_t allocMeshIndices = std::max<size_t>(1u, totalMeshIndices);
                const size_t allocBlasNodes = std::max<size_t>(1u, totalBlasNodes);
                const size_t allocBlasPrims = std::max<size_t>(1u, totalBlasPrims);

                MtlBuffer meshDescBuf =
                    [device newBufferWithLength:allocMeshDescs * sizeof(GpuMeshDesc)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer meshVertBuf =
                    [device newBufferWithLength:allocMeshVerts * sizeof(GpuMeshVertex)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer meshIdxBuf =
                    [device newBufferWithLength:allocMeshIndices * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer blasNodeBuf =
                    [device newBufferWithLength:allocBlasNodes * sizeof(GpuBvhNode)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer blasPrimBuf =
                    [device newBufferWithLength:allocBlasPrims * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
                if (meshDescBuf == nil || meshVertBuf == nil || meshIdxBuf == nil ||
                    blasNodeBuf == nil || blasPrimBuf == nil) {
                    markFailed("Metal failed to allocate mesh/BLAS buffers");
                    m_running.store(false, std::memory_order_release);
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

                // 2e. Pack flat Texture buffers (LDR RGBA8 + HDR float4, >= 1 dummy element).
                const size_t texCount = snapshot->textures.size();
                size_t totalLdrPixels = 0;
                size_t totalHdrPixels = 0;
                for (const auto& texPtr : snapshot->textures) {
                    if (!texPtr || !texPtr->valid()) {
                        continue;
                    }
                    const size_t pxCount =
                        static_cast<size_t>(texPtr->width) * static_cast<size_t>(texPtr->height);
                    if (texPtr->isHdr()) {
                        totalHdrPixels += pxCount;
                    } else {
                        totalLdrPixels += pxCount;
                    }
                }

                if (texCount > kMaxU32 || totalLdrPixels > kMaxU32 || totalHdrPixels > kMaxU32) {
                    markFailed("Scene texture data exceeds 32-bit Metal GPU buffer indexing limits");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                const size_t allocTexDescs = std::max<size_t>(1u, texCount);
                const size_t allocLdrPixels = std::max<size_t>(1u, totalLdrPixels);
                const size_t allocHdrPixels = std::max<size_t>(1u, totalHdrPixels);

                MtlBuffer texDescBuf =
                    [device newBufferWithLength:allocTexDescs * sizeof(GpuTextureDesc)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer texLdrBuf =
                    [device newBufferWithLength:allocLdrPixels * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer texHdrBuf =
                    [device newBufferWithLength:allocHdrPixels * sizeof(GpuHdrPixel)
                                        options:MTLResourceStorageModeShared];
                if (texDescBuf == nil || texLdrBuf == nil || texHdrBuf == nil) {
                    markFailed("Metal failed to allocate texture buffers");
                    m_running.store(false, std::memory_order_release);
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

                // 2f. Pack HDRI 2D CDF Importance Table buffers (>= 1 dummy float each).
                const int32_t validEnvTexIndex =
                    (snapshot->environmentTexIndex >= 0 &&
                     static_cast<size_t>(snapshot->environmentTexIndex) < texCount &&
                     snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)] &&
                     snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)]
                         ->valid())
                        ? snapshot->environmentTexIndex
                        : -1;
                const bool hdriCdfValid =
                    (validEnvTexIndex >= 0 && snapshot->hdriImportance.valid());

                const size_t allocMarginal =
                    hdriCdfValid ? std::max<size_t>(1u, snapshot->hdriImportance.marginalCdf.size())
                                 : 1u;
                const size_t allocCond =
                    hdriCdfValid
                        ? std::max<size_t>(1u, snapshot->hdriImportance.conditionalCdf.size())
                        : 1u;
                const size_t allocPdf =
                    hdriCdfValid ? std::max<size_t>(1u, snapshot->hdriImportance.pixelPdf.size())
                                 : 1u;

                MtlBuffer hdriMarginalBuf =
                    [device newBufferWithLength:allocMarginal * sizeof(float)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer hdriCondBuf =
                    [device newBufferWithLength:allocCond * sizeof(float)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer hdriPdfBuf =
                    [device newBufferWithLength:allocPdf * sizeof(float)
                                        options:MTLResourceStorageModeShared];
                if (hdriMarginalBuf == nil || hdriCondBuf == nil || hdriPdfBuf == nil) {
                    markFailed("Metal failed to allocate HDRI importance CDF buffers");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                if (hdriCdfValid) {
                    std::memcpy(hdriMarginalBuf.contents,
                                snapshot->hdriImportance.marginalCdf.data(),
                                snapshot->hdriImportance.marginalCdf.size() * sizeof(float));
                    std::memcpy(hdriCondBuf.contents,
                                snapshot->hdriImportance.conditionalCdf.data(),
                                snapshot->hdriImportance.conditionalCdf.size() * sizeof(float));
                    std::memcpy(hdriPdfBuf.contents, snapshot->hdriImportance.pixelPdf.data(),
                                snapshot->hdriImportance.pixelPdf.size() * sizeof(float));
                } else {
                    std::memset(hdriMarginalBuf.contents, 0, sizeof(float));
                    std::memset(hdriCondBuf.contents, 0, sizeof(float));
                    std::memset(hdriPdfBuf.contents, 0, sizeof(float));
                }

                // 3. Allocate persistent GPU accumulation buffer + staging linear/RGBA8 outputs.
                const size_t fullPixels =
                    static_cast<size_t>(config.width) * static_cast<size_t>(config.height);
                const uint32_t stripRows =
                    (static_cast<uint64_t>(fullPixels) <= kMaxPixelsPerSingleStrip)
                        ? config.height
                        : static_cast<uint32_t>(std::clamp<uint64_t>(
                              kMaxPixelsPerSingleStrip / std::max<uint32_t>(1u, config.width),
                              64ull, static_cast<uint64_t>(config.height)));
                const uint32_t stripsPerPass = (config.height + stripRows - 1u) / stripRows;
                const size_t maxStripPixels =
                    static_cast<size_t>(config.width) * static_cast<size_t>(stripRows);

                const bool enableAuxAov = config.enableDenoise;
                const size_t allocAuxPixels = enableAuxAov ? fullPixels : 1u;
                const size_t allocMomentBytes =
                    enableAuxAov ? std::max<size_t>(16u, fullPixels * 2u * sizeof(float)) : 16u;

                MtlBuffer accumBuf =
                    [device newBufferWithLength:fullPixels * 4u * sizeof(float)
                                        options:MTLResourceStorageModePrivate];
                MtlBuffer linearOutBuf =
                    [device newBufferWithLength:maxStripPixels * sizeof(glm::vec3)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer rgba8OutBuf =
                    [device newBufferWithLength:maxStripPixels * 4u
                                        options:MTLResourceStorageModeShared];
                MtlBuffer counterBuf =
                    [device newBufferWithLength:sizeof(GpuPtCounters)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer auxAlbedoAccumBuf =
                    [device newBufferWithLength:allocAuxPixels * 4u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer auxNormalAccumBuf =
                    [device newBufferWithLength:allocAuxPixels * 4u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer auxMomentBuf =
                    [device newBufferWithLength:allocMomentBytes
                                        options:MTLResourceStorageModeShared];
                if (accumBuf == nil || linearOutBuf == nil || rgba8OutBuf == nil ||
                    counterBuf == nil || auxAlbedoAccumBuf == nil || auxNormalAccumBuf == nil ||
                    auxMomentBuf == nil) {
                    markFailed("Metal failed to allocate path-tracer framebuffer/output buffers");
                    m_running.store(false, std::memory_order_release);
                    return;
                }
                if (!enableAuxAov) {
                    std::memset(auxAlbedoAccumBuf.contents, 0, 4u * sizeof(float));
                    std::memset(auxNormalAccumBuf.contents, 0, 4u * sizeof(float));
                    std::memset(auxMomentBuf.contents, 0, 16u);
                }

                // 4. Populate immutable camera & path-tracing render parameters.
                const uint32_t totalSpp =
                    std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
                const auto schedule =
                    buildProgressiveSchedule(totalSpp, static_cast<uint64_t>(maxStripPixels));

                GpuPtRenderParams params{};
                params.width = config.width;
                params.height = config.height;
                params.stripY = 0u;
                params.stripHeight = config.height;
                params.sampleOffset = 0u;
                params.samplesPerPass = 1u;
                params.totalSpp = totalSpp;
                params.maxBounces =
                    std::clamp(config.pathTracerBounces, kMinBounces, kMaxBounces);
                params.russianRouletteDepth =
                    std::clamp(config.russianRouletteDepth, kMinRrDepth, kMaxRrDepth);
                params.fireflyClamp = (std::isfinite(config.fireflyClamp) &&
                                       config.fireflyClamp > 0.0f)
                                          ? config.fireflyClamp
                                          : 0.0f;
                params.enableNee = config.enableNextEventEstimation ? 1u : 0u;
                params.enableHdriImportance = config.enableHdriImportanceSampling ? 1u : 0u;
                params.samplePattern = samplePatternToU32(config.samplePattern);
                params.gridDim = std::max(
                    1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(totalSpp)))));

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
                params.enableFog =
                    (config.enableFog && std::isfinite(config.fogDensity) && config.fogDensity > 0.0f)
                        ? 1u
                        : 0u;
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
                params.padHw = 0u;

                params.backgroundColor[0] = config.backgroundColor.r;
                params.backgroundColor[1] = config.backgroundColor.g;
                params.backgroundColor[2] = config.backgroundColor.b;
                params.backgroundColor[3] = 0.0f;

                params.fogColor[0] = config.fogColor.r;
                params.fogColor[1] = config.fogColor.g;
                params.fogColor[2] = config.fogColor.b;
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
                if (isPerspective) {
                    const float fovDeg = std::isfinite(snapshot->camera.fovYDeg)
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
                    const float orthoNear = std::isfinite(snapshot->camera.orthoNear)
                                                ? snapshot->camera.orthoNear
                                                : -500.0f;
                    camTopLeft = snapshot->camera.position + camForward * orthoNear -
                                 halfW * camRight + halfH * camUp;
                    camStepU = (2.0f * halfW * invW) * camRight;
                    camStepV = (-2.0f * halfH * invH) * camUp;
                }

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

                const auto setupDoneClock = std::chrono::steady_clock::now();
                const double setupMs =
                    std::chrono::duration<double, std::milli>(setupDoneClock - startClock).count();
                {
                    std::scoped_lock lock(m_stateMutex);
                    m_progress.tilesTotal = totalSpp;
                    m_progress.setupTimeMs = setupMs;
                }

                // 5. Progressive Monte Carlo Passes (accumulate on GPU + stream resolved frames).
                uint64_t totalRays = 0ull;
                uint64_t totalSamples = 0ull;
                uint32_t sampleCursor = 0u;
                const MTLSize tgSize = MTLSizeMake(16, 16, 1);

                for (size_t passIdx = 0; passIdx < schedule.size(); ++passIdx) {
                    if (m_cancelRequested.load(std::memory_order_acquire)) {
                        break;
                    }

                    const uint32_t batchSpp = schedule[passIdx];
                    params.sampleOffset = sampleCursor;
                    params.samplesPerPass = batchSpp;

                    for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            break;
                        }

                        const uint32_t y0 = stripIdx * stripRows;
                        const uint32_t h = std::min(stripRows, config.height - y0);
                        params.stripY = y0;
                        params.stripHeight = h;

                        auto* counters = static_cast<GpuPtCounters*>(counterBuf.contents);
                        counters->passRays = 0u;
                        counters->passSamples = 0u;

                        MtlCommandBuffer cmd = [queue commandBuffer];
                        MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:rt.passPipeline];
                        [enc setBuffer:objBuf offset:0 atIndex:0];
                        [enc setBuffer:lightBuf offset:0 atIndex:1];
                        [enc setBuffer:bvhNodeBuf offset:0 atIndex:2];
                        [enc setBuffer:bvhPrimBuf offset:0 atIndex:3];
                        [enc setBytes:&params length:sizeof(params) atIndex:4];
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
                        [enc setBuffer:hdriMarginalBuf offset:0 atIndex:17];
                        [enc setBuffer:hdriCondBuf offset:0 atIndex:18];
                        [enc setBuffer:hdriPdfBuf offset:0 atIndex:19];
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

                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1);
                        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];

                        if (cmd.status == MTLCommandBufferStatusError) {
                            std::string errMsg = "Metal GPU path-tracer command buffer failed";
                            if (cmd.error != nil) {
                                errMsg += ": ";
                                errMsg += [[cmd.error localizedDescription] UTF8String];
                            }
                            markFailed(errMsg);
                            m_running.store(false, std::memory_order_release);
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
                                stripPixelCount * 4u));

                        totalRays += static_cast<uint64_t>(counters->passRays);
                        totalSamples += static_cast<uint64_t>(counters->passSamples);
                    }

                    if (m_cancelRequested.load(std::memory_order_acquire)) {
                        break;
                    }

                    sampleCursor += batchSpp;
                    m_passesCompleted.store(static_cast<uint32_t>(passIdx + 1u),
                                            std::memory_order_release);
                    m_raysCast.store(totalRays, std::memory_order_release);
                    m_samplesEvaluated.store(totalSamples, std::memory_order_release);
                    m_pixelsCompleted.store(static_cast<uint64_t>(fullPixels),
                                            std::memory_order_release);

                    const auto now = std::chrono::steady_clock::now();
                    std::scoped_lock lock(m_stateMutex);
                    m_progress.tilesCompleted = sampleCursor;
                    m_progress.raysCast = totalRays;
                    m_progress.samplesEvaluated = totalSamples;
                    m_progress.pixelsCompleted = static_cast<uint64_t>(fullPixels);
                    m_progress.elapsedMs =
                        std::chrono::duration<double, std::milli>(now - startClock).count();
                }

                // 6. Optional aux AOV + perceptual luminance variance resolve + joint-bilateral HDR
                // denoise after all passes complete cleanly.
                const bool wasCancelled = m_cancelRequested.load(std::memory_order_acquire);
                if (!wasCancelled && config.enableDenoise) {
                    {
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.finalizing = true;
                    }
                    if (enableAuxAov) {
                        const auto* albSrc = static_cast<const float*>(auxAlbedoAccumBuf.contents);
                        const auto* nrmSrc = static_cast<const float*>(auxNormalAccumBuf.contents);
                        const auto* momSrc = static_cast<const float*>(auxMomentBuf.contents);
                        std::vector<glm::vec3> albedoStrip;
                        std::vector<glm::vec3> normalStrip;
                        std::vector<float> varianceStrip;
                        albedoStrip.reserve(maxStripPixels);
                        normalStrip.reserve(maxStripPixels);
                        varianceStrip.reserve(maxStripPixels);

                        for (uint32_t stripIdx = 0u; stripIdx < stripsPerPass; ++stripIdx) {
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

                                // `auxAlbedoAccumBuf.w` holds the shared valid AOV sample count for
                                // both albedo and normal; `auxNormalAccumBuf.w` carries the exact
                                // finite-radiance sample count matching `auxMomentBuf`.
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

                                const float sampleCnt = nrmSrc[srcOff + 3u];
                                float vMean = -1.0f;
                                if (sampleCnt >= 1.5f && std::isfinite(sampleCnt)) {
                                    const float sumY = momSrc[momOff + 0u];
                                    const float sumY2 = momSrc[momOff + 1u];
                                    if (std::isfinite(sumY) && std::isfinite(sumY2)) {
                                        const double invCnt = 1.0 / static_cast<double>(sampleCnt);
                                        const double meanY = static_cast<double>(sumY) * invCnt;
                                        const double meanY2 = static_cast<double>(sumY2) * invCnt;
                                        const double varMean =
                                            std::max(0.0, meanY2 - meanY * meanY) * invCnt;
                                        if (std::isfinite(varMean)) {
                                            vMean = static_cast<float>(varMean);
                                        }
                                    }
                                }
                                varianceStrip[i] = vMean;
                            }

                            framebuffer->writeAuxStrip(y0, h, albedoStrip, normalStrip,
                                                       varianceStrip);
                        }
                    }
                    // Release GPU accumulation buffers before denoising so peak unified RAM stays
                    // minimal on high-resolution renders.
                    accumBuf = nil;
                    auxAlbedoAccumBuf = nil;
                    auxNormalAccumBuf = nil;
                    auxMomentBuf = nil;
                    framebuffer->applyEdgePreservingDenoise(safeExposure, config.acesToneMap,
                                                            config.denoisePasses,
                                                            config.denoiseStrength);
                }

                const auto endClock = std::chrono::steady_clock::now();
                {
                    std::scoped_lock lock(m_stateMutex);
                    m_progress.state =
                        wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                    m_progress.finalizing = false;
                    m_progress.elapsedMs =
                        std::chrono::duration<double, std::milli>(endClock - startClock).count();
                }
            }
        } catch (const std::exception& ex) {
            markFailed(std::string{"Metal path-tracer engine error: "} + ex.what());
        } catch (...) {
            markFailed("Metal path-tracer engine encountered an unknown error");
        }

        m_running.store(false, std::memory_order_release);
    });

    return core::Result<void>::ok();
}

void PathTracerMetalEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void PathTracerMetalEngine::wait() {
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
    return copy;
}

} // namespace rs::render::pathtracer_metal
