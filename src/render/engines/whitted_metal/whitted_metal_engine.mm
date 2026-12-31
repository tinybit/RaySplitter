#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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
#include <mutex>
#include <string>
#include <vector>

namespace rs::render::whitted_metal {

namespace {

constexpr uint32_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 1024;
constexpr uint32_t kHardMaxDepth = 16; // Matches GPU iterative work stack depth cleanly
constexpr float kMinFilterRadius = 0.5f;
constexpr float kMinMitchellRadius = 1.0f;
constexpr float kMaxFilterRadius = 3.0f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint64_t kMaxFramebufferBytes = 8ull * 1024ull * 1024ull * 1024ull;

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
    float matParams[4];    // x = metallic, y = ior, z = roughness, w = normalStrength
    int32_t meshAndTex0[4]; // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int32_t primAndTex1[4]; // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuObject) == 272, "GpuObject must match Metal layout (272 bytes)");

struct alignas(16) GpuLight {
    float posOrDir[4];
    float radiance[4];
};
static_assert(sizeof(GpuLight) == 32, "GpuLight must match Metal layout (32 bytes)");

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
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;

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
static_assert(offsetof(GpuRenderParams, backgroundColor) == 160,
              "GpuRenderParams float4 block must start on a 16-byte boundary matching MSL");
static_assert(sizeof(GpuRenderParams) == 304,
              "GpuRenderParams must match Metal layout (304 bytes)");
static_assert(sizeof(GpuRenderParams) % 16 == 0, "GpuRenderParams must be 16-byte aligned");

struct GpuCounters {
    uint32_t stripRays;
    uint32_t stripSamples;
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

/// Process-wide cached Metal device, command queue, and compiled compute pipelines so subsequent
/// renders incur zero shader-compilation overhead.
struct SharedMetalRuntime {
    std::mutex mutex;
    bool initialized = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> tracePipeline = nil;
    id<MTLComputePipelineState> filterPipeline = nil;
    std::string initError;

    static SharedMetalRuntime& instance() {
        static SharedMetalRuntime runtime;
        return runtime;
    }

    bool ensureInitialized(std::string& outError) {
        std::scoped_lock lock(mutex);
        if (initialized) {
            if (!initError.empty()) {
                outError = initError;
                return false;
            }
            return device != nil && queue != nil && tracePipeline != nil && filterPipeline != nil;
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
                initError = "Failed to create Metal command queue";
                outError = initError;
                return false;
            }

            NSError* error = nil;
            const std::string shaderSrc = whittedMetalShaderSource();
            NSString* source = [NSString stringWithUTF8String:shaderSrc.c_str()];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }

            id<MTLLibrary> library = [device newLibraryWithSource:source
                                                          options:opts
                                                            error:&error];
            if (library == nil) {
                initError = std::string{"Failed to compile Metal ray-tracing shader: "} +
                            (error != nil ? [[error localizedDescription] UTF8String] : "unknown");
                outError = initError;
                return false;
            }

            id<MTLFunction> traceFn = [library newFunctionWithName:@"whittedTraceKernel"];
            id<MTLFunction> filterFn = [library newFunctionWithName:@"whittedFilterResolveKernel"];
            if (traceFn == nil || filterFn == nil) {
                initError = "Missing expected Metal compute entry points";
                outError = initError;
                return false;
            }

            tracePipeline = [device newComputePipelineStateWithFunction:traceFn error:&error];
            if (tracePipeline == nil) {
                initError = std::string{"Failed to create Metal trace pipeline: "} +
                            (error != nil ? [[error localizedDescription] UTF8String] : "unknown");
                outError = initError;
                return false;
            }

            filterPipeline = [device newComputePipelineStateWithFunction:filterFn error:&error];
            if (filterPipeline == nil) {
                initError = std::string{"Failed to create Metal filter pipeline: "} +
                            (error != nil ? [[error localizedDescription] UTF8String] : "unknown");
                outError = initError;
                return false;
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
    if (config.samplesPerPixel == 0) {
        return core::Result<void>::err("Samples per pixel must be at least 1");
    }

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Account for Framebuffer (16 B/px) + Metal hdrAccum (16 B/px)
    const uint64_t estimatedBytes = pixelCount64 * 32ull;
    if (estimatedBytes > kMaxFramebufferBytes) {
        return core::Result<void>::err(
            "Requested resolution exceeds safe 8 GiB unified GPU/CPU memory budget");
    }

    if (m_running.exchange(true, std::memory_order_acq_rel)) {
        return core::Result<void>::err("A Metal render is already in progress");
    }

    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }

    std::string runtimeErr;
    if (!SharedMetalRuntime::instance().ensureInitialized(runtimeErr)) {
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(runtimeErr);
    }

    m_cancelRequested.store(false, std::memory_order_release);

    {
        std::scoped_lock lock(m_progressMutex);
        m_progress = RenderProgress{};
        m_progress.state = RenderState::Running;
    }

    m_workerThread = std::thread([this, snapshot = std::move(snapshot), config,
                                  framebuffer = &targetFramebuffer]() {
        const auto startClock = std::chrono::steady_clock::now();

        auto markFailed = [&](const std::string& msg) {
            const auto now = std::chrono::steady_clock::now();
            std::scoped_lock lock(m_progressMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = msg;
            m_progress.elapsedMs =
                std::chrono::duration<double, std::milli>(now - startClock).count();
            m_progress.finalizing = false;
        };

        try {
            @autoreleasepool {
                auto& rt = SharedMetalRuntime::instance();
                MtlDevice device = rt.device;
                MtlCommandQueue queue = rt.queue;

                // 1. Resize & clear destination framebuffer cleanly.
                framebuffer->resizeAndClear(config.width, config.height, config.backgroundColor,
                                            config.exposure, config.acesToneMap);

                // 2. Pack SceneSnapshot into Metal-aligned shared unified memory buffers.
                const size_t objCount = snapshot->objects.size();
                const size_t allocObjs = std::max<size_t>(1u, objCount);
                MtlBuffer objBuf =
                    [device newBufferWithLength:allocObjs * sizeof(GpuObject)
                                        options:MTLResourceStorageModeShared];
                if (objBuf == nil) {
                    markFailed("Metal failed to allocate scene object buffer");
                    m_running.store(false, std::memory_order_release);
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
                    dst.primAndTex1[1] = static_cast<int32_t>(primitiveTypeToU32(src.primitive));
                    dst.primAndTex1[2] = 0;
                    dst.primAndTex1[3] = 0;
                }

                const size_t lightCount = snapshot->compiledLights.size();
                const size_t allocLights = std::max<size_t>(1u, lightCount);
                MtlBuffer lightBuf =
                    [device newBufferWithLength:allocLights * sizeof(GpuLight)
                                        options:MTLResourceStorageModeShared];
                if (lightBuf == nil) {
                    markFailed("Metal failed to allocate scene light buffer");
                    m_running.store(false, std::memory_order_release);
                    return;
                }
                auto* gpuLights = static_cast<GpuLight*>(lightBuf.contents);
                if (lightCount == 0u) {
                    std::memset(gpuLights, 0, sizeof(GpuLight));
                }
                for (size_t i = 0; i < lightCount; ++i) {
                    const CompiledLight& src = snapshot->compiledLights[i];
                    GpuLight& dst = gpuLights[i];
                    switch (src.type) {
                    case scene::LightType::Point:
                    case scene::LightType::Area:
                        dst.posOrDir[0] = src.position.x;
                        dst.posOrDir[1] = src.position.y;
                        dst.posOrDir[2] = src.position.z;
                        dst.posOrDir[3] = 0.0f;
                        break;
                    case scene::LightType::Directional:
                        dst.posOrDir[0] = src.dirToLight.x;
                        dst.posOrDir[1] = src.dirToLight.y;
                        dst.posOrDir[2] = src.dirToLight.z;
                        dst.posOrDir[3] = 1.0f;
                        break;
                    }
                    dst.radiance[0] = src.radiance.r;
                    dst.radiance[1] = src.radiance.g;
                    dst.radiance[2] = src.radiance.b;
                    dst.radiance[3] = 0.0f;
                }

                const bool effectiveUseBvh =
                    config.useBvh && !snapshot->bvh.empty() && objCount >= kMinObjectsForBvh;
                const auto bvhNodesSpan = snapshot->bvh.nodes();
                const auto bvhPrimsSpan = snapshot->bvh.primitiveIndices();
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
                    markFailed("Metal failed to allocate BVH buffers");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                auto* gpuNodes = static_cast<GpuBvhNode*>(bvhNodeBuf.contents);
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
                    std::memcpy(bvhPrimBuf.contents, bvhPrimsSpan.data(),
                                bvhPrimsSpan.size() * sizeof(uint32_t));
                } else {
                    std::memset(gpuNodes, 0, sizeof(GpuBvhNode));
                    std::memset(bvhPrimBuf.contents, 0, sizeof(uint32_t));
                }

                // 2b. Pack flat GPU Mesh & per-mesh BLAS buffers (always >= 1 dummy element).
                const size_t meshCount = snapshot->meshes.size();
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
                    totalBlasNodes += meshPtr->blas.nodes().size();
                    totalBlasPrims += meshPtr->blas.primitiveIndices().size();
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
                    desc.blasNodeOffset = static_cast<uint32_t>(blasNodeCursor);
                    desc.blasNodeCount = static_cast<uint32_t>(blasNodesSpan.size());
                    desc.blasPrimOffset = static_cast<uint32_t>(blasPrimCursor);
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

                    vertCursor += vCount;
                    idxCursor += iCount;
                    blasNodeCursor += blasNodesSpan.size();
                    blasPrimCursor += blasPrimsSpan.size();
                }

                // 2c. Pack flat GPU Texture buffers (LDR RGBA8 + HDR float4, >= 1 dummy element).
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

                // 3. Allocate full-frame HDR accumulation buffer + strip staging buffers.
                const uint32_t spp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
                const float filterRadius =
                    effectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
                const bool needsFilterPass =
                    (!config.showSampleHeatmap &&
                     config.reconstructionFilter != scene::ReconstructionFilter::Box &&
                     filterRadius > 0.5f && spp > 1u);

                // Choose chunked horizontal strips so every GPU command buffer stays well below
                // macOS watchdog limits while enabling responsive cancellation & live previews.
                const uint32_t targetRaysPerStrip = 64u * 1024u * 1024u;
                const uint64_t approxRaysPerRow =
                    std::max<uint64_t>(1ull, static_cast<uint64_t>(config.width) *
                                                 static_cast<uint64_t>(spp) * 2ull);
                const uint32_t computedRows = static_cast<uint32_t>(
                    std::clamp<uint64_t>(targetRaysPerStrip / approxRaysPerRow, 32ull, 512ull));
                const uint32_t stripRows = std::min(config.height, computedRows);
                const uint32_t totalStrips = (config.height + stripRows - 1u) / stripRows;

                const size_t fullPixels =
                    static_cast<size_t>(config.width) * static_cast<size_t>(config.height);
                const size_t maxStripPixels =
                    static_cast<size_t>(config.width) * static_cast<size_t>(stripRows);

                MtlBuffer hdrAccumBuf =
                    [device newBufferWithLength:fullPixels * 4u * sizeof(float)
                                        options:MTLResourceStorageModePrivate];
                MtlBuffer stripLinearBuf =
                    [device newBufferWithLength:maxStripPixels * sizeof(glm::vec3)
                                        options:MTLResourceStorageModeShared];
                MtlBuffer stripRgbaBuf =
                    [device newBufferWithLength:maxStripPixels * 4u
                                        options:MTLResourceStorageModeShared];
                MtlBuffer counterBuf =
                    [device newBufferWithLength:sizeof(GpuCounters)
                                        options:MTLResourceStorageModeShared];
                if (hdrAccumBuf == nil || stripLinearBuf == nil || stripRgbaBuf == nil ||
                    counterBuf == nil) {
                    markFailed("Metal failed to allocate framebuffer/output buffers");
                    m_running.store(false, std::memory_order_release);
                    return;
                }

                // 4. Populate immutable camera & render parameters.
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
                params.adaptiveThreshold = std::isfinite(config.adaptiveThreshold)
                                               ? std::max(config.adaptiveThreshold, 0.0f)
                                               : 0.015f;
                params.showSampleHeatmap = config.showSampleHeatmap ? 1u : 0u;

                const float safeAperture = std::isfinite(config.aperture)
                                               ? std::clamp(config.aperture, 0.0f, kMaxAperture)
                                               : 0.0f;
                const bool isPerspective =
                    (snapshot->camera.projection == scene::ProjectionType::Perspective);
                params.dofActive = (config.enableDof && isPerspective && safeAperture > 1e-5f) ? 1u : 0u;
                params.aperture = safeAperture;
                params.focusDistance =
                    std::isfinite(config.focusDistance)
                        ? std::max(config.focusDistance, kMinFocusDistance)
                        : 7.5f;

                params.isPerspective = isPerspective ? 1u : 0u;
                params.gridDim = std::max(
                    1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(spp)))));
                params.useSkyGradient = config.useSkyGradient ? 1u : 0u;
                params.enableShadows = config.enableShadows ? 1u : 0u;
                params.enableReflections = config.enableReflections ? 1u : 0u;
                params.enableRefractions = config.enableRefractions ? 1u : 0u;
                params.enableFog =
                    (config.enableFog && std::isfinite(config.fogDensity) && config.fogDensity > 0.0f)
                        ? 1u
                        : 0u;
                params.acesToneMap = config.acesToneMap ? 1u : 0u;
                params.fogDensity = std::isfinite(config.fogDensity) ? std::max(config.fogDensity, 0.0f) : 0.0f;
                params.ambientStrength =
                    std::isfinite(config.ambientStrength) ? std::max(config.ambientStrength, 0.0f) : 0.0f;
                params.exposure =
                    (std::isfinite(config.exposure) && config.exposure > 0.0f) ? config.exposure : 1.0f;
                params.objectCount = static_cast<uint32_t>(objCount);
                params.lightCount = static_cast<uint32_t>(lightCount);
                params.useBvh = effectiveUseBvh ? 1u : 0u;
                params.hasTransmissiveObjects = snapshot->hasTransmissiveObjects ? 1u : 0u;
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
                params.pad0 = 0u;
                params.pad1 = 0u;
                params.pad2 = 0u;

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
                    const float orthoNear =
                        std::isfinite(snapshot->camera.orthoNear) ? snapshot->camera.orthoNear : -500.0f;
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
                    std::scoped_lock lock(m_progressMutex);
                    m_progress.tilesTotal = totalStrips;
                    m_progress.setupTimeMs = setupMs;
                }

                // 5. Pass 1: Trace horizontal strips on Metal GPU and stream results to Framebuffer.
                uint64_t totalRays = 0;
                uint64_t totalSamples = 0;
                uint64_t totalPixels = 0;
                const MTLSize tgSize = MTLSizeMake(16, 16, 1);

                for (uint32_t stripIdx = 0; stripIdx < totalStrips; ++stripIdx) {
                    if (m_cancelRequested.load(std::memory_order_acquire)) {
                        break;
                    }

                    const uint32_t y0 = stripIdx * stripRows;
                    const uint32_t h = std::min(stripRows, config.height - y0);
                    params.stripY = y0;
                    params.stripHeight = h;

                    auto* counters = static_cast<GpuCounters*>(counterBuf.contents);
                    counters->stripRays = 0u;
                    counters->stripSamples = 0u;

                    MtlCommandBuffer cmd = [queue commandBuffer];
                    MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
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

                    const MTLSize gridSize = MTLSizeMake(config.width, h, 1);
                    [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];

                    if (cmd.status == MTLCommandBufferStatusError) {
                        std::string errMsg = "Metal GPU trace command buffer failed";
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
                            static_cast<const glm::vec3*>(stripLinearBuf.contents), stripPixelCount),
                        std::span<const uint8_t>(
                            static_cast<const uint8_t*>(stripRgbaBuf.contents),
                            stripPixelCount * 4u));

                    totalRays += static_cast<uint64_t>(counters->stripRays);
                    totalSamples += static_cast<uint64_t>(counters->stripSamples);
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
                if (needsFilterPass && !m_cancelRequested.load(std::memory_order_acquire)) {
                    {
                        std::scoped_lock lock(m_progressMutex);
                        m_progress.finalizing = true;
                    }

                    for (uint32_t stripIdx = 0; stripIdx < totalStrips; ++stripIdx) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            break;
                        }
                        const uint32_t y0 = stripIdx * stripRows;
                        const uint32_t h = std::min(stripRows, config.height - y0);
                        params.stripY = y0;
                        params.stripHeight = h;

                        MtlCommandBuffer cmd = [queue commandBuffer];
                        MtlComputeCommandEncoder enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:rt.filterPipeline];
                        [enc setBuffer:hdrAccumBuf offset:0 atIndex:0];
                        [enc setBytes:&params length:sizeof(params) atIndex:1];
                        [enc setBuffer:stripLinearBuf offset:0 atIndex:2];
                        [enc setBuffer:stripRgbaBuf offset:0 atIndex:3];

                        const MTLSize gridSize = MTLSizeMake(config.width, h, 1);
                        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];

                        if (cmd.status == MTLCommandBufferStatusError) {
                            markFailed("Metal GPU filter resolve command buffer failed");
                            m_running.store(false, std::memory_order_release);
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
                                stripPixelCount * 4u));
                    }
                }

                const auto endClock = std::chrono::steady_clock::now();
                const bool wasCancelled = m_cancelRequested.load(std::memory_order_acquire);
                {
                    std::scoped_lock lock(m_progressMutex);
                    m_progress.state =
                        wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                    m_progress.finalizing = false;
                    m_progress.elapsedMs =
                        std::chrono::duration<double, std::milli>(endClock - startClock).count();
                }
            }
        } catch (const std::exception& ex) {
            markFailed(std::string{"Metal render engine error: "} + ex.what());
        } catch (...) {
            markFailed("Metal render engine encountered an unknown error");
        }

        m_running.store(false, std::memory_order_release);
    });

    return core::Result<void>::ok();
}

void WhittedMetalEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void WhittedMetalEngine::wait() {
    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }
}

RenderProgress WhittedMetalEngine::progress() const {
    std::scoped_lock lock(m_progressMutex);
    return m_progress;
}

} // namespace rs::render::whitted_metal
