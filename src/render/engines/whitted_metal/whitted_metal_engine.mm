#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "render/engines/whitted_metal/whitted_metal_engine.hpp"
#include "whitted_metal_shader_src.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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
    float aabbMin[4];
    float aabbMax[4];
    float albedoRefl[4];
    float specShininess[4];
    float emissionTrans[4];
    float matParams[4];
};
static_assert(sizeof(GpuObject) == 192, "GpuObject must match Metal layout (192 bytes)");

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
            NSString* source = [NSString stringWithUTF8String:kWhittedMetalShaderSource];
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

                    dst.emissionTrans[0] = src.material.emission.r;
                    dst.emissionTrans[1] = src.material.emission.g;
                    dst.emissionTrans[2] = src.material.emission.b;
                    dst.emissionTrans[3] = src.material.transmission;

                    dst.matParams[0] = src.material.metallic;
                    dst.matParams[1] = src.material.ior;
                    dst.matParams[2] = uintBitsToFloat(primitiveTypeToU32(src.primitive));
                    dst.matParams[3] = 0.0f;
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
                    if (src.type == scene::LightType::Point) {
                        dst.posOrDir[0] = src.position.x;
                        dst.posOrDir[1] = src.position.y;
                        dst.posOrDir[2] = src.position.z;
                        dst.posOrDir[3] = 0.0f;
                    } else {
                        dst.posOrDir[0] = src.dirToLight.x;
                        dst.posOrDir[1] = src.dirToLight.y;
                        dst.posOrDir[2] = src.dirToLight.z;
                        dst.posOrDir[3] = 1.0f;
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
