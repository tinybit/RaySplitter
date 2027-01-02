#include "render/denoiser.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if defined(RS_HAS_METALFX_FRAMEWORK) && __has_include(<MetalFX/MTLFXTemporalDenoisedScaler.h>)
#import <MetalFX/MetalFX.h>
#define RS_METALFX_DENOISER_API_AVAILABLE 1
#else
#define RS_METALFX_DENOISER_API_AVAILABLE 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <simd/simd.h>
#include <string>
#include <vector>

namespace rs::render {

namespace {

constexpr uint32_t kMetalFxMinDim = 16u;
constexpr uint32_t kMetalFxMaxDim = 8192u;
constexpr float kFp16SafeMax = 65000.0f;

[[nodiscard]] bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire);
}

#if RS_METALFX_DENOISER_API_AVAILABLE

[[nodiscard]] inline uint16_t floatToHalfBits(float value) noexcept {
    const float clamped =
        std::isfinite(value) ? std::clamp(value, -kFp16SafeMax, kFp16SafeMax) : 0.0f;
    const __fp16 h = static_cast<__fp16>(clamped);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] inline float halfBitsToFloat(uint16_t bits) noexcept {
    __fp16 h = static_cast<__fp16>(0.0f);
    std::memcpy(&h, &bits, sizeof(bits));
    const float f = static_cast<float>(h);
    return std::isfinite(f) ? f : 0.0f;
}

[[nodiscard]] inline simd_float4x4 glmToSimdMat4(const glm::mat4& m) noexcept {
    simd_float4x4 out{};
    for (int col = 0; col < 4; ++col) {
        out.columns[col] = simd_make_float4(m[col][0], m[col][1], m[col][2], m[col][3]);
    }
    return out;
}

struct API_AVAILABLE(macos(26.0)) MetalFxSessionCache {
    std::mutex mutex;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLFXTemporalDenoisedScaler> scaler = nil;
    id<MTLTexture> colorTex = nil;
    id<MTLTexture> depthTex = nil;
    id<MTLTexture> motionTex = nil;
    id<MTLTexture> diffAlbedoTex = nil;
    id<MTLTexture> specAlbedoTex = nil;
    id<MTLTexture> normalTex = nil;
    id<MTLTexture> roughnessTex = nil;
    id<MTLTexture> outputPrivateTex = nil;
    id<MTLTexture> outputReadbackTex = nil;
    uint32_t cachedW = 0u;
    uint32_t cachedH = 0u;

    bool ensureDeviceLocked() {
        if (device != nil && queue != nil) {
            return true;
        }
        if ([MTLFXTemporalDenoisedScalerDescriptor class] == nil) {
            return false;
        }
        device = MTLCreateSystemDefaultDevice();
        if (device == nil || ![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:device]) {
            device = nil;
            return false;
        }
        queue = [device newCommandQueue];
        if (queue == nil) {
            device = nil;
            return false;
        }
        return true;
    }

    bool ensureScalerAndTexturesLocked(uint32_t width, uint32_t height, std::string& outError) {
        if (!ensureDeviceLocked()) {
            outError = "MetalFX temporal denoised scaler is not supported by the active Metal GPU.";
            return false;
        }
        if (scaler != nil && cachedW == width && cachedH == height) {
            return true;
        }

        scaler = nil;
        colorTex = nil;
        depthTex = nil;
        motionTex = nil;
        diffAlbedoTex = nil;
        specAlbedoTex = nil;
        normalTex = nil;
        roughnessTex = nil;
        outputPrivateTex = nil;
        outputReadbackTex = nil;
        cachedW = 0u;
        cachedH = 0u;

        MTLFXTemporalDenoisedScalerDescriptor* desc = [MTLFXTemporalDenoisedScalerDescriptor new];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.depthTextureFormat = MTLPixelFormatR32Float;
        desc.motionTextureFormat = MTLPixelFormatRG16Float;
        desc.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.normalTextureFormat = MTLPixelFormatRGBA16Float;
        desc.roughnessTextureFormat = MTLPixelFormatR16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = width;
        desc.inputHeight = height;
        desc.outputWidth = width;
        desc.outputHeight = height;
        desc.autoExposureEnabled = YES;
        desc.requiresSynchronousInitialization = YES;

        id<MTLFXTemporalDenoisedScaler> newScaler =
            [desc newTemporalDenoisedScalerWithDevice:device];
        if (newScaler == nil) {
            outError = "Failed to initialize Apple MetalFX temporal denoised scaler for " +
                       std::to_string(width) + "x" + std::to_string(height) + ".";
            return false;
        }

        auto makeTex = [&](MTLPixelFormat fmt, MTLTextureUsage usage,
                           MTLStorageMode storage) -> id<MTLTexture> {
            MTLTextureDescriptor* td =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
            td.usage = usage;
            td.storageMode = storage;
            return [device newTextureWithDescriptor:td];
        };

        colorTex = makeTex(MTLPixelFormatRGBA16Float,
                           newScaler.colorTextureUsage | MTLTextureUsageShaderRead,
                           MTLStorageModeShared);
        depthTex = makeTex(MTLPixelFormatR32Float,
                           newScaler.depthTextureUsage | MTLTextureUsageShaderRead,
                           MTLStorageModeShared);
        motionTex = makeTex(MTLPixelFormatRG16Float,
                            newScaler.motionTextureUsage | MTLTextureUsageShaderRead,
                            MTLStorageModeShared);
        diffAlbedoTex = makeTex(MTLPixelFormatRGBA16Float,
                                newScaler.diffuseAlbedoTextureUsage | MTLTextureUsageShaderRead,
                                MTLStorageModeShared);
        specAlbedoTex = makeTex(MTLPixelFormatRGBA16Float,
                                newScaler.specularAlbedoTextureUsage | MTLTextureUsageShaderRead,
                                MTLStorageModeShared);
        normalTex = makeTex(MTLPixelFormatRGBA16Float,
                            newScaler.normalTextureUsage | MTLTextureUsageShaderRead,
                            MTLStorageModeShared);
        roughnessTex = makeTex(MTLPixelFormatR16Float,
                               newScaler.roughnessTextureUsage | MTLTextureUsageShaderRead,
                               MTLStorageModeShared);
        outputPrivateTex = makeTex(MTLPixelFormatRGBA16Float, newScaler.outputTextureUsage,
                                   MTLStorageModePrivate);
        outputReadbackTex =
            makeTex(MTLPixelFormatRGBA16Float, MTLTextureUsageShaderRead, MTLStorageModeShared);

        if (colorTex == nil || depthTex == nil || motionTex == nil || diffAlbedoTex == nil ||
            specAlbedoTex == nil || normalTex == nil || roughnessTex == nil ||
            outputPrivateTex == nil || outputReadbackTex == nil) {
            outError = "Failed to allocate MetalFX denoiser guide/output textures.";
            colorTex = nil;
            depthTex = nil;
            motionTex = nil;
            diffAlbedoTex = nil;
            specAlbedoTex = nil;
            normalTex = nil;
            roughnessTex = nil;
            outputPrivateTex = nil;
            outputReadbackTex = nil;
            return false;
        }

        scaler = newScaler;
        cachedW = width;
        cachedH = height;
        return true;
    }
};

API_AVAILABLE(macos(26.0))
MetalFxSessionCache& sharedMetalFxCache() {
    static MetalFxSessionCache s_cache;
    return s_cache;
}

#endif // RS_METALFX_DENOISER_API_AVAILABLE

class MetalFxDenoiser final : public IDenoiser {
public:
    [[nodiscard]] scene::DenoiserBackend backend() const noexcept override {
        return scene::DenoiserBackend::MetalFx;
    }

    [[nodiscard]] std::string_view displayName() const noexcept override {
        return "Apple MetalFX (Neural)";
    }

    [[nodiscard]] bool isAvailable() const noexcept override {
#if RS_METALFX_DENOISER_API_AVAILABLE
        @autoreleasepool {
            if (@available(macOS 26.0, *)) {
                if ([MTLFXTemporalDenoisedScalerDescriptor class] == nil) {
                    return false;
                }
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                return dev != nil && [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev];
            }
        }
#endif
        return false;
    }

    [[nodiscard]] core::Result<void> denoise(scene::Framebuffer& framebuffer,
                                             const DenoiserParams& params) const override {
        if (isCancelled(params.cancelFlag)) {
            return core::Result<void>::ok();
        }
#if RS_METALFX_DENOISER_API_AVAILABLE
        @autoreleasepool {
            if (@available(macOS 26.0, *)) {
                scene::Framebuffer::DenoiseSnapshot snap{};
                if (!framebuffer.snapshotForDenoise(snap)) {
                    return core::Result<void>::ok();
                }
                if (snap.width < kMetalFxMinDim || snap.height < kMetalFxMinDim ||
                    snap.width > kMetalFxMaxDim || snap.height > kMetalFxMaxDim) {
                    return core::Result<void>::err(
                        "Apple MetalFX denoiser requires dimensions in [" +
                        std::to_string(kMetalFxMinDim) + ", " + std::to_string(kMetalFxMaxDim) +
                        "] (got " + std::to_string(snap.width) + "x" + std::to_string(snap.height) +
                        ").");
                }
                if (isCancelled(params.cancelFlag)) {
                    return core::Result<void>::ok();
                }

                const size_t pixelCount =
                    static_cast<size_t>(snap.width) * static_cast<size_t>(snap.height);

                // Pack linear HDR color + first-hit G-Buffer guides into fp16/fp32 staging arrays
                // completely outside any Framebuffer lock.
                std::vector<uint16_t> colorHalf(pixelCount * 4u);
                std::vector<float> depthFloat(pixelCount, 0.5f);
                std::vector<uint16_t> motionHalf(pixelCount * 2u, 0u);
                std::vector<uint16_t> diffAlbHalf(pixelCount * 4u);
                std::vector<uint16_t> specAlbHalf(pixelCount * 4u);
                std::vector<uint16_t> normalHalf(pixelCount * 4u);
                std::vector<uint16_t> roughHalf(pixelCount);

                const uint16_t kZeroH = floatToHalfBits(0.0f);
                const uint16_t kOneH = floatToHalfBits(1.0f);
                const uint16_t kF0H = floatToHalfBits(0.04f);
                const uint16_t kRoughSurfaceH = floatToHalfBits(0.55f);
                const uint16_t kRoughSkyH = floatToHalfBits(1.0f);

                for (size_t i = 0u; i < pixelCount; ++i) {
                    const glm::vec3& c = snap.linearRgb[i];
                    colorHalf[i * 4u + 0u] = floatToHalfBits(std::max(0.0f, c.r));
                    colorHalf[i * 4u + 1u] = floatToHalfBits(std::max(0.0f, c.g));
                    colorHalf[i * 4u + 2u] = floatToHalfBits(std::max(0.0f, c.b));
                    colorHalf[i * 4u + 3u] = kOneH;

                    if (snap.hasGuides) {
                        const glm::vec3& nRaw = snap.auxNormal[i];
                        const float nLenSq = glm::dot(nRaw, nRaw);
                        const bool isSurface = std::isfinite(nLenSq) && nLenSq > 1e-4f;
                        const glm::vec3& alb = snap.auxAlbedo[i];

                        if (isSurface) {
                            const glm::vec3 n = nRaw * (1.0f / std::sqrt(nLenSq));
                            normalHalf[i * 4u + 0u] = floatToHalfBits(n.x);
                            normalHalf[i * 4u + 1u] = floatToHalfBits(n.y);
                            normalHalf[i * 4u + 2u] = floatToHalfBits(n.z);
                            normalHalf[i * 4u + 3u] = kZeroH;

                            diffAlbHalf[i * 4u + 0u] =
                                floatToHalfBits(std::clamp(alb.r, 0.0f, 1.0f));
                            diffAlbHalf[i * 4u + 1u] =
                                floatToHalfBits(std::clamp(alb.g, 0.0f, 1.0f));
                            diffAlbHalf[i * 4u + 2u] =
                                floatToHalfBits(std::clamp(alb.b, 0.0f, 1.0f));
                            diffAlbHalf[i * 4u + 3u] = kOneH;

                            specAlbHalf[i * 4u + 0u] = kF0H;
                            specAlbHalf[i * 4u + 1u] = kF0H;
                            specAlbHalf[i * 4u + 2u] = kF0H;
                            specAlbHalf[i * 4u + 3u] = kOneH;

                            roughHalf[i] = kRoughSurfaceH;
                            depthFloat[i] = 0.5f;
                        } else {
                            // Sky / background pixel (reversed depth 0.0 = farthest distance)
                            normalHalf[i * 4u + 0u] = kZeroH;
                            normalHalf[i * 4u + 1u] = kZeroH;
                            normalHalf[i * 4u + 2u] = kZeroH;
                            normalHalf[i * 4u + 3u] = kZeroH;

                            diffAlbHalf[i * 4u + 0u] = kOneH;
                            diffAlbHalf[i * 4u + 1u] = kOneH;
                            diffAlbHalf[i * 4u + 2u] = kOneH;
                            diffAlbHalf[i * 4u + 3u] = kOneH;

                            specAlbHalf[i * 4u + 0u] = kZeroH;
                            specAlbHalf[i * 4u + 1u] = kZeroH;
                            specAlbHalf[i * 4u + 2u] = kZeroH;
                            specAlbHalf[i * 4u + 3u] = kOneH;

                            roughHalf[i] = kRoughSkyH;
                            depthFloat[i] = 0.0f;
                        }
                    } else {
                        // Guide-free fallback: neutral albedo + upward normal
                        diffAlbHalf[i * 4u + 0u] = kOneH;
                        diffAlbHalf[i * 4u + 1u] = kOneH;
                        diffAlbHalf[i * 4u + 2u] = kOneH;
                        diffAlbHalf[i * 4u + 3u] = kOneH;

                        specAlbHalf[i * 4u + 0u] = kZeroH;
                        specAlbHalf[i * 4u + 1u] = kZeroH;
                        specAlbHalf[i * 4u + 2u] = kZeroH;
                        specAlbHalf[i * 4u + 3u] = kOneH;

                        normalHalf[i * 4u + 0u] = kZeroH;
                        normalHalf[i * 4u + 1u] = kOneH;
                        normalHalf[i * 4u + 2u] = kZeroH;
                        normalHalf[i * 4u + 3u] = kZeroH;

                        roughHalf[i] = kRoughSurfaceH;
                        depthFloat[i] = 0.5f;
                    }
                }

                if (isCancelled(params.cancelFlag)) {
                    return core::Result<void>::ok();
                }

                std::vector<uint16_t> outHalf(pixelCount * 4u);
                {
                    MetalFxSessionCache& cache = sharedMetalFxCache();
                    std::scoped_lock lock(cache.mutex);

                    std::string errMsg;
                    if (!cache.ensureScalerAndTexturesLocked(snap.width, snap.height, errMsg)) {
                        return core::Result<void>::err(std::move(errMsg));
                    }

                    const MTLRegion region = MTLRegionMake2D(0, 0, snap.width, snap.height);
                    [cache.colorTex replaceRegion:region
                                      mipmapLevel:0
                                        withBytes:colorHalf.data()
                                      bytesPerRow:static_cast<NSUInteger>(snap.width) * 8u];
                    [cache.depthTex replaceRegion:region
                                      mipmapLevel:0
                                        withBytes:depthFloat.data()
                                      bytesPerRow:static_cast<NSUInteger>(snap.width) * 4u];
                    [cache.motionTex replaceRegion:region
                                       mipmapLevel:0
                                         withBytes:motionHalf.data()
                                       bytesPerRow:static_cast<NSUInteger>(snap.width) * 4u];
                    [cache.diffAlbedoTex replaceRegion:region
                                           mipmapLevel:0
                                             withBytes:diffAlbHalf.data()
                                           bytesPerRow:static_cast<NSUInteger>(snap.width) * 8u];
                    [cache.specAlbedoTex replaceRegion:region
                                           mipmapLevel:0
                                             withBytes:specAlbHalf.data()
                                           bytesPerRow:static_cast<NSUInteger>(snap.width) * 8u];
                    [cache.normalTex replaceRegion:region
                                       mipmapLevel:0
                                         withBytes:normalHalf.data()
                                       bytesPerRow:static_cast<NSUInteger>(snap.width) * 8u];
                    [cache.roughnessTex replaceRegion:region
                                          mipmapLevel:0
                                            withBytes:roughHalf.data()
                                          bytesPerRow:static_cast<NSUInteger>(snap.width) * 2u];

                    id<MTLFXTemporalDenoisedScaler> scaler = cache.scaler;
                    scaler.colorTexture = cache.colorTex;
                    scaler.depthTexture = cache.depthTex;
                    scaler.motionTexture = cache.motionTex;
                    scaler.diffuseAlbedoTexture = cache.diffAlbedoTex;
                    scaler.specularAlbedoTexture = cache.specAlbedoTex;
                    scaler.normalTexture = cache.normalTex;
                    scaler.roughnessTexture = cache.roughnessTex;
                    scaler.outputTexture = cache.outputPrivateTex;
                    scaler.shouldResetHistory = YES;
                    scaler.depthReversed = YES;
                    scaler.jitterOffsetX = 0.0f;
                    scaler.jitterOffsetY = 0.0f;
                    scaler.motionVectorScaleX = 1.0f;
                    scaler.motionVectorScaleY = 1.0f;
                    scaler.preExposure = 1.0f;
                    scaler.worldToViewMatrix = glmToSimdMat4(params.worldToView);
                    scaler.viewToClipMatrix = glmToSimdMat4(params.viewToClip);

                    id<MTLCommandBuffer> cb = [cache.queue commandBuffer];
                    if (cb == nil) {
                        return core::Result<void>::err(
                            "Failed to create Metal command buffer for MetalFX denoiser.");
                    }
                    [scaler encodeToCommandBuffer:cb];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    if (blit == nil) {
                        return core::Result<void>::err(
                            "Failed to create Metal blit encoder for MetalFX readback.");
                    }
                    [blit copyFromTexture:cache.outputPrivateTex
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(snap.width, snap.height, 1)
                                toTexture:cache.outputReadbackTex
                         destinationSlice:0
                         destinationLevel:0
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    if (cb.error != nil) {
                        const char* desc = cb.error.localizedDescription.UTF8String;
                        return core::Result<void>::err(
                            std::string{"Apple MetalFX denoiser execution failed: "} +
                            (desc != nullptr ? desc : "unknown Metal error"));
                    }

                    [cache.outputReadbackTex getBytes:outHalf.data()
                                          bytesPerRow:static_cast<NSUInteger>(snap.width) * 8u
                                           fromRegion:region
                                          mipmapLevel:0];
                }

                if (isCancelled(params.cancelFlag)) {
                    return core::Result<void>::ok();
                }

                std::vector<glm::vec3> denoisedLinear(pixelCount);
                for (size_t i = 0u; i < pixelCount; ++i) {
                    const float r = std::max(0.0f, halfBitsToFloat(outHalf[i * 4u + 0u]));
                    const float g = std::max(0.0f, halfBitsToFloat(outHalf[i * 4u + 1u]));
                    const float b = std::max(0.0f, halfBitsToFloat(outHalf[i * 4u + 2u]));
                    denoisedLinear[i] = glm::vec3{r, g, b};
                }

                (void)framebuffer.commitDenoisedLinear(snap.resizeGeneration, snap.width,
                                                       snap.height, std::move(denoisedLinear),
                                                       params.exposure, params.acesToneMap,
                                                       params.cancelFlag);
                return core::Result<void>::ok();
            }
        }
#endif // RS_METALFX_DENOISER_API_AVAILABLE
        return core::Result<void>::err(
            "Apple MetalFX neural denoiser requires macOS 26.0+ with Apple Silicon.");
    }
};

} // namespace

namespace detail {

std::unique_ptr<IDenoiser> createMetalFxDenoiser() {
    return std::make_unique<MetalFxDenoiser>();
}

} // namespace detail

} // namespace rs::render
