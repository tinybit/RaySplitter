#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <dispatch/dispatch.h>

#include "gfx/backends/metal/metal_backend.hpp"
#include "metal_viewport_shaders_src.hpp"

#include "core/log.hpp"
#include "gfx/image_utils.hpp"
#include "gfx/imgui_setup.hpp"
#include "gfx/primitive_geometry.hpp"
#include "gfx/viewport_draw_list.hpp"

#include <SDL3/SDL_metal.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_metal.h>
#include <imgui_impl_sdl3.h>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rs::gfx::metal {

namespace {

constexpr uint32_t kMaxFramesInFlight = 3;
constexpr size_t kViewportSlotCount = 4;
constexpr size_t kPrimitiveMeshCount = 5;
constexpr size_t kInitialLineArenaBytes = 256u * 1024u;
constexpr size_t kArenaAlignment = 256u;
constexpr size_t kCachePruneSlack = 16;
// Ring-buffer up to 4096x4096 RGBA8 (64 MB/texture); oversized 8K/16K previews fall back to a
// single GPU-private texture still updated exclusively via staging MTLBuffer blit on commandQueue.
constexpr size_t kMaxRingBufferedImageBytes = 64u * 1024u * 1024u;

// Unified vertex layout shared by canonical primitives and imported TriangleMesh assets.
struct ViewportMeshVertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
};
static_assert(sizeof(ViewportMeshVertex) == 32, "ViewportMeshVertex stride must be 32 bytes");
static_assert(offsetof(ViewportMeshVertex, pos) == 0, "ViewportMeshVertex::pos offset mismatch");
static_assert(offsetof(ViewportMeshVertex, normal) == 12,
              "ViewportMeshVertex::normal offset mismatch");
static_assert(offsetof(ViewportMeshVertex, uv) == 24, "ViewportMeshVertex::uv offset mismatch");

static_assert(sizeof(LineVertex) == 24, "LineVertex must match MSL GpuLineVertex (24 bytes)");
static_assert(offsetof(LineVertex, position) == 0, "LineVertex::position offset mismatch");
static_assert(offsetof(LineVertex, color) == 12, "LineVertex::color offset mismatch");

struct alignas(16) MetalMeshFrameUniforms {
    float viewProj[16];
    float cameraPosAndIsOrtho[4];
    float cameraForwardAndLightCount[4];
    float lightPosDirAndType[kMaxPreviewLights][4];
    float lightColorIntensity[kMaxPreviewLights][4];
};
static_assert(sizeof(MetalMeshFrameUniforms) == 352,
              "MetalMeshFrameUniforms must match MSL MeshFrameUniforms (352 bytes)");
static_assert(sizeof(MetalMeshFrameUniforms) % 16 == 0,
              "MetalMeshFrameUniforms must be 16-byte aligned");
static_assert(offsetof(MetalMeshFrameUniforms, cameraPosAndIsOrtho) == 64,
              "MetalMeshFrameUniforms::cameraPosAndIsOrtho offset mismatch");
static_assert(offsetof(MetalMeshFrameUniforms, cameraForwardAndLightCount) == 80,
              "MetalMeshFrameUniforms::cameraForwardAndLightCount offset mismatch");
static_assert(offsetof(MetalMeshFrameUniforms, lightPosDirAndType) == 96,
              "MetalMeshFrameUniforms::lightPosDirAndType offset mismatch");
static_assert(offsetof(MetalMeshFrameUniforms, lightColorIntensity) == 224,
              "MetalMeshFrameUniforms::lightColorIntensity offset mismatch");
static_assert(sizeof(MetalMeshFrameUniforms) <= 4096,
              "MetalMeshFrameUniforms must fit inside Metal setVertexBytes/setFragmentBytes");

struct alignas(16) MetalMeshObjectUniforms {
    float model[16];
    float normalCol0[4];
    float normalCol1[4];
    float normalCol2[4];
    float albedoAndShininess[4];
    float specularAndHasTex[4];
    float emissionAndTexSrgb[4];
    float wireframeColorAndPad[4]; // xyz = wireframeColor, w = opacity [0, 1]
    float flags[4]; // x = selected, y = wireframeOverlay, z = alphaMode (0/1/2), w = alphaCutoff
};
static_assert(sizeof(MetalMeshObjectUniforms) == 192,
              "MetalMeshObjectUniforms must match MSL MeshObjectUniforms (192 bytes)");
static_assert(sizeof(MetalMeshObjectUniforms) % 16 == 0,
              "MetalMeshObjectUniforms must be 16-byte aligned");
static_assert(offsetof(MetalMeshObjectUniforms, normalCol0) == 64,
              "MetalMeshObjectUniforms::normalCol0 offset mismatch");
static_assert(offsetof(MetalMeshObjectUniforms, albedoAndShininess) == 112,
              "MetalMeshObjectUniforms::albedoAndShininess offset mismatch");
static_assert(offsetof(MetalMeshObjectUniforms, flags) == 176,
              "MetalMeshObjectUniforms::flags offset mismatch");
static_assert(sizeof(MetalMeshObjectUniforms) <= 4096,
              "MetalMeshObjectUniforms must fit inside Metal setVertexBytes/setFragmentBytes");

struct alignas(16) MetalLineUniforms {
    float viewProj[16];
};
static_assert(sizeof(MetalLineUniforms) == 64,
              "MetalLineUniforms must match MSL LineUniforms (64 bytes)");

struct alignas(16) MetalThickLineUniforms {
    float viewProj[16];
    float viewportSize[2];
    float lineWidthPx;
    float pad;
};
static_assert(sizeof(MetalThickLineUniforms) == 80,
              "MetalThickLineUniforms must match MSL ThickLineUniforms (80 bytes)");
static_assert(offsetof(MetalThickLineUniforms, viewportSize) == 64,
              "MetalThickLineUniforms::viewportSize offset mismatch");
static_assert(offsetof(MetalThickLineUniforms, lineWidthPx) == 72,
              "MetalThickLineUniforms::lineWidthPx offset mismatch");

struct MetalMeshBuffers {
    id<MTLBuffer> vertexBuffer = nil;
    id<MTLBuffer> indexBuffer = nil;
    uint32_t indexCount = 0;

    [[nodiscard]] bool valid() const noexcept {
        return vertexBuffer != nil && indexBuffer != nil && indexCount > 0;
    }
};

struct CachedMetalMesh {
    MetalMeshBuffers buffers;
    const scene::TriangleMesh* sourcePtr = nullptr;
    std::weak_ptr<const scene::TriangleMesh> sourceWeak;
    bool failed = false;
};

struct CachedMetalTexture {
    id<MTLTexture> texture = nil;
    const scene::Texture* sourcePtr = nullptr;
    std::weak_ptr<const scene::Texture> sourceWeak;
    bool isSrgb = false;
    bool failed = false;
};

struct MetalOffscreenTarget {
    id<MTLTexture> colorTexture = nil;
    id<MTLTexture> depthTexture = nil;
    uint32_t width = 0;
    uint32_t height = 0;
    bool depthIsMemoryless = false;

    [[nodiscard]] bool valid() const noexcept {
        return colorTexture != nil && depthTexture != nil && width > 0 && height > 0;
    }
};

struct MetalImageSlot {
    std::array<id<MTLTexture>, kMaxFramesInFlight> textures{};
    uint32_t ringCount = 0;
    uint32_t activeIndex = 0;
    bool hasValidContent = false;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct FrameSyncSlot {
    dispatch_semaphore_t semaphore = nil;
    id<MTLBuffer> lineArena = nil;
    size_t lineArenaCapacity = 0;
    size_t lineArenaOffset = 0;
    NSMutableArray<id>* retiredObjects = nil;
    bool hadCommittedWork = false;
};

struct LineArenaSlice {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
};

struct ScopedRenderEncoder {
    id<MTLRenderCommandEncoder> encoder = nil;

    ~ScopedRenderEncoder() { end(); }

    void end() noexcept {
        if (encoder != nil) {
            [encoder endEncoding];
            encoder = nil;
        }
    }
};

struct ScopedBlitEncoder {
    id<MTLBlitCommandEncoder> encoder = nil;

    ~ScopedBlitEncoder() { end(); }

    void end() noexcept {
        if (encoder != nil) {
            [encoder endEncoding];
            encoder = nil;
        }
    }
};

void copyMat4(float dst[16], const glm::mat4& src) noexcept {
    std::memcpy(dst, glm::value_ptr(src), sizeof(float) * 16u);
}

void copyVec3WithW(float dst[4], const glm::vec3& v, float w) noexcept {
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = w;
}

[[nodiscard]] bool checkedAlignUp(size_t value, size_t alignment, size_t& out) noexcept {
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return false;
    }
    const size_t mask = alignment - 1u;
    if (value > std::numeric_limits<size_t>::max() - mask) {
        return false;
    }
    out = (value + mask) & ~mask;
    return true;
}

[[nodiscard]] bool checkedRgba8ByteSize(uint32_t width, uint32_t height,
                                        size_t& outBytes) noexcept {
    if (width == 0u || height == 0u) {
        return false;
    }
    const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixelCount > (std::numeric_limits<uint64_t>::max() / 4u)) {
        return false;
    }
    const uint64_t totalBytes64 = pixelCount * 4u;
    if (totalBytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    outBytes = static_cast<size_t>(totalBytes64);
    return true;
}

[[nodiscard]] std::string formatNsError(NSError* error) {
    if (error == nil) {
        return "unknown error";
    }
    NSString* desc = [error localizedDescription];
    return (desc != nil) ? std::string{[desc UTF8String]} : "unknown error";
}

void logCommandBufferErrorIfAny(id<MTLCommandBuffer> cmd, const char* label) {
    if (cmd != nil && cmd.status == MTLCommandBufferStatusError) {
        core::logError("Metal",
                       std::string(label) + " command buffer failed: " + formatNsError(cmd.error));
    }
}

[[nodiscard]] NSWindow* getCocoaWindow(SDL_Window* window) noexcept {
    if (window == nullptr) {
        return nil;
    }
    const SDL_PropertiesID props = SDL_GetWindowProperties(window);
    void* rawWindow = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
    return (rawWindow != nullptr) ? (__bridge NSWindow*)rawWindow : nil;
}

[[nodiscard]] NSWindow* getViewportCocoaWindow(ImGuiViewport* viewport) noexcept {
    if (viewport == nullptr) {
        return nil;
    }
    if (viewport->PlatformHandleRaw != nullptr) {
        return (__bridge NSWindow*)viewport->PlatformHandleRaw;
    }
    if (viewport->PlatformHandle != nullptr) {
        const auto windowId =
            static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(viewport->PlatformHandle));
        return getCocoaWindow(SDL_GetWindowFromID(windowId));
    }
    return nil;
}

void configureCocoaWindowForLiveResize(NSWindow* nsWindow) noexcept {
    if (nsWindow == nil) {
        return;
    }
    // Match RaySplitter's dark studio clear color so newly revealed pixels during rapid drags
    // never flash bright white.
    nsWindow.backgroundColor = [NSColor colorWithSRGBRed:0.09 green:0.10 blue:0.12 alpha:1.0];

    NSView* contentView = [nsWindow contentView];
    if (contentView != nil) {
        // Prevent Core Animation from stretching/squashing the previous Metal surface
        // independently along X and Y when the window frame changes.
        contentView.layerContentsPlacement = NSViewLayerContentsPlacementTopLeft;
    }
}

void configureMetalLayerSrgbColorSpace(CAMetalLayer* layer) noexcept {
    if (layer == nil) {
        return;
    }
    CGColorSpaceRef srgbColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (srgbColorSpace != nullptr) {
        layer.colorspace = srgbColorSpace;
        CGColorSpaceRelease(srgbColorSpace);
    }
}

// Ensures drawData->DisplaySize * drawData->FramebufferScale matches the actual Metal drawable
// texture bounds so ImGui_ImplMetal_RenderDrawData() can never submit an out-of-bounds
// MTLScissorRect during Retina (2x) <-> 1x monitor transitions or live resizes (C5-002).
void reconcileDrawDataForTexture(ImDrawData* drawData, id<MTLTexture> texture) noexcept {
    if (drawData == nullptr || texture == nil) {
        return;
    }
    const NSUInteger texW = texture.width;
    const NSUInteger texH = texture.height;
    constexpr auto kMaxIntU = static_cast<NSUInteger>(std::numeric_limits<int>::max());
    if (texW == 0u || texH == 0u || texW > kMaxIntU || texH > kMaxIntU ||
        !std::isfinite(drawData->DisplaySize.x) || !std::isfinite(drawData->DisplaySize.y) ||
        drawData->DisplaySize.x <= 0.0f || drawData->DisplaySize.y <= 0.0f) {
        return;
    }

    const int maxW = static_cast<int>(texW);
    const int maxH = static_cast<int>(texH);
    const bool scaleFinite =
        std::isfinite(drawData->FramebufferScale.x) &&
        std::isfinite(drawData->FramebufferScale.y) && drawData->FramebufferScale.x > 0.0f &&
        drawData->FramebufferScale.y > 0.0f;

    bool needsReconcile = !scaleFinite;
    if (!needsReconcile) {
        const float scaledW = drawData->DisplaySize.x * drawData->FramebufferScale.x + 0.5f;
        const float scaledH = drawData->DisplaySize.y * drawData->FramebufferScale.y + 0.5f;
        if (!std::isfinite(scaledW) || !std::isfinite(scaledH) || scaledW < 0.0f ||
            scaledH < 0.0f || scaledW > static_cast<float>(maxW) + 1.0f ||
            scaledH > static_cast<float>(maxH) + 1.0f || static_cast<int>(scaledW) != maxW ||
            static_cast<int>(scaledH) != maxH) {
            needsReconcile = true;
        }
    }

    if (needsReconcile) {
        float scaleX = static_cast<float>(texW) / drawData->DisplaySize.x;
        float scaleY = static_cast<float>(texH) / drawData->DisplaySize.y;
        while (scaleX > 0.0f &&
               static_cast<int>(drawData->DisplaySize.x * scaleX + 0.5f) > maxW) {
            scaleX = std::nextafter(scaleX, 0.0f);
        }
        while (scaleY > 0.0f &&
               static_cast<int>(drawData->DisplaySize.y * scaleY + 0.5f) > maxH) {
            scaleY = std::nextafter(scaleY, 0.0f);
        }
        drawData->FramebufferScale = ImVec2(scaleX, scaleY);
    }
}

} // namespace

struct MetalBackend::Impl {
    SDL_Window* window = nullptr;
    SDL_MetalView metalView = nullptr;
    CAMetalLayer* metalLayer = nil;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> commandQueue = nil;
    id<MTLCommandBuffer> frameCommandBuffer = nil;

    // Dear ImGui ownership tracking (C5-017)
    ImGuiContext* imguiContext = nullptr;
    bool sdl3ImGuiInitialized = false;
    bool metalImGuiInitialized = false;

    // Device capabilities
    bool hasUnifiedMemory = true;
    bool isAppleSilicon = false;
    uint32_t maxTextureSize = 8192;
    bool allowMemorylessDepth = true;
    bool frameUsedMemorylessDepth = false;
    std::shared_ptr<std::atomic<bool>> memorylessFallbackFlag =
        std::make_shared<std::atomic<bool>>(false);

    // ImGui frame descriptor backed by a tiny 1x1 BGRA8Unorm dummy texture so ImGui_ImplMetal
    // always observes a valid framebuffer pixel format even before nextDrawable() or when occluded.
    id<MTLTexture> imguiDummyTexture = nil;
    MTLRenderPassDescriptor* imguiFrameRpd = nil;

    // Viewport render pipelines & state objects
    id<MTLRenderPipelineState> meshPipeline = nil;
    id<MTLRenderPipelineState> meshBlendPipeline = nil;
    id<MTLRenderPipelineState> linePipeline = nil;
    id<MTLRenderPipelineState> thickLinePipeline = nil;
    id<MTLDepthStencilState> depthLessWrite = nil;
    id<MTLDepthStencilState> depthLessReadOnly = nil;
    id<MTLDepthStencilState> depthLessEqualWrite = nil;
    id<MTLDepthStencilState> depthDisabled = nil;
    id<MTLSamplerState> albedoSampler = nil;
    id<MTLTexture> whiteFallbackTexture = nil;

    // Static canonical unit primitives, offscreen viewport targets, and dynamic caches
    std::array<MetalMeshBuffers, kPrimitiveMeshCount> primitiveMeshes{};
    std::array<MetalOffscreenTarget, kViewportSlotCount> viewportTargets{};
    std::unordered_map<uint64_t, CachedMetalMesh> meshCache;
    std::unordered_map<uint64_t, CachedMetalTexture> textureCache;
    std::unordered_map<uint32_t, MetalImageSlot> imageSlots;
    std::unordered_set<ImGuiID> renderedSecondaryViewports;

    // Persistent CPU draw list reused across viewports/frames to avoid heap churn
    ViewportDrawList drawList;

    // Per-slot frame synchronization, dynamic line arenas, retirement lists & async blit tracking
    std::array<FrameSyncSlot, kMaxFramesInFlight> frames{};
    NSMutableArray<id>* pendingRetiredObjects = nil;
    dispatch_group_t asyncBlitGroup = nil;
    uint32_t frameSlot = 0;
    bool inFrame = false;
    bool firstFrame = true;
    bool initialized = false;

    void retireObject(id obj) {
        if (obj == nil) {
            return;
        }
        if (inFrame) {
            FrameSyncSlot& slot = frames[frameSlot];
            if (slot.retiredObjects != nil) {
                [slot.retiredObjects addObject:obj];
            }
        } else if (pendingRetiredObjects != nil) {
            [pendingRetiredObjects addObject:obj];
        }
    }

    void retireImageSlot(MetalImageSlot& slot) {
        for (auto& tex : slot.textures) {
            retireObject(tex);
            tex = nil;
        }
        slot = MetalImageSlot{};
    }

    [[nodiscard]] size_t maxBufferBytes() const noexcept {
        if (device == nil) {
            return 0u;
        }
        if (@available(macOS 10.14, *)) {
            return static_cast<size_t>([device maxBufferLength]);
        }
        return 256u * 1024u * 1024u;
    }

    [[nodiscard]] MTLResourceOptions staticBufferStorageOptions() const noexcept {
        if (hasUnifiedMemory) {
            return MTLResourceStorageModeShared;
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        // Discrete Intel/AMD Macs require Managed storage for CPU-uploaded static GPU buffers.
        return MTLResourceStorageModeManaged;
#pragma clang diagnostic pop
    }

    [[nodiscard]] MTLStorageMode cpuTextureStorageMode() const noexcept {
        // Only Apple Silicon supports MTLStorageModeShared for 2D textures on macOS; both Intel
        // integrated GPUs (even when hasUnifiedMemory == YES) and discrete AMD GPUs require
        // MTLStorageModeManaged (C5-015).
        if (isAppleSilicon) {
            return MTLStorageModeShared;
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        return MTLStorageModeManaged;
#pragma clang diagnostic pop
    }

    [[nodiscard]] id<MTLCommandBuffer> ensureFrameCommandBuffer() {
        if (frameCommandBuffer == nil && commandQueue != nil) {
            frameCommandBuffer = [commandQueue commandBuffer];
        }
        return frameCommandBuffer;
    }

    void commitAsyncBlitCommandBuffer(id<MTLCommandBuffer> cmd, id retainedResource,
                                      const char* label) {
        if (cmd == nil) {
            return;
        }
        dispatch_group_t group = asyncBlitGroup;
        if (group != nil) {
            dispatch_group_enter(group);
        }
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> completedCmd) {
            @autoreleasepool {
                (void)retainedResource;
                logCommandBufferErrorIfAny(completedCmd, label);
                if (group != nil) {
                    dispatch_group_leave(group);
                }
            }
        }];
        [cmd commit];
    }

    [[nodiscard]] bool encodeGenerateMipmapsAsync(id<MTLTexture> texture) {
        if (texture == nil || texture.mipmapLevelCount <= 1u) {
            return true;
        }
        if (commandQueue == nil) {
            core::logWarn("Metal", "Cannot generate mipmaps: Metal command queue is null");
            return false;
        }

        if (inFrame) {
            id<MTLCommandBuffer> cmd = ensureFrameCommandBuffer();
            if (cmd == nil) {
                core::logWarn("Metal",
                              "Failed to create Metal command buffer for mipmap generation");
                return false;
            }
            ScopedBlitEncoder blit{[cmd blitCommandEncoder]};
            if (blit.encoder == nil) {
                core::logWarn("Metal",
                              "Failed to create Metal blit command encoder for mipmap generation");
                return false;
            }
            [blit.encoder generateMipmapsForTexture:texture];
            blit.end();
            return true;
        }

        id<MTLCommandBuffer> blitCmd = [commandQueue commandBuffer];
        if (blitCmd == nil) {
            core::logWarn("Metal",
                          "Failed to create async Metal command buffer for mipmap generation");
            return false;
        }
        ScopedBlitEncoder blit{[blitCmd blitCommandEncoder]};
        if (blit.encoder == nil) {
            core::logWarn("Metal",
                          "Failed to create async Metal blit encoder for mipmap generation");
            return false;
        }
        [blit.encoder generateMipmapsForTexture:texture];
        blit.end();
        commitAsyncBlitCommandBuffer(blitCmd, texture, "Mipmap generation");
        return true;
    }

    [[nodiscard]] bool allocateImageSlot(MetalImageSlot& slot, uint32_t uploadWidth,
                                         uint32_t uploadHeight, size_t singleImageBytes) {
        slot = MetalImageSlot{};
        if (device == nil || uploadWidth == 0u || uploadHeight == 0u) {
            return false;
        }

        const uint32_t desiredRing =
            (singleImageBytes <= kMaxRingBufferedImageBytes) ? kMaxFramesInFlight : 1u;

        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:uploadWidth
                                                              height:uploadHeight
                                                           mipmapped:YES];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;

        uint32_t allocated = 0u;
        for (uint32_t i = 0; i < desiredRing; ++i) {
            id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
            if (tex == nil) {
                if (i == 0u) {
                    core::logError("Metal", "Failed to allocate Metal image display texture");
                    return false;
                }
                core::logWarn("Metal",
                              "GPU memory constrained; reducing image ring buffer depth to " +
                                  std::to_string(allocated));
                break;
            }
            slot.textures[allocated++] = tex;
        }

        slot.ringCount = allocated;
        slot.activeIndex = 0u;
        slot.hasValidContent = false;
        slot.width = uploadWidth;
        slot.height = uploadHeight;
        return allocated > 0u;
    }

    [[nodiscard]] MetalMeshBuffers uploadMeshBuffers(std::span<const ViewportMeshVertex> vertices,
                                                     std::span<const uint32_t> indices) {
        MetalMeshBuffers result{};
        if (device == nil || vertices.empty() || indices.empty()) {
            return result;
        }

        if (vertices.size() > std::numeric_limits<size_t>::max() / sizeof(ViewportMeshVertex) ||
            indices.size() > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            core::logWarn("Metal", "Skipping mesh upload: buffer byte size overflow");
            return result;
        }

        const size_t vertexBytes = vertices.size() * sizeof(ViewportMeshVertex);
        const size_t indexBytes = indices.size() * sizeof(uint32_t);
        const size_t maxBuf = maxBufferBytes();
        if (vertexBytes == 0u || indexBytes == 0u || vertexBytes > maxBuf || indexBytes > maxBuf) {
            core::logWarn("Metal", "Skipping mesh upload: buffer size exceeds maxBufferLength");
            return result;
        }

        const MTLResourceOptions opts = staticBufferStorageOptions();
        id<MTLBuffer> vbuf = [device newBufferWithBytes:vertices.data()
                                                 length:vertexBytes
                                                options:opts];
        id<MTLBuffer> ibuf = [device newBufferWithBytes:indices.data()
                                                 length:indexBytes
                                                options:opts];
        if (vbuf == nil || ibuf == nil) {
            return result;
        }

        result.vertexBuffer = vbuf;
        result.indexBuffer = ibuf;
        result.indexCount = static_cast<uint32_t>(indices.size());
        return result;
    }

    [[nodiscard]] core::Result<void> ensureOffscreenTarget(MetalOffscreenTarget& target,
                                                           uint32_t width, uint32_t height) {
        if (allowMemorylessDepth && memorylessFallbackFlag &&
            memorylessFallbackFlag->load(std::memory_order_relaxed)) {
            core::logWarn("Metal",
                          "Disabling memoryless offscreen depth after GPU command buffer error; "
                          "falling back to MTLStorageModePrivate");
            allowMemorylessDepth = false;
        }

        if (target.valid() && target.width == width && target.height == height &&
            (!target.depthIsMemoryless || allowMemorylessDepth)) {
            return core::Result<void>::ok();
        }

        // Keep prior textures alive until all in-flight command buffers referencing them finish.
        retireObject(target.colorTexture);
        retireObject(target.depthTexture);
        target = MetalOffscreenTarget{};

        MTLTextureDescriptor* colorDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        colorDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        colorDesc.storageMode = MTLStorageModePrivate;

        id<MTLTexture> colorTex = [device newTextureWithDescriptor:colorDesc];
        if (colorTex == nil) {
            return core::Result<void>::err("Metal failed to allocate offscreen color texture");
        }

        MTLTextureDescriptor* depthDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        depthDesc.usage = MTLTextureUsageRenderTarget;

        id<MTLTexture> depthTex = nil;
        bool usedMemoryless = false;
        if (isAppleSilicon && allowMemorylessDepth) {
            if (@available(macOS 11.0, *)) {
                depthDesc.storageMode = MTLStorageModeMemoryless;
                depthTex = [device newTextureWithDescriptor:depthDesc];
                usedMemoryless = (depthTex != nil);
                if (depthTex == nil) {
                    core::logWarn(
                        "Metal",
                        "Memoryless offscreen depth allocation failed; falling back to Private");
                    allowMemorylessDepth = false;
                }
            }
        }
        if (depthTex == nil) {
            depthDesc.storageMode = MTLStorageModePrivate;
            depthTex = [device newTextureWithDescriptor:depthDesc];
        }
        if (depthTex == nil) {
            return core::Result<void>::err("Metal failed to allocate offscreen depth texture");
        }

        target.colorTexture = colorTex;
        target.depthTexture = depthTex;
        target.width = width;
        target.height = height;
        target.depthIsMemoryless = usedMemoryless;
        return core::Result<void>::ok();
    }

    [[nodiscard]] LineArenaSlice uploadLinesToFrameArena(std::span<const LineVertex> lines) {
        if (lines.empty() || device == nil) {
            return {};
        }

        if (lines.size() > std::numeric_limits<size_t>::max() / sizeof(LineVertex)) {
            core::logError("Metal", "Dynamic line vertex upload byte size overflowed");
            return {};
        }
        const size_t bytesNeeded = lines.size() * sizeof(LineVertex);
        const size_t maxBuf = maxBufferBytes();
        if (bytesNeeded == 0u || bytesNeeded > maxBuf) {
            core::logError("Metal", "Dynamic line vertex upload exceeds Metal maxBufferLength");
            return {};
        }

        FrameSyncSlot& slot = frames[frameSlot];
        size_t offset = 0u;
        const bool offsetValid = checkedAlignUp(slot.lineArenaOffset, kArenaAlignment, offset);
        const bool fitsInCurrent = offsetValid && slot.lineArena != nil &&
                                   offset <= slot.lineArenaCapacity &&
                                   bytesNeeded <= (slot.lineArenaCapacity - offset);

        if (!fitsInCurrent) {
            // Earlier draw calls in this same frame may still reference the previous arena buffer.
            retireObject(slot.lineArena);
            const size_t doubled =
                (slot.lineArenaCapacity <= std::numeric_limits<size_t>::max() / 2u)
                    ? std::max(kInitialLineArenaBytes, slot.lineArenaCapacity * 2u)
                    : maxBuf;
            const size_t rawCap = std::min(std::max(bytesNeeded, doubled), maxBuf);
            size_t newCap = rawCap;
            if (!checkedAlignUp(rawCap, kArenaAlignment, newCap) || newCap > maxBuf) {
                newCap = std::min(maxBuf, std::max(bytesNeeded, rawCap));
            }
            if (bytesNeeded > newCap) {
                core::logError("Metal", "Failed to size dynamic line arena within maxBufferLength");
                return {};
            }

            id<MTLBuffer> newBuf = [device newBufferWithLength:newCap
                                                       options:MTLResourceStorageModeShared];
            if (newBuf == nil) {
                core::logError("Metal", "Failed to grow per-frame dynamic line vertex arena");
                return {};
            }
            slot.lineArena = newBuf;
            slot.lineArenaCapacity = newCap;
            slot.lineArenaOffset = 0;
            offset = 0;
        }

        auto* dst = static_cast<uint8_t*>(slot.lineArena.contents) + offset;
        std::memcpy(dst, lines.data(), bytesNeeded);
        slot.lineArenaOffset = offset + bytesNeeded;
        return LineArenaSlice{slot.lineArena, offset};
    }

    void drawLines(id<MTLRenderCommandEncoder> encoder, const glm::mat4& viewProj,
                   std::span<const LineVertex> lines, id<MTLDepthStencilState> depthState) {
        const size_t vertexCount = (lines.size() / 2u) * 2u;
        if (vertexCount == 0u || linePipeline == nil) {
            return;
        }

        const LineArenaSlice slice = uploadLinesToFrameArena(lines.subspan(0, vertexCount));
        if (slice.buffer == nil) {
            return;
        }

        MetalLineUniforms uniforms{};
        copyMat4(uniforms.viewProj, viewProj);

        [encoder setRenderPipelineState:linePipeline];
        [encoder setDepthStencilState:depthState];
        [encoder setVertexBuffer:slice.buffer offset:slice.offset atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:vertexCount];
    }

    void drawThickLines(id<MTLRenderCommandEncoder> encoder, const glm::mat4& viewProj,
                        std::span<const LineVertex> lines, uint32_t viewportWidth,
                        uint32_t viewportHeight, float lineWidthPx) {
        const size_t segmentCount = lines.size() / 2u;
        if (segmentCount == 0u || thickLinePipeline == nil || viewportWidth == 0u ||
            viewportHeight == 0u) {
            return;
        }

        const LineArenaSlice slice = uploadLinesToFrameArena(lines.subspan(0, segmentCount * 2u));
        if (slice.buffer == nil) {
            return;
        }

        MetalThickLineUniforms uniforms{};
        copyMat4(uniforms.viewProj, viewProj);
        uniforms.viewportSize[0] = static_cast<float>(viewportWidth);
        uniforms.viewportSize[1] = static_cast<float>(viewportHeight);
        uniforms.lineWidthPx = lineWidthPx;
        uniforms.pad = 0.0f;

        [encoder setRenderPipelineState:thickLinePipeline];
        [encoder setDepthStencilState:depthLessEqualWrite];
        [encoder setVertexBuffer:slice.buffer offset:slice.offset atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip
                    vertexStart:0
                    vertexCount:4
                  instanceCount:segmentCount];
    }

    [[nodiscard]] const CachedMetalMesh*
    findCachedMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh) const noexcept {
        if (!mesh || !mesh->id.valid()) {
            return nullptr;
        }
        const auto it = meshCache.find(mesh->id.value);
        if (it == meshCache.end() || it->second.sourcePtr != mesh.get() ||
            it->second.sourceWeak.expired() || it->second.failed) {
            return nullptr;
        }
        return &it->second;
    }

    void recordMeshUploadFailure(const std::shared_ptr<const scene::TriangleMesh>& mesh) noexcept {
        if (!mesh || !mesh->id.valid()) {
            return;
        }
        try {
            CachedMetalMesh& cached = meshCache[mesh->id.value];
            retireObject(cached.buffers.vertexBuffer);
            retireObject(cached.buffers.indexBuffer);
            cached.buffers = MetalMeshBuffers{};
            cached.sourcePtr = mesh.get();
            cached.sourceWeak = mesh;
            cached.failed = true;
        } catch (const std::bad_alloc&) {
            // Best-effort tombstone under host OOM.
        }
    }

    [[nodiscard]] const CachedMetalMesh*
    getOrUploadMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh) {
        if (!mesh || !mesh->id.valid() || mesh->empty()) {
            return nullptr;
        }

        const uint64_t key = mesh->id.value;
        if (const auto it = meshCache.find(key); it != meshCache.end() &&
                                                 it->second.sourcePtr == mesh.get() &&
                                                 !it->second.sourceWeak.expired()) {
            return it->second.failed ? nullptr : &it->second;
        }

        try {
            const size_t vertexCount = mesh->positions.size();
            const size_t rawIndexCount = (mesh->indices.size() / 3u) * 3u;
            if (vertexCount == 0u || rawIndexCount == 0u) {
                recordMeshUploadFailure(mesh);
                return nullptr;
            }

            bool indicesInRange = true;
            for (size_t i = 0; i < rawIndexCount; ++i) {
                if (mesh->indices[i] >= vertexCount) {
                    indicesInRange = false;
                    break;
                }
            }

            std::vector<uint32_t> sanitizedIndices;
            const uint32_t* indexData = mesh->indices.data();
            size_t indexCount = rawIndexCount;
            if (!indicesInRange) {
                sanitizedIndices.reserve(rawIndexCount);
                for (size_t i = 0; i < rawIndexCount; i += 3u) {
                    const uint32_t i0 = mesh->indices[i];
                    const uint32_t i1 = mesh->indices[i + 1u];
                    const uint32_t i2 = mesh->indices[i + 2u];
                    if (i0 < vertexCount && i1 < vertexCount && i2 < vertexCount) {
                        sanitizedIndices.push_back(i0);
                        sanitizedIndices.push_back(i1);
                        sanitizedIndices.push_back(i2);
                    }
                }
                if (sanitizedIndices.empty()) {
                    recordMeshUploadFailure(mesh);
                    return nullptr;
                }
                indexData = sanitizedIndices.data();
                indexCount = sanitizedIndices.size();
            }

            if (indexCount > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                core::logWarn("Metal", "Skipping TriangleMesh exceeding 32-bit index count limit");
                recordMeshUploadFailure(mesh);
                return nullptr;
            }

            const bool hasNormals = (mesh->normals.size() == vertexCount);
            const bool hasUvs = (mesh->texCoords.size() == vertexCount);
            std::vector<ViewportMeshVertex> vertices(vertexCount);
            for (size_t i = 0; i < vertexCount; ++i) {
                vertices[i] = ViewportMeshVertex{
                    mesh->positions[i],
                    hasNormals ? mesh->normals[i] : glm::vec3{0.0f, 1.0f, 0.0f},
                    hasUvs ? mesh->texCoords[i] : glm::vec2{0.0f, 0.0f},
                };
            }

            MetalMeshBuffers uploaded =
                uploadMeshBuffers(vertices, std::span<const uint32_t>(indexData, indexCount));
            if (!uploaded.valid()) {
                core::logWarn("Metal", "Failed to upload TriangleMesh buffers to Metal");
                recordMeshUploadFailure(mesh);
                return nullptr;
            }

            CachedMetalMesh& cached = meshCache[key];
            retireObject(cached.buffers.vertexBuffer);
            retireObject(cached.buffers.indexBuffer);
            cached.buffers = std::move(uploaded);
            cached.sourcePtr = mesh.get();
            cached.sourceWeak = mesh;
            cached.failed = false;
            return &cached;
        } catch (const std::bad_alloc&) {
            core::logWarn("Metal", "Out of host memory preparing TriangleMesh buffers for Metal");
            recordMeshUploadFailure(mesh);
            return nullptr;
        }
    }

    [[nodiscard]] const CachedMetalTexture*
    findCachedTexture(const std::shared_ptr<const scene::Texture>& texture) const noexcept {
        if (!texture || !texture->id.valid()) {
            return nullptr;
        }
        const auto it = textureCache.find(texture->id.value);
        if (it == textureCache.end() || it->second.sourcePtr != texture.get() ||
            it->second.sourceWeak.expired() || it->second.failed) {
            return nullptr;
        }
        return &it->second;
    }

    void recordTextureUploadFailure(const std::shared_ptr<const scene::Texture>& texture) noexcept {
        if (!texture || !texture->id.valid()) {
            return;
        }
        try {
            CachedMetalTexture& cached = textureCache[texture->id.value];
            retireObject(cached.texture);
            cached.texture = nil;
            cached.sourcePtr = texture.get();
            cached.sourceWeak = texture;
            cached.isSrgb = false;
            cached.failed = true;
        } catch (const std::bad_alloc&) {
            // Best-effort tombstone under host OOM.
        }
    }

    [[nodiscard]] const CachedMetalTexture*
    getOrUploadTexture(const std::shared_ptr<const scene::Texture>& texture) {
        if (!texture || !texture->id.valid() || !texture->valid() || texture->isHdr()) {
            return nullptr;
        }

        const uint64_t key = texture->id.value;
        if (const auto it = textureCache.find(key); it != textureCache.end() &&
                                                    it->second.sourcePtr == texture.get() &&
                                                    !it->second.sourceWeak.expired()) {
            return it->second.failed ? nullptr : &it->second;
        }

        const uint32_t width = texture->width;
        const uint32_t height = texture->height;
        size_t expectedBytes = 0u;
        if (!checkedRgba8ByteSize(width, height, expectedBytes) ||
            texture->rgba8.size() < expectedBytes) {
            core::logWarn("Metal",
                          "Skipping Metal albedo texture with invalid dimensions or buffer size");
            recordTextureUploadFailure(texture);
            return nullptr;
        }

        try {
            const TextureDimensions clamped =
                computeClampedTextureSize(width, height, maxTextureSize);
            const uint32_t uploadWidth = clamped.width;
            const uint32_t uploadHeight = clamped.height;
            size_t uploadBytes = 0u;
            if (!checkedRgba8ByteSize(uploadWidth, uploadHeight, uploadBytes)) {
                core::logWarn("Metal", "Clamped Metal albedo texture dimensions overflowed");
                recordTextureUploadFailure(texture);
                return nullptr;
            }

            std::vector<uint8_t> previewBuf;
            const uint8_t* uploadData = texture->rgba8.data();
            if (uploadWidth != width || uploadHeight != height) {
                previewBuf =
                    downsampleRgba8Area(texture->rgba8, width, height, uploadWidth, uploadHeight);
                if (previewBuf.empty() || previewBuf.size() < uploadBytes) {
                    core::logWarn("Metal",
                                  "downsampleRgba8Area failed for Metal albedo texture upload");
                    recordTextureUploadFailure(texture);
                    return nullptr;
                }
                uploadData = previewBuf.data();
            }

            const bool isSrgb = (texture->colorSpace == scene::TextureColorSpace::Srgb);
            const MTLPixelFormat pixelFormat =
                isSrgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;

            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                                   width:uploadWidth
                                                                  height:uploadHeight
                                                               mipmapped:YES];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = cpuTextureStorageMode();

            id<MTLTexture> mtlTex = [device newTextureWithDescriptor:desc];
            if (mtlTex == nil) {
                core::logWarn("Metal", "Failed to allocate Metal albedo texture");
                recordTextureUploadFailure(texture);
                return nullptr;
            }

            [mtlTex replaceRegion:MTLRegionMake2D(0, 0, uploadWidth, uploadHeight)
                      mipmapLevel:0
                        withBytes:uploadData
                      bytesPerRow:static_cast<NSUInteger>(uploadWidth) * 4u];
            if (!encodeGenerateMipmapsAsync(mtlTex)) {
                core::logWarn("Metal", "Failed to encode async mipmap generation for albedo");
                retireObject(mtlTex);
                recordTextureUploadFailure(texture);
                return nullptr;
            }

            CachedMetalTexture& cached = textureCache[key];
            retireObject(cached.texture);
            cached.texture = mtlTex;
            cached.sourcePtr = texture.get();
            cached.sourceWeak = texture;
            cached.isSrgb = isSrgb;
            cached.failed = false;
            return &cached;
        } catch (const std::bad_alloc&) {
            core::logWarn("Metal", "Out of host memory preparing albedo texture for Metal");
            recordTextureUploadFailure(texture);
            return nullptr;
        }
    }

    void pruneMeshCache(const scene::Scene& scene) {
        // Always reclaim GPU buffers whose source TriangleMesh has no live owners anywhere.
        for (auto it = meshCache.begin(); it != meshCache.end();) {
            if (it->second.sourceWeak.expired()) {
                retireObject(it->second.buffers.vertexBuffer);
                retireObject(it->second.buffers.indexBuffer);
                it = meshCache.erase(it);
            } else {
                ++it;
            }
        }

        const auto& meshes = scene.meshes();
        if (meshCache.size() <= meshes.size() + kCachePruneSlack) {
            return;
        }

        std::unordered_map<uint64_t, const scene::TriangleMesh*> liveMeshes;
        liveMeshes.reserve(meshes.size());
        for (const auto& mesh : meshes) {
            if (mesh) {
                liveMeshes.emplace(mesh->id.value, mesh.get());
            }
        }

        for (auto it = meshCache.begin(); it != meshCache.end();) {
            const auto liveIt = liveMeshes.find(it->first);
            if (liveIt == liveMeshes.end() || liveIt->second != it->second.sourcePtr) {
                retireObject(it->second.buffers.vertexBuffer);
                retireObject(it->second.buffers.indexBuffer);
                it = meshCache.erase(it);
            } else {
                ++it;
            }
        }
    }

    void pruneTextureCache(const scene::Scene& scene) {
        for (auto it = textureCache.begin(); it != textureCache.end();) {
            if (it->second.sourceWeak.expired()) {
                retireObject(it->second.texture);
                it = textureCache.erase(it);
            } else {
                ++it;
            }
        }

        const auto& textures = scene.textures();
        if (textureCache.size() <= textures.size() + kCachePruneSlack) {
            return;
        }

        std::unordered_map<uint64_t, const scene::Texture*> liveTextures;
        liveTextures.reserve(textures.size());
        for (const auto& texture : textures) {
            if (texture) {
                liveTextures.emplace(texture->id.value, texture.get());
            }
        }

        for (auto it = textureCache.begin(); it != textureCache.end();) {
            const auto liveIt = liveTextures.find(it->first);
            if (liveIt == liveTextures.end() || liveIt->second != it->second.sourcePtr) {
                retireObject(it->second.texture);
                it = textureCache.erase(it);
            } else {
                ++it;
            }
        }
    }

    [[nodiscard]] core::Result<void> buildPipelinesAndStates() {
        NSError* error = nil;
        const std::string shaderSrc = metalViewportShaderSource();
        NSString* source = [NSString stringWithUTF8String:shaderSrc.c_str()];
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            return core::Result<void>::err("Failed to compile Metal viewport shaders: " +
                                           formatNsError(error));
        }

        id<MTLFunction> meshVertFn = [library newFunctionWithName:@"meshVertexMain"];
        id<MTLFunction> meshFragFn = [library newFunctionWithName:@"meshFragmentMain"];
        id<MTLFunction> lineVertFn = [library newFunctionWithName:@"lineVertexMain"];
        id<MTLFunction> lineFragFn = [library newFunctionWithName:@"lineFragmentMain"];
        id<MTLFunction> thickLineVertFn = [library newFunctionWithName:@"thickLineVertexMain"];
        if (meshVertFn == nil || meshFragFn == nil || lineVertFn == nil || lineFragFn == nil ||
            thickLineVertFn == nil) {
            return core::Result<void>::err(
                "Missing expected Metal viewport shader entry point(s)");
        }

        // 1. Shaded / Wireframe 3D Mesh pipeline
        MTLVertexDescriptor* meshVtxDesc = [MTLVertexDescriptor vertexDescriptor];
        meshVtxDesc.attributes[0].format = MTLVertexFormatFloat3;
        meshVtxDesc.attributes[0].offset = offsetof(ViewportMeshVertex, pos);
        meshVtxDesc.attributes[0].bufferIndex = 0;
        meshVtxDesc.attributes[1].format = MTLVertexFormatFloat3;
        meshVtxDesc.attributes[1].offset = offsetof(ViewportMeshVertex, normal);
        meshVtxDesc.attributes[1].bufferIndex = 0;
        meshVtxDesc.attributes[2].format = MTLVertexFormatFloat2;
        meshVtxDesc.attributes[2].offset = offsetof(ViewportMeshVertex, uv);
        meshVtxDesc.attributes[2].bufferIndex = 0;
        meshVtxDesc.layouts[0].stride = sizeof(ViewportMeshVertex);
        meshVtxDesc.layouts[0].stepRate = 1;
        meshVtxDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

        MTLRenderPipelineDescriptor* meshPipeDesc = [[MTLRenderPipelineDescriptor alloc] init];
        meshPipeDesc.vertexFunction = meshVertFn;
        meshPipeDesc.fragmentFunction = meshFragFn;
        meshPipeDesc.vertexDescriptor = meshVtxDesc;
        meshPipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        meshPipeDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

        meshPipeline = [device newRenderPipelineStateWithDescriptor:meshPipeDesc error:&error];
        if (meshPipeline == nil) {
            return core::Result<void>::err("Failed to create Metal mesh render pipeline: " +
                                           formatNsError(error));
        }

        // 1b. Alpha-blended Shaded 3D Mesh pipeline (AlphaMode::Blend preview)
        meshPipeDesc.colorAttachments[0].blendingEnabled = YES;
        meshPipeDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        meshPipeDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        meshPipeDesc.colorAttachments[0].destinationRGBBlendFactor =
            MTLBlendFactorOneMinusSourceAlpha;
        meshPipeDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        meshPipeDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
        meshPipeDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;

        meshBlendPipeline = [device newRenderPipelineStateWithDescriptor:meshPipeDesc
                                                                   error:&error];
        if (meshBlendPipeline == nil) {
            return core::Result<void>::err(
                "Failed to create Metal blended mesh render pipeline: " + formatNsError(error));
        }

        // 2. Thin Line pipeline
        MTLVertexDescriptor* lineVtxDesc = [MTLVertexDescriptor vertexDescriptor];
        lineVtxDesc.attributes[0].format = MTLVertexFormatFloat3;
        lineVtxDesc.attributes[0].offset = offsetof(LineVertex, position);
        lineVtxDesc.attributes[0].bufferIndex = 0;
        lineVtxDesc.attributes[1].format = MTLVertexFormatFloat3;
        lineVtxDesc.attributes[1].offset = offsetof(LineVertex, color);
        lineVtxDesc.attributes[1].bufferIndex = 0;
        lineVtxDesc.layouts[0].stride = sizeof(LineVertex);
        lineVtxDesc.layouts[0].stepRate = 1;
        lineVtxDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

        MTLRenderPipelineDescriptor* linePipeDesc = [[MTLRenderPipelineDescriptor alloc] init];
        linePipeDesc.vertexFunction = lineVertFn;
        linePipeDesc.fragmentFunction = lineFragFn;
        linePipeDesc.vertexDescriptor = lineVtxDesc;
        linePipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        linePipeDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

        linePipeline = [device newRenderPipelineStateWithDescriptor:linePipeDesc error:&error];
        if (linePipeline == nil) {
            return core::Result<void>::err("Failed to create Metal thin line render pipeline: " +
                                           formatNsError(error));
        }

        // 3. Thick Selection Cage Line pipeline (vertex-pulling quad expansion)
        MTLRenderPipelineDescriptor* thickPipeDesc = [[MTLRenderPipelineDescriptor alloc] init];
        thickPipeDesc.vertexFunction = thickLineVertFn;
        thickPipeDesc.fragmentFunction = lineFragFn;
        thickPipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        thickPipeDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

        thickLinePipeline = [device newRenderPipelineStateWithDescriptor:thickPipeDesc
                                                                   error:&error];
        if (thickLinePipeline == nil) {
            return core::Result<void>::err("Failed to create Metal thick line render pipeline: " +
                                           formatNsError(error));
        }

        // Depth-stencil states
        MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
        dsDesc.depthCompareFunction = MTLCompareFunctionLess;
        dsDesc.depthWriteEnabled = YES;
        depthLessWrite = [device newDepthStencilStateWithDescriptor:dsDesc];

        dsDesc.depthCompareFunction = MTLCompareFunctionLess;
        dsDesc.depthWriteEnabled = NO;
        depthLessReadOnly = [device newDepthStencilStateWithDescriptor:dsDesc];

        dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsDesc.depthWriteEnabled = YES;
        depthLessEqualWrite = [device newDepthStencilStateWithDescriptor:dsDesc];

        dsDesc.depthCompareFunction = MTLCompareFunctionAlways;
        dsDesc.depthWriteEnabled = NO;
        depthDisabled = [device newDepthStencilStateWithDescriptor:dsDesc];

        if (depthLessWrite == nil || depthLessReadOnly == nil || depthLessEqualWrite == nil ||
            depthDisabled == nil) {
            return core::Result<void>::err("Failed to create Metal depth-stencil states");
        }

        // Trilinear repeating sampler for mesh albedo textures
        MTLSamplerDescriptor* samplerDesc = [[MTLSamplerDescriptor alloc] init];
        samplerDesc.minFilter = MTLSamplerMinMagFilterLinear;
        samplerDesc.magFilter = MTLSamplerMinMagFilterLinear;
        samplerDesc.mipFilter = MTLSamplerMipFilterLinear;
        samplerDesc.sAddressMode = MTLSamplerAddressModeRepeat;
        samplerDesc.tAddressMode = MTLSamplerAddressModeRepeat;
        albedoSampler = [device newSamplerStateWithDescriptor:samplerDesc];
        if (albedoSampler == nil) {
            return core::Result<void>::err("Failed to create Metal albedo sampler state");
        }

        // 1x1 white fallback albedo texture (always bound at texture(0) for clean Metal validation)
        MTLTextureDescriptor* whiteDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:1
                                                              height:1
                                                           mipmapped:NO];
        whiteDesc.usage = MTLTextureUsageShaderRead;
        whiteDesc.storageMode = cpuTextureStorageMode();
        whiteFallbackTexture = [device newTextureWithDescriptor:whiteDesc];
        if (whiteFallbackTexture == nil) {
            return core::Result<void>::err("Failed to create Metal fallback albedo texture");
        }
        const uint8_t kWhitePixel[4] = {255u, 255u, 255u, 255u};
        [whiteFallbackTexture replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                mipmapLevel:0
                                  withBytes:kWhitePixel
                                bytesPerRow:4];

        // 1x1 BGRA8Unorm dummy texture backing ImGui_ImplMetal_NewFrame's render pass descriptor
        MTLTextureDescriptor* dummyDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:1
                                                              height:1
                                                           mipmapped:NO];
        dummyDesc.usage = MTLTextureUsageRenderTarget;
        dummyDesc.storageMode = MTLStorageModePrivate;
        imguiDummyTexture = [device newTextureWithDescriptor:dummyDesc];
        if (imguiDummyTexture == nil) {
            return core::Result<void>::err("Failed to create Metal ImGui descriptor dummy texture");
        }
        imguiFrameRpd = [[MTLRenderPassDescriptor alloc] init];
        imguiFrameRpd.colorAttachments[0].texture = imguiDummyTexture;

        return core::Result<void>::ok();
    }

    [[nodiscard]] core::Result<void> uploadCanonicalPrimitives() {
        constexpr std::array<scene::PrimitiveType, kPrimitiveMeshCount> kPrimitives = {
            scene::PrimitiveType::Sphere, scene::PrimitiveType::Box,
            scene::PrimitiveType::Cylinder, scene::PrimitiveType::Cone,
            scene::PrimitiveType::Plane,
        };

        try {
            for (const scene::PrimitiveType prim : kPrimitives) {
                const CpuMeshData cpu = generateUnitPrimitiveMesh(prim);
                std::vector<ViewportMeshVertex> vertices;
                vertices.reserve(cpu.vertices.size());
                for (const MeshVertex& v : cpu.vertices) {
                    vertices.push_back(
                        ViewportMeshVertex{v.position, v.normal, glm::vec2{0.0f, 0.0f}});
                }

                MetalMeshBuffers bufs = uploadMeshBuffers(vertices, cpu.indices);
                if (!bufs.valid()) {
                    return core::Result<void>::err(
                        "Failed to upload canonical unit primitive mesh to Metal");
                }
                primitiveMeshes[static_cast<size_t>(prim)] = std::move(bufs);
            }
        } catch (const std::bad_alloc&) {
            return core::Result<void>::err("Out of memory uploading canonical primitive meshes");
        }

        return core::Result<void>::ok();
    }
};

namespace {

using PlatformCreateWindowFn = void (*)(ImGuiViewport*);
using RendererCreateWindowFn = void (*)(ImGuiViewport*);
using RendererDestroyWindowFn = void (*)(ImGuiViewport*);
using RendererRenderWindowFn = void (*)(ImGuiViewport*, void*);

} // namespace

struct MetalBackend::Hooks {
    static inline MetalBackend::Impl* sActiveBackendImpl = nullptr;
    static inline PlatformCreateWindowFn sOrigPlatformCreateWindow = nullptr;
    static inline RendererCreateWindowFn sOrigRendererCreateWindow = nullptr;
    static inline RendererDestroyWindowFn sOrigRendererDestroyWindow = nullptr;
    static inline RendererRenderWindowFn sOrigRendererRenderWindow = nullptr;

    static void wrappedPlatformCreateWindow(ImGuiViewport* viewport) {
        if (sOrigPlatformCreateWindow != nullptr &&
            sOrigPlatformCreateWindow != wrappedPlatformCreateWindow) {
            sOrigPlatformCreateWindow(viewport);
        }
        if (viewport == nullptr) {
            return;
        }
        @autoreleasepool {
            configureCocoaWindowForLiveResize(getViewportCocoaWindow(viewport));
        }
    }

    static void wrappedRendererCreateWindow(ImGuiViewport* viewport) {
        if (sOrigRendererCreateWindow != nullptr &&
            sOrigRendererCreateWindow != wrappedRendererCreateWindow) {
            sOrigRendererCreateWindow(viewport);
        }
        if (viewport == nullptr) {
            return;
        }
        @autoreleasepool {
            NSWindow* nsWindow = getViewportCocoaWindow(viewport);
            NSView* contentView = (nsWindow != nil) ? [nsWindow contentView] : nil;
            if (contentView != nil && [contentView.layer isKindOfClass:[CAMetalLayer class]]) {
                configureMetalLayerSrgbColorSpace((CAMetalLayer*)contentView.layer);
                contentView.layerContentsPlacement = NSViewLayerContentsPlacementTopLeft;
            }
        }
    }

    static void wrappedRendererDestroyWindow(ImGuiViewport* viewport) {
        if (sActiveBackendImpl != nullptr && viewport != nullptr) {
            sActiveBackendImpl->renderedSecondaryViewports.erase(viewport->ID);
        }
        if (sOrigRendererDestroyWindow != nullptr &&
            sOrigRendererDestroyWindow != wrappedRendererDestroyWindow) {
            sOrigRendererDestroyWindow(viewport);
        }
    }

    // Encodes secondary Dear ImGui OS platform windows onto MetalBackend's single shared commandQueue
    // and active frameCommandBuffer so offscreen viewports, image blits, and secondary windows execute
    // in strict command-queue order with zero WAR hazards and zero per-frame UI-thread stalls (C5-003).
    static void wrappedRendererRenderWindow(ImGuiViewport* viewport, void* renderArg) {
        if (viewport == nullptr || viewport->DrawData == nullptr) {
            return;
        }
        MetalBackend::Impl* impl = sActiveBackendImpl;
        if (impl == nullptr || !impl->initialized || impl->commandQueue == nil) {
            if (sOrigRendererRenderWindow != nullptr &&
                sOrigRendererRenderWindow != wrappedRendererRenderWindow) {
                sOrigRendererRenderWindow(viewport, renderArg);
            }
            return;
        }

        @autoreleasepool {
            NSWindow* nsWindow = getViewportCocoaWindow(viewport);
            if (nsWindow == nil) {
                return;
            }
            NSView* contentView = [nsWindow contentView];
            if (contentView == nil || ![contentView.layer isKindOfClass:[CAMetalLayer class]]) {
                return;
            }

            const bool firstFrame = (impl->renderedSecondaryViewports.find(viewport->ID) ==
                                     impl->renderedSecondaryViewports.end());
            // Avoid ~1s macOS hang in -[CAMetalLayer nextDrawable] on fully occluded secondary windows
            // while always rendering the very first frame to avoid initial flicker.
            if (([nsWindow occlusionState] & NSWindowOcclusionStateVisible) == 0 && !firstFrame) {
                return;
            }

            CAMetalLayer* layer = (CAMetalLayer*)contentView.layer;
            layer.displaySyncEnabled = NO;
            if (layer.colorspace == nullptr) {
                configureMetalLayerSrgbColorSpace(layer);
            }

            const CGFloat fbScale =
                (nsWindow.backingScaleFactor > 0.0) ? nsWindow.backingScaleFactor : 1.0;
            if (layer.contentsScale != fbScale) {
                layer.contentsScale = fbScale;
            }

            const CGSize contentSize = contentView.bounds.size;
            if (contentSize.width <= 0.0 || contentSize.height <= 0.0) {
                return;
            }
            const CGSize wantSize = CGSizeMake(std::floor(contentSize.width * fbScale + 0.5),
                                               std::floor(contentSize.height * fbScale + 0.5));
            if (wantSize.width <= 0.0 || wantSize.height <= 0.0) {
                return;
            }
            if (!CGSizeEqualToSize(layer.drawableSize, wantSize)) {
                layer.drawableSize = wantSize;
            }

            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (drawable == nil || drawable.texture == nil) {
                return;
            }

            const bool useFrameCmd = impl->inFrame;
            id<MTLCommandBuffer> cmd = useFrameCmd ? impl->ensureFrameCommandBuffer()
                                                   : [impl->commandQueue commandBuffer];
            if (cmd == nil) {
                core::logError("Metal",
                               "Failed to create Metal command buffer for secondary platform window");
                return;
            }

            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = drawable.texture;
            rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.colorAttachments[0].loadAction =
                ((viewport->Flags & ImGuiViewportFlags_NoRendererClear) == 0) ? MTLLoadActionClear
                                                                              : MTLLoadActionLoad;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

            ScopedRenderEncoder renderEncoder{[cmd renderCommandEncoderWithDescriptor:rpd]};
            if (renderEncoder.encoder == nil) {
                core::logError("Metal",
                               "Failed to create Metal render encoder for secondary platform window");
                return;
            }

            ImDrawData* drawData = viewport->DrawData;
            const ImVec2 savedScale = drawData->FramebufferScale;
            reconcileDrawDataForTexture(drawData, drawable.texture);
            ImGui_ImplMetal_RenderDrawData(drawData, cmd, renderEncoder.encoder);
            drawData->FramebufferScale = savedScale;
            renderEncoder.end();

            [cmd presentDrawable:drawable];
            if (!useFrameCmd) {
                impl->commitAsyncBlitCommandBuffer(cmd, drawable, "Secondary window");
            }
            try {
                impl->renderedSecondaryViewports.insert(viewport->ID);
            } catch (const std::bad_alloc&) {
                // Non-fatal: viewport will simply be treated as first-frame on next render.
            }
        }
    }

    static void clearStaticHooks() noexcept {
        sActiveBackendImpl = nullptr;
        sOrigPlatformCreateWindow = nullptr;
        sOrigRendererCreateWindow = nullptr;
        sOrigRendererDestroyWindow = nullptr;
        sOrigRendererRenderWindow = nullptr;
    }
};

MetalBackend::MetalBackend() : m_impl(std::make_unique<Impl>()) {}

MetalBackend::~MetalBackend() {
    shutdown();
}

SDL_WindowFlags MetalBackend::requiredWindowFlags() const noexcept {
    return SDL_WINDOW_METAL;
}

core::Result<void> MetalBackend::init(SDL_Window* window) {
    if (window == nullptr) {
        return core::Result<void>::err("MetalBackend::init received null SDL_Window");
    }
    if (m_impl->initialized) {
        shutdown();
    }

    @autoreleasepool {
        m_impl->window = window;

        m_impl->device = MTLCreateSystemDefaultDevice();
        if (m_impl->device == nil) {
            shutdown();
            return core::Result<void>::err("No Apple Metal GPU device available on this Mac");
        }

        m_impl->metalView = SDL_Metal_CreateView(window);
        if (m_impl->metalView == nullptr) {
            const std::string err =
                std::string("SDL_Metal_CreateView failed: ") + SDL_GetError();
            shutdown();
            return core::Result<void>::err(err);
        }

        void* rawLayer = SDL_Metal_GetLayer(m_impl->metalView);
        if (rawLayer == nullptr) {
            shutdown();
            return core::Result<void>::err("SDL_Metal_GetLayer returned null CAMetalLayer");
        }

        m_impl->metalLayer = (__bridge CAMetalLayer*)rawLayer;
        m_impl->metalLayer.device = m_impl->device;
        m_impl->metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        // Keep TBDR lossless framebuffer compression enabled by default; requestScreenshotCapture()
        // lazily toggles framebufferOnly = NO only when rs.ui.screenshot() is used.
        m_impl->metalLayer.framebufferOnly = YES;
        m_impl->metalLayer.displaySyncEnabled = YES;
        m_impl->metalLayer.maximumDrawableCount = kMaxFramesInFlight;
        configureMetalLayerSrgbColorSpace(m_impl->metalLayer);

        configureCocoaWindowForLiveResize(getCocoaWindow(window));
        NSView* metalNsView = (__bridge NSView*)m_impl->metalView;
        if (metalNsView != nil) {
            metalNsView.layerContentsPlacement = NSViewLayerContentsPlacementTopLeft;
        }

        m_impl->commandQueue = [m_impl->device newCommandQueue];
        if (m_impl->commandQueue == nil) {
            shutdown();
            return core::Result<void>::err("Failed to create Metal command queue");
        }

        // Query Metal device capabilities
        m_impl->hasUnifiedMemory = true;
        m_impl->isAppleSilicon = false;
        m_impl->maxTextureSize = 8192u;
        m_impl->allowMemorylessDepth = true;
        if (m_impl->memorylessFallbackFlag) {
            m_impl->memorylessFallbackFlag->store(false, std::memory_order_relaxed);
        }
        if (@available(macOS 10.15, *)) {
            m_impl->hasUnifiedMemory = ([m_impl->device hasUnifiedMemory] == YES);
            m_impl->isAppleSilicon = ([m_impl->device supportsFamily:MTLGPUFamilyApple1] == YES);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            const bool supports16k =
                ([m_impl->device supportsFamily:MTLGPUFamilyApple3] == YES) ||
                ([m_impl->device supportsFamily:MTLGPUFamilyMac2] == YES);
#pragma clang diagnostic pop
            m_impl->maxTextureSize = supports16k ? 16384u : 8192u;
        }

        const std::string deviceName =
            (m_impl->device.name != nil) ? std::string{[m_impl->device.name UTF8String]}
                                         : std::string{"Unknown Metal GPU"};
        core::logInfo("Metal",
                      "Initialized Apple Metal on " + deviceName +
                          " (maxTextureSize=" + std::to_string(m_impl->maxTextureSize) +
                          ", unifiedMemory=" + (m_impl->hasUnifiedMemory ? "yes" : "no") +
                          ", appleSilicon=" + (m_impl->isAppleSilicon ? "yes" : "no") + ")");

        // Initialize shared Dear ImGui studio context + SDL3/Metal backends
        initStudioImGuiContext(window);
        m_ownsImGuiContext = true;
        m_impl->imguiContext = ImGui::GetCurrentContext();

        if (!ImGui_ImplSDL3_InitForMetal(window)) {
            shutdown();
            return core::Result<void>::err("ImGui_ImplSDL3_InitForMetal failed");
        }
        m_impl->sdl3ImGuiInitialized = true;

        if (!ImGui_ImplMetal_Init(m_impl->device)) {
            shutdown();
            return core::Result<void>::err("ImGui_ImplMetal_Init failed");
        }
        m_impl->metalImGuiInitialized = true;

        Hooks::sActiveBackendImpl = m_impl.get();
        const ImGuiIO& io = ImGui::GetIO();
        if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
            ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
            if (platformIo.Platform_CreateWindow != Hooks::wrappedPlatformCreateWindow) {
                Hooks::sOrigPlatformCreateWindow = platformIo.Platform_CreateWindow;
                platformIo.Platform_CreateWindow = Hooks::wrappedPlatformCreateWindow;
            }
            if (platformIo.Renderer_CreateWindow != Hooks::wrappedRendererCreateWindow) {
                Hooks::sOrigRendererCreateWindow = platformIo.Renderer_CreateWindow;
                platformIo.Renderer_CreateWindow = Hooks::wrappedRendererCreateWindow;
            }
            if (platformIo.Renderer_DestroyWindow != Hooks::wrappedRendererDestroyWindow) {
                Hooks::sOrigRendererDestroyWindow = platformIo.Renderer_DestroyWindow;
                platformIo.Renderer_DestroyWindow = Hooks::wrappedRendererDestroyWindow;
            }
            if (platformIo.Renderer_RenderWindow != Hooks::wrappedRendererRenderWindow) {
                Hooks::sOrigRendererRenderWindow = platformIo.Renderer_RenderWindow;
                platformIo.Renderer_RenderWindow = Hooks::wrappedRendererRenderWindow;
            }
        }

        if (const auto res = m_impl->buildPipelinesAndStates(); res.isErr()) {
            const std::string err = res.error();
            shutdown();
            return core::Result<void>::err(err);
        }

        if (const auto res = m_impl->uploadCanonicalPrimitives(); res.isErr()) {
            const std::string err = res.error();
            shutdown();
            return core::Result<void>::err(err);
        }

        // Initialize per-slot frame synchronization, async blit group, and dynamic line arenas
        m_impl->asyncBlitGroup = dispatch_group_create();
        m_impl->pendingRetiredObjects = [NSMutableArray array];
        if (m_impl->asyncBlitGroup == nil || m_impl->pendingRetiredObjects == nil) {
            shutdown();
            return core::Result<void>::err("Failed to create Metal synchronization objects");
        }

        const size_t initialArenaBytes =
            std::min(kInitialLineArenaBytes, m_impl->maxBufferBytes());
        if (initialArenaBytes == 0u) {
            shutdown();
            return core::Result<void>::err("Metal device reported zero maxBufferLength");
        }

        for (auto& frame : m_impl->frames) {
            frame.semaphore = dispatch_semaphore_create(1);
            if (frame.semaphore == nil) {
                shutdown();
                return core::Result<void>::err(
                    "Failed to create Metal per-slot dispatch semaphore");
            }
            frame.lineArena = [m_impl->device newBufferWithLength:initialArenaBytes
                                                          options:MTLResourceStorageModeShared];
            if (frame.lineArena == nil) {
                shutdown();
                return core::Result<void>::err(
                    "Failed to allocate Metal per-frame dynamic line vertex arena");
            }
            frame.lineArenaCapacity = initialArenaBytes;
            frame.lineArenaOffset = 0;
            frame.retiredObjects = [NSMutableArray array];
            frame.hadCommittedWork = false;
        }

        m_impl->frameSlot = 0;
        m_impl->inFrame = false;
        m_impl->firstFrame = true;
        m_impl->initialized = true;
        return core::Result<void>::ok();
    }
}

void MetalBackend::shutdown() {
    m_screenshotRequested = false;
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();

    if (!m_impl) {
        return;
    }

    @autoreleasepool {
        // 1. Drain all in-flight GPU work (main window, secondary platform windows, offscreen
        //    viewports, and out-of-frame async blits) and restore every per-slot semaphore to its
        //    initial count (1) BEFORE destroying platform windows, textures, or pipelines (C5-003).
        if (m_impl->inFrame) {
            if (m_impl->frameCommandBuffer != nil) {
                [m_impl->frameCommandBuffer commit];
                [m_impl->frameCommandBuffer waitUntilCompleted];
                logCommandBufferErrorIfAny(m_impl->frameCommandBuffer, "Shutdown drain");
                m_impl->frameCommandBuffer = nil;
            }
            FrameSyncSlot& activeSlot = m_impl->frames[m_impl->frameSlot];
            if (activeSlot.semaphore != nil) {
                dispatch_semaphore_signal(activeSlot.semaphore);
            }
            m_impl->inFrame = false;
        }

        for (auto& frame : m_impl->frames) {
            if (frame.semaphore != nil) {
                dispatch_semaphore_wait(frame.semaphore, DISPATCH_TIME_FOREVER);
                dispatch_semaphore_signal(frame.semaphore);
                frame.semaphore = nil;
            }
        }

        if (m_impl->asyncBlitGroup != nil) {
            dispatch_group_wait(m_impl->asyncBlitGroup, DISPATCH_TIME_FOREVER);
            m_impl->asyncBlitGroup = nil;
        }

        if (m_impl->commandQueue != nil) {
            id<MTLCommandBuffer> drainCmd = [m_impl->commandQueue commandBuffer];
            if (drainCmd != nil) {
                [drainCmd commit];
                [drainCmd waitUntilCompleted];
                logCommandBufferErrorIfAny(drainCmd, "Shutdown queue drain");
            }
        }

        // 2. Tear down Dear ImGui ONLY if this MetalBackend instance created & owns the context
        //    (C5-017a), so destroying an uninitialized MetalBackend never corrupts another active
        //    backend's Dear ImGui context.
        if (m_ownsImGuiContext) {
            if (m_impl->imguiContext != nullptr) {
                ImGuiContext* previousCtx = ImGui::GetCurrentContext();
                ImGui::SetCurrentContext(m_impl->imguiContext);
                const ImGuiIO& io = ImGui::GetIO();
                if (m_impl->sdl3ImGuiInitialized && m_impl->metalImGuiInitialized &&
                    (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
                    ImGui::DestroyPlatformWindows();
                }

                if (Hooks::sActiveBackendImpl == m_impl.get()) {
                    ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
                    if (platformIo.Platform_CreateWindow == Hooks::wrappedPlatformCreateWindow) {
                        platformIo.Platform_CreateWindow = Hooks::sOrigPlatformCreateWindow;
                    }
                    if (platformIo.Renderer_CreateWindow == Hooks::wrappedRendererCreateWindow) {
                        platformIo.Renderer_CreateWindow = Hooks::sOrigRendererCreateWindow;
                    }
                    if (platformIo.Renderer_DestroyWindow == Hooks::wrappedRendererDestroyWindow) {
                        platformIo.Renderer_DestroyWindow = Hooks::sOrigRendererDestroyWindow;
                    }
                    if (platformIo.Renderer_RenderWindow == Hooks::wrappedRendererRenderWindow) {
                        platformIo.Renderer_RenderWindow = Hooks::sOrigRendererRenderWindow;
                    }
                }

                if (m_impl->metalImGuiInitialized && io.BackendRendererUserData != nullptr) {
                    ImGui_ImplMetal_Shutdown();
                }
                if (m_impl->sdl3ImGuiInitialized && io.BackendPlatformUserData != nullptr) {
                    ImGui_ImplSDL3_Shutdown();
                }
                if (Hooks::sActiveBackendImpl == m_impl.get()) {
                    Hooks::clearStaticHooks();
                }
                ImGui::DestroyContext(m_impl->imguiContext);
                if (previousCtx != nullptr && previousCtx != m_impl->imguiContext) {
                    ImGui::SetCurrentContext(previousCtx);
                }
                m_impl->imguiContext = nullptr;
            }
            m_impl->sdl3ImGuiInitialized = false;
            m_impl->metalImGuiInitialized = false;
            m_ownsImGuiContext = false;
        } else if (Hooks::sActiveBackendImpl == m_impl.get()) {
            Hooks::clearStaticHooks();
        }

        // 3. Release all Metal caches, offscreen targets, pipelines, buffers, queue, and device.
        m_impl->meshCache.clear();
        m_impl->textureCache.clear();
        m_impl->imageSlots.clear();
        m_impl->renderedSecondaryViewports.clear();
        for (auto& target : m_impl->viewportTargets) {
            target = MetalOffscreenTarget{};
        }
        for (auto& prim : m_impl->primitiveMeshes) {
            prim = MetalMeshBuffers{};
        }
        for (auto& frame : m_impl->frames) {
            if (frame.retiredObjects != nil) {
                [frame.retiredObjects removeAllObjects];
            }
            frame = FrameSyncSlot{};
        }
        if (m_impl->pendingRetiredObjects != nil) {
            [m_impl->pendingRetiredObjects removeAllObjects];
            m_impl->pendingRetiredObjects = nil;
        }
        m_impl->drawList.clear();

        m_impl->meshPipeline = nil;
        m_impl->meshBlendPipeline = nil;
        m_impl->linePipeline = nil;
        m_impl->thickLinePipeline = nil;
        m_impl->depthLessWrite = nil;
        m_impl->depthLessReadOnly = nil;
        m_impl->depthLessEqualWrite = nil;
        m_impl->depthDisabled = nil;
        m_impl->albedoSampler = nil;
        m_impl->whiteFallbackTexture = nil;
        m_impl->imguiDummyTexture = nil;
        m_impl->imguiFrameRpd = nil;
        m_impl->commandQueue = nil;
        m_impl->metalLayer = nil;
        m_impl->device = nil;

        // 4. Destroy SDL_MetalView before the application destroys SDL_Window.
        if (m_impl->metalView != nullptr) {
            SDL_Metal_DestroyView(m_impl->metalView);
            m_impl->metalView = nullptr;
        }

        m_impl->window = nullptr;
        m_impl->frameSlot = 0;
        m_impl->frameUsedMemorylessDepth = false;
        m_impl->firstFrame = true;
        m_impl->initialized = false;
    }
}

void MetalBackend::processEvent(const SDL_Event& event) {
    if (!m_impl || !m_impl->initialized) {
        return;
    }
    ImGui_ImplSDL3_ProcessEvent(&event);
}

void MetalBackend::beginFrame() {
    if (!m_impl || !m_impl->initialized || m_impl->inFrame) {
        return;
    }

    @autoreleasepool {
        FrameSyncSlot& slot = m_impl->frames[m_impl->frameSlot];
        dispatch_semaphore_wait(slot.semaphore, DISPATCH_TIME_FOREVER);
        m_impl->inFrame = true;
        m_impl->frameUsedMemorylessDepth = false;

        // Only reset this slot's line arena and retired objects once a prior GPU command buffer
        // referencing this exact slot has completed (C5-004).
        if (slot.hadCommittedWork) {
            slot.lineArenaOffset = 0;
            if (slot.retiredObjects != nil) {
                [slot.retiredObjects removeAllObjects];
            }
            slot.hadCommittedWork = false;
        }
        if (m_impl->pendingRetiredObjects != nil && m_impl->pendingRetiredObjects.count > 0 &&
            slot.retiredObjects != nil) {
            [slot.retiredObjects addObjectsFromArray:m_impl->pendingRetiredObjects];
            [m_impl->pendingRetiredObjects removeAllObjects];
        }

        m_impl->frameCommandBuffer = nil;

        ImGui_ImplMetal_NewFrame(m_impl->imguiFrameRpd);
        ImGui_ImplSDL3_NewFrame();

        // Reconcile DisplayFramebufferScale against the actual SDL pixel-to-logical ratio so
        // dragging between Retina (2x) and 1x displays never mismatches Metal drawables (C5-002).
        if ((SDL_GetWindowFlags(m_impl->window) & SDL_WINDOW_MINIMIZED) == 0) {
            int logicalW = 0;
            int logicalH = 0;
            int pixelW = 0;
            int pixelH = 0;
            SDL_GetWindowSize(m_impl->window, &logicalW, &logicalH);
            SDL_GetWindowSizeInPixels(m_impl->window, &pixelW, &pixelH);
            if (logicalW > 0 && logicalH > 0 && pixelW > 0 && pixelH > 0) {
                ImGuiIO& io = ImGui::GetIO();
                io.DisplaySize =
                    ImVec2(static_cast<float>(logicalW), static_cast<float>(logicalH));
                io.DisplayFramebufferScale =
                    ImVec2(static_cast<float>(pixelW) / static_cast<float>(logicalW),
                           static_cast<float>(pixelH) / static_cast<float>(logicalH));
            }
        }

        ImGui::NewFrame();
    }
}

void MetalBackend::endFrame() {
    if (!m_impl || !m_impl->initialized || !m_impl->inFrame) {
        return;
    }

    @autoreleasepool {
        bool mainVisible = false;
        id<MTLBuffer> screenshotStagingBuf = nil;
        uint32_t screenshotWidth = 0;
        uint32_t screenshotHeight = 0;
        size_t screenshotBytesPerRow = 0;
        MTLPixelFormat screenshotPixelFormat = MTLPixelFormatInvalid;
        bool screenshotEncoded = false;

        try {
            ImGui::Render();

            const ImGuiIO& io = ImGui::GetIO();
            const bool viewportsEnabled =
                (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;

            if (viewportsEnabled) {
                ImGui::UpdatePlatformWindows();
            }

            int pixelWidth = 0;
            int pixelHeight = 0;
            SDL_GetWindowSizeInPixels(m_impl->window, &pixelWidth, &pixelHeight);
            const bool notMinimized =
                (SDL_GetWindowFlags(m_impl->window) & SDL_WINDOW_MINIMIZED) == 0;
            NSWindow* nsWindow = getCocoaWindow(m_impl->window);
            // Calling -[CAMetalLayer nextDrawable] while fully occluded can stall for ~1s on macOS;
            // always render the first frame (to avoid initial flicker) and any frame with a pending
            // screenshot capture request so automated scripts work even when occluded.
            const bool notOccluded =
                (nsWindow == nil) ||
                (([nsWindow occlusionState] & NSWindowOcclusionStateVisible) != 0) ||
                m_impl->firstFrame || m_screenshotRequested;
            mainVisible = pixelWidth > 0 && pixelHeight > 0 && notMinimized && notOccluded;

            if (mainVisible && m_impl->metalLayer != nil) {
                const CGFloat scale =
                    (nsWindow != nil && nsWindow.backingScaleFactor > 0.0)
                        ? nsWindow.backingScaleFactor
                        : static_cast<CGFloat>(
                              std::max(SDL_GetWindowPixelDensity(m_impl->window), 1.0f));
                if (m_impl->metalLayer.contentsScale != scale) {
                    m_impl->metalLayer.contentsScale = scale;
                }
                const CGSize wantSize =
                    CGSizeMake(static_cast<CGFloat>(pixelWidth), static_cast<CGFloat>(pixelHeight));
                if (!CGSizeEqualToSize(m_impl->metalLayer.drawableSize, wantSize)) {
                    m_impl->metalLayer.drawableSize = wantSize;
                }

                id<CAMetalDrawable> drawable = [m_impl->metalLayer nextDrawable];
                if (drawable != nil && drawable.texture != nil) {
                    id<MTLCommandBuffer> cmd = m_impl->ensureFrameCommandBuffer();
                    if (cmd != nil) {
                        MTLRenderPassDescriptor* presentRpd =
                            [MTLRenderPassDescriptor renderPassDescriptor];
                        presentRpd.colorAttachments[0].texture = drawable.texture;
                        presentRpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                        presentRpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                        presentRpd.colorAttachments[0].clearColor =
                            MTLClearColorMake(0.09, 0.10, 0.12, 1.0);

                        bool mainPassRendered = false;
                        ScopedRenderEncoder renderEncoder{
                            [cmd renderCommandEncoderWithDescriptor:presentRpd]};
                        if (renderEncoder.encoder != nil) {
                            ImDrawData* drawData = ImGui::GetDrawData();
                            if (drawData != nullptr) {
                                const ImVec2 savedScale = drawData->FramebufferScale;
                                reconcileDrawDataForTexture(drawData, drawable.texture);
                                ImGui_ImplMetal_RenderDrawData(drawData, cmd,
                                                               renderEncoder.encoder);
                                drawData->FramebufferScale = savedScale;
                            }
                            renderEncoder.end();
                            mainPassRendered = true;
                        }

                        if (mainPassRendered && m_screenshotRequested &&
                            !drawable.texture.framebufferOnly) {
                            const NSUInteger texW = drawable.texture.width;
                            const NSUInteger texH = drawable.texture.height;
                            const auto maxU32 =
                                static_cast<NSUInteger>(std::numeric_limits<uint32_t>::max());
                            if (texW > 0u && texH > 0u && texW <= maxU32 && texH <= maxU32) {
                                m_screenshotRequested = false;
                                const auto width = static_cast<uint32_t>(texW);
                                const auto height = static_cast<uint32_t>(texH);
                                const size_t unalignedRowBytes = static_cast<size_t>(width) * 4u;
                                size_t bytesPerRow = 0u;
                                if (!checkedAlignUp(unalignedRowBytes, 256u, bytesPerRow) ||
                                    bytesPerRow > std::numeric_limits<size_t>::max() /
                                                      static_cast<size_t>(height)) {
                                    core::logWarn(
                                        "Metal",
                                        "Screenshot capture skipped: staging buffer size overflow");
                                } else {
                                    const size_t totalBytes =
                                        bytesPerRow * static_cast<size_t>(height);
                                    if (totalBytes > m_impl->maxBufferBytes()) {
                                        core::logWarn("Metal",
                                                      "Screenshot capture skipped: drawable "
                                                      "exceeds Metal maxBufferLength");
                                    } else {
                                        id<MTLBuffer> stagingBuf = [m_impl->device
                                            newBufferWithLength:totalBytes
                                                        options:MTLResourceStorageModeShared];
                                        if (stagingBuf == nil) {
                                            core::logWarn("Metal",
                                                          "Screenshot capture failed: could not "
                                                          "allocate Metal staging buffer");
                                        } else {
                                            ScopedBlitEncoder blit{[cmd blitCommandEncoder]};
                                            if (blit.encoder == nil) {
                                                core::logWarn("Metal",
                                                              "Screenshot capture failed: could "
                                                              "not create Metal blit encoder");
                                            } else {
                                                const auto nsBytesPerRow =
                                                    static_cast<NSUInteger>(bytesPerRow);
                                                const auto nsTotalBytes =
                                                    static_cast<NSUInteger>(totalBytes);
                                                [blit.encoder
                                                             copyFromTexture:drawable.texture
                                                                 sourceSlice:0
                                                                 sourceLevel:0
                                                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                                                  sourceSize:MTLSizeMake(texW, texH,
                                                                                         1)
                                                                    toBuffer:stagingBuf
                                                           destinationOffset:0
                                                      destinationBytesPerRow:nsBytesPerRow
                                                    destinationBytesPerImage:nsTotalBytes];
                                                blit.end();
                                                screenshotStagingBuf = stagingBuf;
                                                screenshotWidth = width;
                                                screenshotHeight = height;
                                                screenshotBytesPerRow = bytesPerRow;
                                                screenshotPixelFormat =
                                                    drawable.texture.pixelFormat;
                                                screenshotEncoded = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        [cmd presentDrawable:drawable];
                        m_impl->firstFrame = false;
                    }
                }
            }

            // Encode secondary OS platform windows into the same frameCommandBuffer / commandQueue
            // before committing so secondary windows read completed offscreen viewports and image
            // slots with zero cross-queue WAR hazards and zero UI-thread stalls (C5-003).
            if (viewportsEnabled) {
                ImGui::RenderPlatformWindowsDefault();
            }
        } catch (const std::bad_alloc&) {
            core::logError("Metal", "Out of host memory during Metal endFrame");
        }

        id<MTLCommandBuffer> committedCmd = nil;
        FrameSyncSlot& slot = m_impl->frames[m_impl->frameSlot];
        if (m_impl->frameCommandBuffer != nil) {
            committedCmd = m_impl->frameCommandBuffer;
            dispatch_semaphore_t slotSem = slot.semaphore;
            const auto memorylessFlag = m_impl->memorylessFallbackFlag;
            const bool usedMemorylessDepth = m_impl->frameUsedMemorylessDepth;
            [committedCmd addCompletedHandler:^(id<MTLCommandBuffer> cmd) {
                @autoreleasepool {
                    if (cmd != nil && cmd.status == MTLCommandBufferStatusError) {
                        logCommandBufferErrorIfAny(cmd, "Frame");
                        if (usedMemorylessDepth && memorylessFlag) {
                            memorylessFlag->store(true, std::memory_order_relaxed);
                        }
                    }
                    if (slotSem != nil) {
                        dispatch_semaphore_signal(slotSem);
                    }
                }
            }];
            [committedCmd commit];
            m_impl->frameCommandBuffer = nil;
            slot.hadCommittedWork = true;
            m_impl->frameSlot = (m_impl->frameSlot + 1u) % kMaxFramesInFlight;
        } else if (slot.semaphore != nil) {
            // Empty frame: no GPU work was submitted, so release this slot's semaphore immediately
            // without advancing frameSlot or clearing pending retirements (C5-004).
            dispatch_semaphore_signal(slot.semaphore);
        }
        m_impl->frameUsedMemorylessDepth = false;
        m_impl->inFrame = false;

        if (screenshotEncoded && committedCmd != nil && screenshotStagingBuf != nil) {
            [committedCmd waitUntilCompleted];
            if (committedCmd.status != MTLCommandBufferStatusCompleted) {
                core::logWarn("Metal",
                              "Screenshot capture failed: frame command buffer failed: " +
                                  formatNsError(committedCmd.error));
            } else if (screenshotStagingBuf.contents == nullptr) {
                core::logWarn("Metal",
                              "Screenshot capture failed: staging buffer contents pointer is null");
            } else {
                try {
                    size_t dstBytes = 0u;
                    if (!checkedRgba8ByteSize(screenshotWidth, screenshotHeight, dstBytes)) {
                        core::logWarn(
                            "Metal",
                            "Screenshot capture failed: output RGBA8 buffer size overflow");
                    } else {
                        bool isBgra = false;
                        switch (screenshotPixelFormat) {
                        case MTLPixelFormatBGRA8Unorm:
                        case MTLPixelFormatBGRA8Unorm_sRGB:
                            isBgra = true;
                            break;
                        case MTLPixelFormatRGBA8Unorm:
                        case MTLPixelFormatRGBA8Unorm_sRGB:
                            isBgra = false;
                            break;
                        default:
                            core::logWarn(
                                "Metal",
                                "Unexpected Metal drawable pixelFormat (" +
                                    std::to_string(
                                        static_cast<unsigned long>(screenshotPixelFormat)) +
                                    ") during screenshot capture; unpacking as 8-bit RGBA");
                            isBgra = false;
                            break;
                        }

                        std::vector<uint8_t> rgba8(dstBytes);
                        const auto* srcBase =
                            static_cast<const uint8_t*>(screenshotStagingBuf.contents);
                        uint8_t* dstBase = rgba8.data();
                        const size_t dstRowBytes = static_cast<size_t>(screenshotWidth) * 4u;
                        for (uint32_t y = 0; y < screenshotHeight; ++y) {
                            const uint8_t* srcRow =
                                srcBase + static_cast<size_t>(y) * screenshotBytesPerRow;
                            uint8_t* dstRow = dstBase + static_cast<size_t>(y) * dstRowBytes;
                            if (isBgra) {
                                for (uint32_t x = 0; x < screenshotWidth; ++x) {
                                    const size_t px = static_cast<size_t>(x) * 4u;
                                    dstRow[px + 0u] = srcRow[px + 2u];
                                    dstRow[px + 1u] = srcRow[px + 1u];
                                    dstRow[px + 2u] = srcRow[px + 0u];
                                    dstRow[px + 3u] = 255u;
                                }
                            } else {
                                for (uint32_t x = 0; x < screenshotWidth; ++x) {
                                    const size_t px = static_cast<size_t>(x) * 4u;
                                    dstRow[px + 0u] = srcRow[px + 0u];
                                    dstRow[px + 1u] = srcRow[px + 1u];
                                    dstRow[px + 2u] = srcRow[px + 2u];
                                    dstRow[px + 3u] = 255u;
                                }
                            }
                        }

                        m_capturedRgba8 = std::move(rgba8);
                        m_capturedWidth = screenshotWidth;
                        m_capturedHeight = screenshotHeight;
                        m_hasCapturedScreenshot = true;
                    }
                } catch (const std::bad_alloc&) {
                    core::logError("Metal",
                                   "Out of host memory unpacking Metal screenshot pixels");
                }
            }
            screenshotStagingBuf = nil;
        }

        // When the main window is minimized or completely occluded, we skip nextDrawable() so
        // displaySyncEnabled does not pace the frame loop; yield briefly (~60 Hz) to avoid a hot
        // busy-spin in the background while still pumping SDL events smoothly.
        if (!mainVisible) {
            SDL_Delay(16);
        }
    }
}

ViewportTexture MetalBackend::renderViewport(const scene::Scene& scene,
                                             const ViewportRenderRequest& request) {
    if (!m_impl || !m_impl->initialized || !m_impl->inFrame) {
        return {};
    }

    @autoreleasepool {
        try {
            const size_t slot =
                std::min<size_t>(request.viewportSlot, m_impl->viewportTargets.size() - 1u);
            const uint32_t reqWidth = std::max<uint32_t>(request.pixelWidth, 1u);
            const uint32_t reqHeight = std::max<uint32_t>(request.pixelHeight, 1u);
            const TextureDimensions clampedDims =
                computeClampedTextureSize(reqWidth, reqHeight, m_impl->maxTextureSize);
            const uint32_t pixelWidth = std::max<uint32_t>(clampedDims.width, 1u);
            const uint32_t pixelHeight = std::max<uint32_t>(clampedDims.height, 1u);

            MetalOffscreenTarget& target = m_impl->viewportTargets[slot];
            if (const auto res = m_impl->ensureOffscreenTarget(target, pixelWidth, pixelHeight);
                res.isErr()) {
                core::logError("Metal", res.error());
                return {};
            }
            if (target.depthIsMemoryless) {
                m_impl->frameUsedMemorylessDepth = true;
            }

            m_impl->pruneMeshCache(scene);
            m_impl->pruneTextureCache(scene);

            ViewportRenderRequest clampedRequest = request;
            clampedRequest.pixelWidth = pixelWidth;
            clampedRequest.pixelHeight = pixelHeight;
            buildViewportDrawList(scene, clampedRequest, m_impl->drawList);

            // Pre-upload any newly referenced meshes and mipmapped albedo textures BEFORE opening
            // the render command encoder so blit mipmap generation never nests inside an active
            // render pass.
            for (const MeshDrawItem& item : m_impl->drawList.meshItems) {
                if (item.primitive == scene::PrimitiveType::Mesh && item.mesh &&
                    !item.mesh->empty()) {
                    (void)m_impl->getOrUploadMesh(item.mesh);
                }
                if (m_impl->drawList.shadingMode != ShadingMode::Wireframe && item.albedoTexture) {
                    (void)m_impl->getOrUploadTexture(item.albedoTexture);
                }
            }

            // Right-handed Metal [0, 1] depth projection (NDC +Y up -> top row of MTLTexture).
            const glm::mat4 view = clampedRequest.camera.viewMatrix();
            const glm::mat4 proj =
                clampedRequest.camera.projectionMatrixZO(m_impl->drawList.aspect);
            const glm::mat4 viewProj = proj * view;

            id<MTLCommandBuffer> cmd = m_impl->ensureFrameCommandBuffer();
            if (cmd == nil) {
                core::logError("Metal", "Failed to create Metal command buffer for viewport");
                m_impl->drawList.clear();
                return {};
            }

            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = target.colorTexture;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[0].clearColor = MTLClearColorMake(
                m_impl->drawList.clearColor.r, m_impl->drawList.clearColor.g,
                m_impl->drawList.clearColor.b, 1.0);

            rpd.depthAttachment.texture = target.depthTexture;
            rpd.depthAttachment.loadAction = MTLLoadActionClear;
            rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
            rpd.depthAttachment.clearDepth = 1.0;

            ScopedRenderEncoder scopedEncoder{[cmd renderCommandEncoderWithDescriptor:rpd]};
            id<MTLRenderCommandEncoder> encoder = scopedEncoder.encoder;
            if (encoder == nil) {
                core::logError("Metal", "Failed to create Metal render command encoder");
                m_impl->drawList.clear();
                return {};
            }

            const MTLViewport viewport{
                0.0,
                0.0,
                static_cast<double>(pixelWidth),
                static_cast<double>(pixelHeight),
                0.0,
                1.0,
            };
            [encoder setViewport:viewport];
            [encoder setCullMode:MTLCullModeNone];
            [encoder setFrontFacingWinding:MTLWindingCounterClockwise];

            // 1. Orthographic background grid (drawn behind all 3D geometry with depth disabled).
            if (!m_impl->drawList.backgroundLines.empty()) {
                m_impl->drawLines(encoder, viewProj, m_impl->drawList.backgroundLines,
                                  m_impl->depthDisabled);
            }

            // 2. 3D scene meshes (Shaded, Wireframe, or ShadedWireframe).
            if (!m_impl->drawList.meshItems.empty()) {
                MetalMeshFrameUniforms frameUniforms{};
                copyMat4(frameUniforms.viewProj, viewProj);
                copyVec3WithW(frameUniforms.cameraPosAndIsOrtho, m_impl->drawList.cameraPos,
                              m_impl->drawList.isOrtho ? 1.0f : 0.0f);

                const uint32_t lightCount = std::min<uint32_t>(
                    m_impl->drawList.lightCount, static_cast<uint32_t>(kMaxPreviewLights));
                copyVec3WithW(frameUniforms.cameraForwardAndLightCount,
                              m_impl->drawList.cameraForward, static_cast<float>(lightCount));

                for (uint32_t i = 0; i < lightCount; ++i) {
                    const PreviewLight& pl = m_impl->drawList.lights[i];
                    copyVec3WithW(frameUniforms.lightPosDirAndType[i], pl.positionOrDirection,
                                  pl.isDirectional ? 1.0f : 0.0f);
                    copyVec3WithW(frameUniforms.lightColorIntensity[i], pl.colorIntensity, 0.0f);
                }

                const auto drawSingleMeshItem = [&](const MeshDrawItem& item, bool wireframePass,
                                                    bool overlayOnShaded) {
                    const MetalMeshBuffers* meshBufs = nullptr;
                    if (item.primitive == scene::PrimitiveType::Mesh) {
                        if (!item.mesh || item.mesh->empty()) {
                            return;
                        }
                        const CachedMetalMesh* cached = m_impl->findCachedMesh(item.mesh);
                        if (cached == nullptr || !cached->buffers.valid()) {
                            return;
                        }
                        meshBufs = &cached->buffers;
                    } else {
                        const auto primIdx = static_cast<size_t>(item.primitive);
                        if (primIdx >= m_impl->primitiveMeshes.size() ||
                            !m_impl->primitiveMeshes[primIdx].valid()) {
                            return;
                        }
                        meshBufs = &m_impl->primitiveMeshes[primIdx];
                    }

                    // Odd negative scale flips screen-space triangle winding; match front-
                    // facing winding so MSL [[front_facing]] agrees with outward normalMatrix
                    // directions.
                    [encoder setFrontFacingWinding:(item.negativeDeterminant
                                                        ? MTLWindingClockwise
                                                        : MTLWindingCounterClockwise)];

                    id<MTLTexture> boundTex = m_impl->whiteFallbackTexture;
                    float hasAlbedoTex = 0.0f;
                    float albedoTexIsSrgb = 0.0f;
                    if (!wireframePass && item.albedoTexture) {
                        if (const CachedMetalTexture* cachedTex =
                                m_impl->findCachedTexture(item.albedoTexture);
                            cachedTex != nullptr && cachedTex->texture != nil) {
                            boundTex = cachedTex->texture;
                            hasAlbedoTex = 1.0f;
                            // Hardware-sRGB textures decode to linear automatically on sample;
                            // only request shader-side sRGB decode if stored as linear unorm.
                            albedoTexIsSrgb =
                                (item.albedoTextureIsSrgb && !cachedTex->isSrgb) ? 1.0f : 0.0f;
                        }
                    }

                    MetalMeshObjectUniforms objUniforms{};
                    copyMat4(objUniforms.model, item.modelMatrix);
                    copyVec3WithW(objUniforms.normalCol0, item.normalMatrix[0], 0.0f);
                    copyVec3WithW(objUniforms.normalCol1, item.normalMatrix[1], 0.0f);
                    copyVec3WithW(objUniforms.normalCol2, item.normalMatrix[2], 0.0f);
                    copyVec3WithW(objUniforms.albedoAndShininess, item.albedo, item.shininess);
                    copyVec3WithW(objUniforms.specularAndHasTex, item.specular, hasAlbedoTex);
                    copyVec3WithW(objUniforms.emissionAndTexSrgb, item.emission, albedoTexIsSrgb);
                    const glm::vec3 wireColor =
                        overlayOnShaded ? item.wireframeOverlayColor : item.wireframeColor;
                    copyVec3WithW(objUniforms.wireframeColorAndPad, wireColor, item.opacity);
                    objUniforms.flags[0] = item.selected ? 1.0f : 0.0f;
                    objUniforms.flags[1] = wireframePass ? 1.0f : 0.0f;
                    objUniforms.flags[2] =
                        static_cast<float>(static_cast<uint8_t>(item.alphaMode));
                    objUniforms.flags[3] = item.alphaCutoff;

                    [encoder setVertexBuffer:meshBufs->vertexBuffer offset:0 atIndex:0];
                    [encoder setVertexBytes:&objUniforms length:sizeof(objUniforms) atIndex:2];
                    [encoder setFragmentBytes:&objUniforms length:sizeof(objUniforms) atIndex:2];
                    [encoder setFragmentTexture:boundTex atIndex:0];
                    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:meshBufs->indexCount
                                         indexType:MTLIndexTypeUInt32
                                       indexBuffer:meshBufs->indexBuffer
                                 indexBufferOffset:0];
                };

                const auto drawMeshPass = [&](bool wireframePass, bool overlayOnShaded) {
                    [encoder setRenderPipelineState:m_impl->meshPipeline];
                    [encoder setDepthStencilState:m_impl->depthLessWrite];
                    [encoder setTriangleFillMode:(wireframePass ? MTLTriangleFillModeLines
                                                                : MTLTriangleFillModeFill)];
                    [encoder setDepthBias:(wireframePass ? 0.0f : 1.0f)
                               slopeScale:(wireframePass ? 0.0f : 1.0f)
                                    clamp:0.0f];
                    [encoder setVertexBytes:&frameUniforms
                                     length:sizeof(frameUniforms)
                                    atIndex:1];
                    [encoder setFragmentBytes:&frameUniforms
                                       length:sizeof(frameUniforms)
                                      atIndex:1];
                    [encoder setFragmentSamplerState:m_impl->albedoSampler atIndex:0];

                    if (wireframePass) {
                        for (const MeshDrawItem& item : m_impl->drawList.meshItems) {
                            drawSingleMeshItem(item, true, overlayOnShaded);
                        }
                        return;
                    }

                    struct BlendDrawEntry {
                        float depth = 0.0f;
                        size_t index = 0u;
                    };
                    std::vector<BlendDrawEntry> blendItems;

                    for (size_t idx = 0; idx < m_impl->drawList.meshItems.size(); ++idx) {
                        const MeshDrawItem& item = m_impl->drawList.meshItems[idx];
                        if (item.alphaMode == scene::AlphaMode::Blend) {
                            const glm::vec3 localCenter =
                                (item.primitive == scene::PrimitiveType::Mesh && item.mesh &&
                                 item.mesh->localBounds.valid())
                                    ? item.mesh->localBounds.center()
                                    : glm::vec3{0.0f};
                            const glm::vec3 worldCenter =
                                glm::vec3{item.modelMatrix * glm::vec4{localCenter, 1.0f}};
                            const float rawDepth =
                                glm::dot(worldCenter - m_impl->drawList.cameraPos,
                                         m_impl->drawList.cameraForward);
                            const float safeDepth = std::isfinite(rawDepth) ? rawDepth : 0.0f;
                            blendItems.push_back(BlendDrawEntry{safeDepth, idx});
                            continue;
                        }
                        drawSingleMeshItem(item, false, false);
                    }

                    if (!blendItems.empty()) {
                        if (blendItems.size() > 1u) {
                            std::stable_sort(blendItems.begin(), blendItems.end(),
                                             [](const BlendDrawEntry& a, const BlendDrawEntry& b) {
                                                 return a.depth > b.depth;
                                             });
                        }
                        [encoder setRenderPipelineState:m_impl->meshBlendPipeline];
                        [encoder setDepthStencilState:m_impl->depthLessReadOnly];
                        for (const BlendDrawEntry& entry : blendItems) {
                            drawSingleMeshItem(m_impl->drawList.meshItems[entry.index], false,
                                               false);
                        }
                    }
                };

                switch (m_impl->drawList.shadingMode) {
                case ShadingMode::Shaded:
                    drawMeshPass(false, false);
                    break;
                case ShadingMode::Wireframe:
                    drawMeshPass(true, false);
                    break;
                case ShadingMode::ShadedWireframe:
                    drawMeshPass(false, false);
                    drawMeshPass(true, true);
                    break;
                }

                [encoder setTriangleFillMode:MTLTriangleFillModeFill];
                [encoder setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
                [encoder setFrontFacingWinding:MTLWindingCounterClockwise];
            }

            // 3. Editor overlay lines (Perspective 3D grid, light gizmos, render camera frustum).
            if (!m_impl->drawList.overlayLines.empty()) {
                m_impl->drawLines(encoder, viewProj, m_impl->drawList.overlayLines,
                                  m_impl->depthLessWrite);
            }

            // 4. Multi-pixel Maya-style parametric selection cages via instanced vertex pulling.
            if (m_impl->drawList.selectionCageLines.size() >= 2u) {
                const ImGuiIO& io = ImGui::GetIO();
                const float fbScale =
                    (io.DisplayFramebufferScale.x > 0.0f) ? io.DisplayFramebufferScale.x : 1.0f;
                m_impl->drawThickLines(encoder, viewProj, m_impl->drawList.selectionCageLines,
                                       pixelWidth, pixelHeight, 1.45f * fbScale);
            }

            scopedEncoder.end();
            // Release scene shared_ptr references between viewports while retaining capacities.
            m_impl->drawList.clear();

            // Metal textures have top-left origin matching Dear ImGui UVs directly (no Y-flip).
            return ViewportTexture{
                static_cast<ImTextureID>(
                    reinterpret_cast<uintptr_t>((__bridge void*)target.colorTexture)),
                glm::vec2{0.0f, 0.0f},
                glm::vec2{1.0f, 1.0f},
            };
        } catch (const std::bad_alloc&) {
            core::logError("Metal", "Out of host memory during Metal renderViewport");
            m_impl->drawList.clear();
            return {};
        }
    }
}

ViewportTexture MetalBackend::updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                 uint32_t height,
                                                 std::span<const uint8_t> rgba8) {
    if (!m_impl || !m_impl->initialized || width == 0u || height == 0u) {
        return {};
    }

    size_t expectedBytes = 0u;
    if (!checkedRgba8ByteSize(width, height, expectedBytes) || rgba8.size() < expectedBytes) {
        core::logWarn("Metal", "updateImageTexture received invalid or undersized RGBA8 buffer");
        return {};
    }

    @autoreleasepool {
        try {
            const TextureDimensions clamped =
                computeClampedTextureSize(width, height, m_impl->maxTextureSize);
            const uint32_t uploadWidth = clamped.width;
            const uint32_t uploadHeight = clamped.height;
            size_t uploadBytes = 0u;
            if (!checkedRgba8ByteSize(uploadWidth, uploadHeight, uploadBytes)) {
                core::logWarn("Metal", "updateImageTexture clamped dimensions overflowed");
                return {};
            }

            std::vector<uint8_t> previewBuf;
            const uint8_t* uploadData = rgba8.data();
            if (uploadWidth != width || uploadHeight != height) {
                previewBuf = downsampleRgba8Area(rgba8, width, height, uploadWidth, uploadHeight);
                if (previewBuf.empty() || previewBuf.size() < uploadBytes) {
                    core::logWarn("Metal",
                                  "downsampleRgba8Area returned empty or undersized image buffer");
                    return {};
                }
                uploadData = previewBuf.data();
            }

            if (uploadBytes > m_impl->maxBufferBytes()) {
                core::logError("Metal", "Image upload exceeds Metal maxBufferLength");
                return {};
            }

            MetalImageSlot& slot = m_impl->imageSlots[imageSlot];
            if (slot.ringCount == 0u || slot.width != uploadWidth || slot.height != uploadHeight) {
                m_impl->retireImageSlot(slot);
                if (!m_impl->allocateImageSlot(slot, uploadWidth, uploadHeight, uploadBytes)) {
                    return {};
                }
            }

            const uint32_t nextIdx = (slot.hasValidContent && slot.ringCount > 1u)
                                         ? ((slot.activeIndex + 1u) % slot.ringCount)
                                         : 0u;
            id<MTLTexture> dstTex = slot.textures[nextIdx];
            if (dstTex == nil) {
                return {};
            }

            id<MTLBuffer> stagingBuf =
                [m_impl->device newBufferWithBytes:uploadData
                                            length:uploadBytes
                                           options:MTLResourceStorageModeShared];
            if (stagingBuf == nil) {
                core::logError("Metal", "Failed to allocate Metal staging buffer for image upload");
                return {};
            }

            const bool useFrameCmd = m_impl->inFrame;
            id<MTLCommandBuffer> cmd = useFrameCmd ? m_impl->ensureFrameCommandBuffer()
                                                   : [m_impl->commandQueue commandBuffer];
            if (cmd == nil) {
                core::logError("Metal", "Failed to create Metal command buffer for image upload");
                return {};
            }

            ScopedBlitEncoder blit{[cmd blitCommandEncoder]};
            if (blit.encoder == nil) {
                core::logError("Metal",
                               "Failed to create Metal blit command encoder for image upload");
                return {};
            }

            const NSUInteger bytesPerRow = static_cast<NSUInteger>(uploadWidth) * 4u;
            [blit.encoder copyFromBuffer:stagingBuf
                            sourceOffset:0
                       sourceBytesPerRow:bytesPerRow
                     sourceBytesPerImage:uploadBytes
                              sourceSize:MTLSizeMake(uploadWidth, uploadHeight, 1)
                               toTexture:dstTex
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
            if (dstTex.mipmapLevelCount > 1u) {
                [blit.encoder generateMipmapsForTexture:dstTex];
            }
            blit.end();

            if (useFrameCmd) {
                m_impl->retireObject(stagingBuf);
            } else {
                m_impl->commitAsyncBlitCommandBuffer(cmd, stagingBuf, "Image upload");
            }

            slot.activeIndex = nextIdx;
            slot.hasValidContent = true;

            return ViewportTexture{
                static_cast<ImTextureID>(reinterpret_cast<uintptr_t>((__bridge void*)dstTex)),
                glm::vec2{0.0f, 0.0f},
                glm::vec2{1.0f, 1.0f},
            };
        } catch (const std::bad_alloc&) {
            core::logError("Metal", "Out of host memory during Metal updateImageTexture");
            return {};
        }
    }
}

ViewportTexture MetalBackend::updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth,
                                                       uint32_t fullHeight, uint32_t dirtyX,
                                                       uint32_t dirtyY, uint32_t dirtyW,
                                                       uint32_t dirtyH,
                                                       std::span<const uint8_t> fullRgba8) {
    if (!m_impl || !m_impl->initialized || fullWidth == 0u || fullHeight == 0u) {
        return {};
    }

    auto it = m_impl->imageSlots.find(imageSlot);
    if (it == m_impl->imageSlots.end() || !it->second.hasValidContent ||
        it->second.ringCount == 0u || it->second.textures[it->second.activeIndex] == nil ||
        it->second.width != fullWidth || it->second.height != fullHeight ||
        fullWidth > m_impl->maxTextureSize || fullHeight > m_impl->maxTextureSize ||
        dirtyW == 0u || dirtyH == 0u ||
        (dirtyX == 0u && dirtyY == 0u && dirtyW >= fullWidth && dirtyH >= fullHeight)) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    size_t expectedFullBytes = 0u;
    if (!checkedRgba8ByteSize(fullWidth, fullHeight, expectedFullBytes) ||
        fullRgba8.size() < expectedFullBytes || dirtyX >= fullWidth || dirtyY >= fullHeight) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    @autoreleasepool {
        try {
            const uint32_t clampedW = std::min(dirtyW, fullWidth - dirtyX);
            const uint32_t clampedH = std::min(dirtyH, fullHeight - dirtyY);
            size_t dirtyBytes = 0u;
            if (!checkedRgba8ByteSize(clampedW, clampedH, dirtyBytes) ||
                dirtyBytes > m_impl->maxBufferBytes()) {
                return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
            }

            id<MTLBuffer> stagingBuf =
                [m_impl->device newBufferWithLength:dirtyBytes
                                            options:MTLResourceStorageModeShared];
            if (stagingBuf == nil) {
                core::logError("Metal",
                               "Failed to allocate Metal staging buffer for image region upload");
                return {};
            }

            const size_t fullRowBytes = static_cast<size_t>(fullWidth) * 4u;
            const size_t dirtyRowBytes = static_cast<size_t>(clampedW) * 4u;
            const uint8_t* srcBase = fullRgba8.data() +
                                     static_cast<size_t>(dirtyY) * fullRowBytes +
                                     static_cast<size_t>(dirtyX) * 4u;
            auto* dstBase = static_cast<uint8_t*>(stagingBuf.contents);
            for (uint32_t row = 0; row < clampedH; ++row) {
                std::memcpy(dstBase + static_cast<size_t>(row) * dirtyRowBytes,
                            srcBase + static_cast<size_t>(row) * fullRowBytes, dirtyRowBytes);
            }

            MetalImageSlot& slot = it->second;
            id<MTLTexture> prevTex = slot.textures[slot.activeIndex];
            const uint32_t nextIdx = (slot.ringCount > 1u)
                                         ? ((slot.activeIndex + 1u) % slot.ringCount)
                                         : slot.activeIndex;
            id<MTLTexture> dstTex = slot.textures[nextIdx];
            if (dstTex == nil) {
                return {};
            }

            const bool useFrameCmd = m_impl->inFrame;
            id<MTLCommandBuffer> cmd = useFrameCmd ? m_impl->ensureFrameCommandBuffer()
                                                   : [m_impl->commandQueue commandBuffer];
            if (cmd == nil) {
                core::logError("Metal",
                               "Failed to create Metal command buffer for image region upload");
                return {};
            }

            ScopedBlitEncoder blit{[cmd blitCommandEncoder]};
            if (blit.encoder == nil) {
                core::logError("Metal",
                               "Failed to create Metal blit encoder for image region upload");
                return {};
            }

            // Preserve all untouched pixels when advancing to the next texture in the ring buffer.
            if (dstTex != prevTex && prevTex != nil) {
                [blit.encoder copyFromTexture:prevTex
                                  sourceSlice:0
                                  sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(fullWidth, fullHeight, 1)
                                    toTexture:dstTex
                             destinationSlice:0
                             destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
            }

            [blit.encoder copyFromBuffer:stagingBuf
                            sourceOffset:0
                       sourceBytesPerRow:static_cast<NSUInteger>(dirtyRowBytes)
                     sourceBytesPerImage:dirtyBytes
                              sourceSize:MTLSizeMake(clampedW, clampedH, 1)
                               toTexture:dstTex
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(dirtyX, dirtyY, 0)];
            if (dstTex.mipmapLevelCount > 1u) {
                [blit.encoder generateMipmapsForTexture:dstTex];
            }
            blit.end();

            if (useFrameCmd) {
                m_impl->retireObject(stagingBuf);
            } else {
                m_impl->commitAsyncBlitCommandBuffer(cmd, stagingBuf, "Image region upload");
            }

            slot.activeIndex = nextIdx;

            return ViewportTexture{
                static_cast<ImTextureID>(reinterpret_cast<uintptr_t>((__bridge void*)dstTex)),
                glm::vec2{0.0f, 0.0f},
                glm::vec2{1.0f, 1.0f},
            };
        } catch (const std::bad_alloc&) {
            core::logError("Metal", "Out of host memory during Metal updateImageTextureRegion");
            return {};
        }
    }
}

void MetalBackend::requestScreenshotCapture() {
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();
    if (m_impl && m_impl->metalLayer != nil && m_impl->metalLayer.framebufferOnly) {
        m_impl->metalLayer.framebufferOnly = NO;
    }
    m_screenshotRequested = true;
}

void MetalBackend::cancelScreenshotCapture() {
    m_screenshotRequested = false;
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();
}

bool MetalBackend::consumeCapturedScreenshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                             uint32_t& outHeight) {
    if (!m_hasCapturedScreenshot) {
        return false;
    }
    outRgba8 = std::move(m_capturedRgba8);
    m_capturedRgba8.clear();
    outWidth = m_capturedWidth;
    outHeight = m_capturedHeight;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_hasCapturedScreenshot = false;
    return true;
}

} // namespace rs::gfx::metal
