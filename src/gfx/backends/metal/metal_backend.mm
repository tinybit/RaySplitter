#import <Cocoa/Cocoa.h>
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
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace rs::gfx::metal {

namespace {

constexpr uint32_t kMaxFramesInFlight = 3;
constexpr size_t kViewportSlotCount = 4;
constexpr size_t kPrimitiveMeshCount = 5;
constexpr size_t kInitialLineArenaBytes = 256u * 1024u;
constexpr size_t kArenaAlignment = 256u;
constexpr size_t kCachePruneSlack = 16;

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
    float wireframeColorAndPad[4];
    float flags[4]; // x = selected, y = wireframeOverlay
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
};

struct CachedMetalTexture {
    id<MTLTexture> texture = nil;
    const scene::Texture* sourcePtr = nullptr;
    std::weak_ptr<const scene::Texture> sourceWeak;
};

struct MetalOffscreenTarget {
    id<MTLTexture> colorTexture = nil;
    id<MTLTexture> depthTexture = nil;
    uint32_t width = 0;
    uint32_t height = 0;

    [[nodiscard]] bool valid() const noexcept {
        return colorTexture != nil && depthTexture != nil && width > 0 && height > 0;
    }
};

struct MetalImageSlot {
    id<MTLTexture> texture = nil;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct FrameSyncSlot {
    id<MTLBuffer> lineArena = nil;
    size_t lineArenaCapacity = 0;
    size_t lineArenaOffset = 0;
    NSMutableArray<id>* retiredObjects = nil;
};

struct LineArenaSlice {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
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

[[nodiscard]] size_t alignUp(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

[[nodiscard]] std::string formatNsError(NSError* error) {
    if (error == nil) {
        return "unknown error";
    }
    NSString* desc = [error localizedDescription];
    return (desc != nil) ? std::string{[desc UTF8String]} : "unknown error";
}

[[nodiscard]] NSWindow* getCocoaWindow(SDL_Window* window) noexcept {
    if (window == nullptr) {
        return nil;
    }
    const SDL_PropertiesID props = SDL_GetWindowProperties(window);
    void* rawWindow = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
    return (rawWindow != nullptr) ? (__bridge NSWindow*)rawWindow : nil;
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

using PlatformCreateWindowFn = void (*)(ImGuiViewport*);
PlatformCreateWindowFn sOrigPlatformCreateWindow = nullptr;

void wrappedPlatformCreateWindow(ImGuiViewport* viewport) {
    if (sOrigPlatformCreateWindow != nullptr) {
        sOrigPlatformCreateWindow(viewport);
    }
    if (viewport == nullptr) {
        return;
    }
    @autoreleasepool {
        NSWindow* nsWindow = nil;
        if (viewport->PlatformHandleRaw != nullptr) {
            nsWindow = (__bridge NSWindow*)viewport->PlatformHandleRaw;
        } else if (viewport->PlatformHandle != nullptr) {
            const auto windowId =
                static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(viewport->PlatformHandle));
            nsWindow = getCocoaWindow(SDL_GetWindowFromID(windowId));
        }
        configureCocoaWindowForLiveResize(nsWindow);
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

    // Device capabilities
    bool hasUnifiedMemory = true;
    bool isAppleSilicon = false;
    uint32_t maxTextureSize = 8192;

    // ImGui frame descriptor backed by a tiny 1x1 BGRA8Unorm dummy texture so ImGui_ImplMetal
    // always observes a valid framebuffer pixel format even before nextDrawable() or when occluded.
    id<MTLTexture> imguiDummyTexture = nil;
    MTLRenderPassDescriptor* imguiFrameRpd = nil;

    // Viewport render pipelines & state objects
    id<MTLRenderPipelineState> meshPipeline = nil;
    id<MTLRenderPipelineState> linePipeline = nil;
    id<MTLRenderPipelineState> thickLinePipeline = nil;
    id<MTLDepthStencilState> depthLessWrite = nil;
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

    // Persistent CPU draw list reused across viewports/frames to avoid heap churn
    ViewportDrawList drawList;

    // Triple-buffered in-flight frame synchronization + per-frame line arenas & retirement lists
    dispatch_semaphore_t inFlightSemaphore = nil;
    std::array<FrameSyncSlot, kMaxFramesInFlight> frames{};
    uint32_t frameSlot = 0;
    bool inFrame = false;
    bool firstFrame = true;
    bool initialized = false;

    void retireObject(id obj) {
        if (obj == nil) {
            return;
        }
        FrameSyncSlot& slot = frames[frameSlot];
        if (slot.retiredObjects != nil) {
            [slot.retiredObjects addObject:obj];
        }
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
        if (hasUnifiedMemory) {
            return MTLStorageModeShared;
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        // Discrete Intel/AMD Macs do not support Shared storage for 2D textures.
        return MTLStorageModeManaged;
#pragma clang diagnostic pop
    }

    void generateMipmapsSync(id<MTLTexture> texture) {
        if (texture == nil || texture.mipmapLevelCount <= 1 || commandQueue == nil) {
            return;
        }
        id<MTLCommandBuffer> blitCmd = [commandQueue commandBuffer];
        if (blitCmd == nil) {
            return;
        }
        id<MTLBlitCommandEncoder> blitEnc = [blitCmd blitCommandEncoder];
        if (blitEnc != nil) {
            [blitEnc generateMipmapsForTexture:texture];
            [blitEnc endEncoding];
        }
        [blitCmd commit];
        [blitCmd waitUntilCompleted];
    }

    [[nodiscard]] MetalMeshBuffers uploadMeshBuffers(std::span<const ViewportMeshVertex> vertices,
                                                     std::span<const uint32_t> indices) {
        MetalMeshBuffers result{};
        if (device == nil || vertices.empty() || indices.empty()) {
            return result;
        }

        const size_t vertexBytes = vertices.size() * sizeof(ViewportMeshVertex);
        const size_t indexBytes = indices.size() * sizeof(uint32_t);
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
        if (target.valid() && target.width == width && target.height == height) {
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
        MTLStorageMode depthStorage = MTLStorageModePrivate;
        if (isAppleSilicon) {
            if (@available(macOS 11.0, *)) {
                depthStorage = MTLStorageModeMemoryless;
            }
        }
        depthDesc.storageMode = depthStorage;

        id<MTLTexture> depthTex = [device newTextureWithDescriptor:depthDesc];
        if (depthTex == nil) {
            return core::Result<void>::err("Metal failed to allocate offscreen depth texture");
        }

        target.colorTexture = colorTex;
        target.depthTexture = depthTex;
        target.width = width;
        target.height = height;
        return core::Result<void>::ok();
    }

    [[nodiscard]] LineArenaSlice uploadLinesToFrameArena(std::span<const LineVertex> lines) {
        if (lines.empty() || device == nil) {
            return {};
        }

        const size_t bytesNeeded = lines.size() * sizeof(LineVertex);
        FrameSyncSlot& slot = frames[frameSlot];
        size_t offset = alignUp(slot.lineArenaOffset, kArenaAlignment);

        if (slot.lineArena == nil || offset + bytesNeeded > slot.lineArenaCapacity) {
            // Earlier draw calls in this same frame may still reference the previous arena buffer.
            retireObject(slot.lineArena);
            const size_t doubled = std::max(kInitialLineArenaBytes, slot.lineArenaCapacity * 2u);
            const size_t newCap = alignUp(std::max(bytesNeeded, doubled), kArenaAlignment);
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
    getOrUploadMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh) {
        if (!mesh || !mesh->id.valid() || mesh->empty()) {
            return nullptr;
        }

        const uint64_t key = mesh->id.value;
        if (const auto it = meshCache.find(key); it != meshCache.end() &&
                                                 it->second.sourcePtr == mesh.get() &&
                                                 !it->second.sourceWeak.expired()) {
            return &it->second;
        }

        const size_t vertexCount = mesh->positions.size();
        const size_t rawIndexCount = (mesh->indices.size() / 3u) * 3u;
        if (vertexCount == 0u || rawIndexCount == 0u) {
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
                return nullptr;
            }
            indexData = sanitizedIndices.data();
            indexCount = sanitizedIndices.size();
        }

        if (indexCount > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            core::logWarn("Metal", "Skipping TriangleMesh exceeding 32-bit index count limit");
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
            return nullptr;
        }

        CachedMetalMesh& cached = meshCache[key];
        retireObject(cached.buffers.vertexBuffer);
        retireObject(cached.buffers.indexBuffer);
        cached.buffers = std::move(uploaded);
        cached.sourcePtr = mesh.get();
        cached.sourceWeak = mesh;
        return &cached;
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
            return &it->second;
        }

        const uint32_t width = texture->width;
        const uint32_t height = texture->height;
        const size_t expectedBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
        if (width == 0u || height == 0u || texture->rgba8.size() < expectedBytes) {
            return nullptr;
        }

        const TextureDimensions clamped = computeClampedTextureSize(width, height, maxTextureSize);
        const uint32_t uploadWidth = clamped.width;
        const uint32_t uploadHeight = clamped.height;

        std::vector<uint8_t> previewBuf;
        const uint8_t* uploadData = texture->rgba8.data();
        if (uploadWidth != width || uploadHeight != height) {
            previewBuf =
                downsampleRgba8Area(texture->rgba8, width, height, uploadWidth, uploadHeight);
            uploadData = previewBuf.data();
        }

        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:uploadWidth
                                                              height:uploadHeight
                                                           mipmapped:YES];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = cpuTextureStorageMode();

        id<MTLTexture> mtlTex = [device newTextureWithDescriptor:desc];
        if (mtlTex == nil) {
            core::logWarn("Metal", "Failed to allocate Metal albedo texture");
            return nullptr;
        }

        [mtlTex replaceRegion:MTLRegionMake2D(0, 0, uploadWidth, uploadHeight)
                  mipmapLevel:0
                    withBytes:uploadData
                  bytesPerRow:static_cast<NSUInteger>(uploadWidth) * 4u];
        generateMipmapsSync(mtlTex);

        CachedMetalTexture& cached = textureCache[key];
        retireObject(cached.texture);
        cached.texture = mtlTex;
        cached.sourcePtr = texture.get();
        cached.sourceWeak = texture;
        return &cached;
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

        dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsDesc.depthWriteEnabled = YES;
        depthLessEqualWrite = [device newDepthStencilStateWithDescriptor:dsDesc];

        dsDesc.depthCompareFunction = MTLCompareFunctionAlways;
        dsDesc.depthWriteEnabled = NO;
        depthDisabled = [device newDepthStencilStateWithDescriptor:dsDesc];

        if (depthLessWrite == nil || depthLessEqualWrite == nil || depthDisabled == nil) {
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

        for (const scene::PrimitiveType prim : kPrimitives) {
            const CpuMeshData cpu = generateUnitPrimitiveMesh(prim);
            std::vector<ViewportMeshVertex> vertices;
            vertices.reserve(cpu.vertices.size());
            for (const MeshVertex& v : cpu.vertices) {
                vertices.push_back(ViewportMeshVertex{v.position, v.normal, glm::vec2{0.0f, 0.0f}});
            }

            MetalMeshBuffers bufs = uploadMeshBuffers(vertices, cpu.indices);
            if (!bufs.valid()) {
                return core::Result<void>::err(
                    "Failed to upload canonical unit primitive mesh to Metal");
            }
            primitiveMeshes[static_cast<size_t>(prim)] = std::move(bufs);
        }

        return core::Result<void>::ok();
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
        m_impl->metalLayer.framebufferOnly = YES;
        m_impl->metalLayer.displaySyncEnabled = YES;
        m_impl->metalLayer.maximumDrawableCount = kMaxFramesInFlight;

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

        if (!ImGui_ImplSDL3_InitForMetal(window)) {
            shutdown();
            return core::Result<void>::err("ImGui_ImplSDL3_InitForMetal failed");
        }

        const ImGuiIO& io = ImGui::GetIO();
        if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
            ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
            sOrigPlatformCreateWindow = platformIo.Platform_CreateWindow;
            platformIo.Platform_CreateWindow = wrappedPlatformCreateWindow;
        }

        if (!ImGui_ImplMetal_Init(m_impl->device)) {
            shutdown();
            return core::Result<void>::err("ImGui_ImplMetal_Init failed");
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

        // Initialize triple-buffered in-flight frame sync & dynamic line bump arenas
        m_impl->inFlightSemaphore = dispatch_semaphore_create(kMaxFramesInFlight);
        if (m_impl->inFlightSemaphore == nil) {
            shutdown();
            return core::Result<void>::err("Failed to create Metal in-flight dispatch semaphore");
        }
        for (auto& frame : m_impl->frames) {
            frame.lineArena = [m_impl->device newBufferWithLength:kInitialLineArenaBytes
                                                          options:MTLResourceStorageModeShared];
            if (frame.lineArena == nil) {
                shutdown();
                return core::Result<void>::err(
                    "Failed to allocate Metal per-frame dynamic line vertex arena");
            }
            frame.lineArenaCapacity = kInitialLineArenaBytes;
            frame.lineArenaOffset = 0;
            frame.retiredObjects = [NSMutableArray array];
        }

        m_impl->frameSlot = 0;
        m_impl->inFrame = false;
        m_impl->firstFrame = true;
        m_impl->initialized = true;
        return core::Result<void>::ok();
    }
}

void MetalBackend::shutdown() {
    @autoreleasepool {
        // 1. Drain all in-flight GPU work and restore the semaphore to its initial count so
        //    libdispatch never aborts when releasing an in-use semaphore.
        if (m_impl->inFlightSemaphore != nil) {
            if (m_impl->inFrame) {
                if (m_impl->frameCommandBuffer != nil) {
                    [m_impl->frameCommandBuffer commit];
                    [m_impl->frameCommandBuffer waitUntilCompleted];
                    m_impl->frameCommandBuffer = nil;
                }
                dispatch_semaphore_signal(m_impl->inFlightSemaphore);
                m_impl->inFrame = false;
            }
            if (m_impl->commandQueue != nil) {
                id<MTLCommandBuffer> drainCmd = [m_impl->commandQueue commandBuffer];
                if (drainCmd != nil) {
                    [drainCmd commit];
                    [drainCmd waitUntilCompleted];
                }
            }
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
                dispatch_semaphore_wait(m_impl->inFlightSemaphore, DISPATCH_TIME_FOREVER);
            }
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
                dispatch_semaphore_signal(m_impl->inFlightSemaphore);
            }
            m_impl->inFlightSemaphore = nil;
        } else {
            m_impl->frameCommandBuffer = nil;
            m_impl->inFrame = false;
        }

        // 2. Tear down Dear ImGui cleanly (platform windows, renderer, platform, context).
        if (ImGui::GetCurrentContext() != nullptr) {
            const ImGuiIO& io = ImGui::GetIO();
            if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
                ImGui::DestroyPlatformWindows();
            }
            if (io.BackendRendererUserData != nullptr) {
                ImGui_ImplMetal_Shutdown();
            }
            if (io.BackendPlatformUserData != nullptr) {
                ImGui_ImplSDL3_Shutdown();
            }
            sOrigPlatformCreateWindow = nullptr;
            ImGui::DestroyContext();
        } else {
            sOrigPlatformCreateWindow = nullptr;
        }

        // 3. Release all Metal caches, offscreen targets, pipelines, buffers, queue, and device.
        m_impl->meshCache.clear();
        m_impl->textureCache.clear();
        m_impl->imageSlots.clear();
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
        m_impl->drawList.clear();

        m_impl->meshPipeline = nil;
        m_impl->linePipeline = nil;
        m_impl->thickLinePipeline = nil;
        m_impl->depthLessWrite = nil;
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
        m_impl->firstFrame = true;
        m_impl->initialized = false;
    }
}

void MetalBackend::processEvent(const SDL_Event& event) {
    if (!m_impl->initialized) {
        return;
    }
    ImGui_ImplSDL3_ProcessEvent(&event);
}

void MetalBackend::beginFrame() {
    if (!m_impl->initialized || m_impl->inFrame) {
        return;
    }

    @autoreleasepool {
        dispatch_semaphore_wait(m_impl->inFlightSemaphore, DISPATCH_TIME_FOREVER);
        m_impl->inFrame = true;
        m_impl->frameSlot = (m_impl->frameSlot + 1u) % kMaxFramesInFlight;

        FrameSyncSlot& slot = m_impl->frames[m_impl->frameSlot];
        slot.lineArenaOffset = 0;
        if (slot.retiredObjects != nil) {
            [slot.retiredObjects removeAllObjects];
        }

        m_impl->frameCommandBuffer = nil;

        ImGui_ImplMetal_NewFrame(m_impl->imguiFrameRpd);
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
    }
}

void MetalBackend::endFrame() {
    if (!m_impl->initialized || !m_impl->inFrame) {
        return;
    }

    @autoreleasepool {
        ImGui::Render();

        const ImGuiIO& io = ImGui::GetIO();
        const bool viewportsEnabled = (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
        const bool hasSecondaryViewports =
            viewportsEnabled && (ImGui::GetPlatformIO().Viewports.Size > 1);

        // Secondary OS platform windows render via ImGui_ImplMetal's per-window MTLCommandQueue.
        // Flush and await any offscreen viewport passes first so secondary windows read completed
        // textures with zero cross-queue data races.
        if (m_impl->frameCommandBuffer != nil && hasSecondaryViewports) {
            [m_impl->frameCommandBuffer commit];
            [m_impl->frameCommandBuffer waitUntilCompleted];
            m_impl->frameCommandBuffer = nil;
        }

        int pixelWidth = 0;
        int pixelHeight = 0;
        SDL_GetWindowSizeInPixels(m_impl->window, &pixelWidth, &pixelHeight);
        const bool notMinimized =
            (SDL_GetWindowFlags(m_impl->window) & SDL_WINDOW_MINIMIZED) == 0;
        NSWindow* nsWindow = getCocoaWindow(m_impl->window);
        // Calling -[CAMetalLayer nextDrawable] while fully occluded can stall for ~1s on macOS;
        // always render the first frame so the window appears cleanly without initial flicker.
        const bool notOccluded =
            (nsWindow == nil) ||
            (([nsWindow occlusionState] & NSWindowOcclusionStateVisible) != 0) ||
            m_impl->firstFrame;
        const bool mainVisible =
            pixelWidth > 0 && pixelHeight > 0 && notMinimized && notOccluded;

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
            if (drawable != nil) {
                if (m_impl->frameCommandBuffer == nil) {
                    m_impl->frameCommandBuffer = [m_impl->commandQueue commandBuffer];
                }
                if (m_impl->frameCommandBuffer != nil) {
                    MTLRenderPassDescriptor* presentRpd =
                        [MTLRenderPassDescriptor renderPassDescriptor];
                    presentRpd.colorAttachments[0].texture = drawable.texture;
                    presentRpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    presentRpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    presentRpd.colorAttachments[0].clearColor =
                        MTLClearColorMake(0.09, 0.10, 0.12, 1.0);

                    id<MTLRenderCommandEncoder> renderEncoder =
                        [m_impl->frameCommandBuffer renderCommandEncoderWithDescriptor:presentRpd];
                    if (renderEncoder != nil) {
                        ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(),
                                                       m_impl->frameCommandBuffer, renderEncoder);
                        [renderEncoder endEncoding];
                    }
                    [m_impl->frameCommandBuffer presentDrawable:drawable];
                    m_impl->firstFrame = false;
                }
            }
        }

        if (m_impl->frameCommandBuffer != nil) {
            dispatch_semaphore_t sem = m_impl->inFlightSemaphore;
            [m_impl->frameCommandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cmd) {
                (void)cmd;
                dispatch_semaphore_signal(sem);
            }];
            [m_impl->frameCommandBuffer commit];
            m_impl->frameCommandBuffer = nil;
        } else if (m_impl->inFlightSemaphore != nil) {
            dispatch_semaphore_signal(m_impl->inFlightSemaphore);
        }
        m_impl->inFrame = false;

        if (viewportsEnabled) {
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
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
    if (!m_impl->initialized) {
        return {};
    }

    @autoreleasepool {
        const size_t slot =
            std::min<size_t>(request.viewportSlot, m_impl->viewportTargets.size() - 1u);
        const uint32_t pixelWidth =
            std::clamp<uint32_t>(request.pixelWidth, 1u, m_impl->maxTextureSize);
        const uint32_t pixelHeight =
            std::clamp<uint32_t>(request.pixelHeight, 1u, m_impl->maxTextureSize);

        MetalOffscreenTarget& target = m_impl->viewportTargets[slot];
        if (const auto res = m_impl->ensureOffscreenTarget(target, pixelWidth, pixelHeight);
            res.isErr()) {
            core::logError("Metal", res.error());
            return {};
        }

        m_impl->pruneMeshCache(scene);
        m_impl->pruneTextureCache(scene);

        ViewportRenderRequest clampedRequest = request;
        clampedRequest.pixelWidth = pixelWidth;
        clampedRequest.pixelHeight = pixelHeight;
        buildViewportDrawList(scene, clampedRequest, m_impl->drawList);

        // Pre-upload any newly referenced meshes and mipmapped albedo textures BEFORE opening
        // the render command encoder so blit mipmap generation never nests inside an active pass.
        for (const MeshDrawItem& item : m_impl->drawList.meshItems) {
            if (item.primitive == scene::PrimitiveType::Mesh && item.mesh && !item.mesh->empty()) {
                (void)m_impl->getOrUploadMesh(item.mesh);
            }
            if (m_impl->drawList.shadingMode != ShadingMode::Wireframe && item.albedoTexture) {
                (void)m_impl->getOrUploadTexture(item.albedoTexture);
            }
        }

        // Right-handed Metal [0, 1] depth projection (NDC +Y up -> top row of MTLTexture).
        const glm::mat4 view = clampedRequest.camera.viewMatrix();
        const glm::mat4 proj = clampedRequest.camera.projectionMatrixZO(m_impl->drawList.aspect);
        const glm::mat4 viewProj = proj * view;

        if (m_impl->frameCommandBuffer == nil) {
            m_impl->frameCommandBuffer = [m_impl->commandQueue commandBuffer];
            if (m_impl->frameCommandBuffer == nil) {
                core::logError("Metal", "Failed to create Metal command buffer for viewport");
                return {};
            }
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

        id<MTLRenderCommandEncoder> encoder =
            [m_impl->frameCommandBuffer renderCommandEncoderWithDescriptor:rpd];
        if (encoder == nil) {
            core::logError("Metal", "Failed to create Metal render command encoder");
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
            copyVec3WithW(frameUniforms.cameraForwardAndLightCount, m_impl->drawList.cameraForward,
                          static_cast<float>(lightCount));

            for (uint32_t i = 0; i < lightCount; ++i) {
                const PreviewLight& pl = m_impl->drawList.lights[i];
                copyVec3WithW(frameUniforms.lightPosDirAndType[i], pl.positionOrDirection,
                              pl.isDirectional ? 1.0f : 0.0f);
                copyVec3WithW(frameUniforms.lightColorIntensity[i], pl.colorIntensity, 0.0f);
            }

            const auto drawMeshPass = [&](bool wireframePass, bool overlayOnShaded) {
                [encoder setRenderPipelineState:m_impl->meshPipeline];
                [encoder setDepthStencilState:m_impl->depthLessWrite];
                [encoder setTriangleFillMode:(wireframePass ? MTLTriangleFillModeLines
                                                            : MTLTriangleFillModeFill)];
                [encoder setDepthBias:(wireframePass ? 0.0f : 1.0f)
                           slopeScale:(wireframePass ? 0.0f : 1.0f)
                                clamp:0.0f];
                [encoder setVertexBytes:&frameUniforms length:sizeof(frameUniforms) atIndex:1];
                [encoder setFragmentBytes:&frameUniforms length:sizeof(frameUniforms) atIndex:1];
                [encoder setFragmentSamplerState:m_impl->albedoSampler atIndex:0];

                for (const MeshDrawItem& item : m_impl->drawList.meshItems) {
                    const MetalMeshBuffers* meshBufs = nullptr;
                    if (item.primitive == scene::PrimitiveType::Mesh) {
                        if (!item.mesh || item.mesh->empty()) {
                            continue;
                        }
                        const CachedMetalMesh* cached = m_impl->getOrUploadMesh(item.mesh);
                        if (cached == nullptr || !cached->buffers.valid()) {
                            continue;
                        }
                        meshBufs = &cached->buffers;
                    } else {
                        const auto primIdx = static_cast<size_t>(item.primitive);
                        if (primIdx >= m_impl->primitiveMeshes.size() ||
                            !m_impl->primitiveMeshes[primIdx].valid()) {
                            continue;
                        }
                        meshBufs = &m_impl->primitiveMeshes[primIdx];
                    }

                    // Odd negative scale flips screen-space triangle winding; match front-facing
                    // winding so MSL [[front_facing]] agrees with outward normalMatrix directions.
                    [encoder setFrontFacingWinding:(item.negativeDeterminant
                                                        ? MTLWindingClockwise
                                                        : MTLWindingCounterClockwise)];

                    id<MTLTexture> boundTex = m_impl->whiteFallbackTexture;
                    float hasAlbedoTex = 0.0f;
                    float albedoTexIsSrgb = 0.0f;
                    if (!wireframePass && item.albedoTexture) {
                        if (const CachedMetalTexture* cachedTex =
                                m_impl->getOrUploadTexture(item.albedoTexture);
                            cachedTex != nullptr && cachedTex->texture != nil) {
                            boundTex = cachedTex->texture;
                            hasAlbedoTex = 1.0f;
                            albedoTexIsSrgb = item.albedoTextureIsSrgb ? 1.0f : 0.0f;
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
                    copyVec3WithW(objUniforms.wireframeColorAndPad, wireColor, 0.0f);
                    objUniforms.flags[0] = item.selected ? 1.0f : 0.0f;
                    objUniforms.flags[1] = wireframePass ? 1.0f : 0.0f;
                    objUniforms.flags[2] = 0.0f;
                    objUniforms.flags[3] = 0.0f;

                    [encoder setVertexBuffer:meshBufs->vertexBuffer offset:0 atIndex:0];
                    [encoder setVertexBytes:&objUniforms length:sizeof(objUniforms) atIndex:2];
                    [encoder setFragmentBytes:&objUniforms length:sizeof(objUniforms) atIndex:2];
                    [encoder setFragmentTexture:boundTex atIndex:0];
                    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:meshBufs->indexCount
                                         indexType:MTLIndexTypeUInt32
                                       indexBuffer:meshBufs->indexBuffer
                                 indexBufferOffset:0];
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

        [encoder endEncoding];
        // Release scene shared_ptr references between viewports while retaining vector capacities.
        m_impl->drawList.clear();

        // Metal textures have top-left origin matching Dear ImGui UVs directly (no Y-flip).
        return ViewportTexture{
            static_cast<ImTextureID>(
                reinterpret_cast<uintptr_t>((__bridge void*)target.colorTexture)),
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
        };
    }
}

ViewportTexture MetalBackend::updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                 uint32_t height,
                                                 std::span<const uint8_t> rgba8) {
    if (!m_impl->initialized || width == 0u || height == 0u) {
        return {};
    }

    const size_t expectedBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (rgba8.size() < expectedBytes) {
        core::logWarn("Metal", "updateImageTexture received undersized RGBA8 buffer");
        return {};
    }

    @autoreleasepool {
        const TextureDimensions clamped =
            computeClampedTextureSize(width, height, m_impl->maxTextureSize);
        const uint32_t uploadWidth = clamped.width;
        const uint32_t uploadHeight = clamped.height;

        std::vector<uint8_t> previewBuf;
        const uint8_t* uploadData = rgba8.data();
        if (uploadWidth != width || uploadHeight != height) {
            previewBuf = downsampleRgba8Area(rgba8, width, height, uploadWidth, uploadHeight);
            uploadData = previewBuf.data();
        }

        MetalImageSlot& slot = m_impl->imageSlots[imageSlot];
        if (slot.texture == nil || slot.width != uploadWidth || slot.height != uploadHeight) {
            m_impl->retireObject(slot.texture);
            slot = MetalImageSlot{};

            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:uploadWidth
                                                                  height:uploadHeight
                                                               mipmapped:YES];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = m_impl->cpuTextureStorageMode();

            id<MTLTexture> tex = [m_impl->device newTextureWithDescriptor:desc];
            if (tex == nil) {
                core::logError("Metal", "Failed to allocate Metal image display texture");
                return {};
            }

            slot.texture = tex;
            slot.width = uploadWidth;
            slot.height = uploadHeight;
        }

        [slot.texture replaceRegion:MTLRegionMake2D(0, 0, uploadWidth, uploadHeight)
                        mipmapLevel:0
                          withBytes:uploadData
                        bytesPerRow:static_cast<NSUInteger>(uploadWidth) * 4u];
        m_impl->generateMipmapsSync(slot.texture);

        return ViewportTexture{
            static_cast<ImTextureID>(
                reinterpret_cast<uintptr_t>((__bridge void*)slot.texture)),
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
        };
    }
}

ViewportTexture MetalBackend::updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth,
                                                       uint32_t fullHeight, uint32_t dirtyX,
                                                       uint32_t dirtyY, uint32_t dirtyW,
                                                       uint32_t dirtyH,
                                                       std::span<const uint8_t> fullRgba8) {
    if (!m_impl->initialized || fullWidth == 0u || fullHeight == 0u) {
        return {};
    }

    auto it = m_impl->imageSlots.find(imageSlot);
    if (it == m_impl->imageSlots.end() || it->second.texture == nil ||
        it->second.width != fullWidth || it->second.height != fullHeight ||
        fullWidth > m_impl->maxTextureSize || fullHeight > m_impl->maxTextureSize ||
        dirtyW == 0u || dirtyH == 0u ||
        (dirtyX == 0u && dirtyY == 0u && dirtyW >= fullWidth && dirtyH >= fullHeight)) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    const size_t expectedBytes =
        static_cast<size_t>(fullWidth) * static_cast<size_t>(fullHeight) * 4u;
    if (fullRgba8.size() < expectedBytes || dirtyX >= fullWidth || dirtyY >= fullHeight) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    @autoreleasepool {
        const uint32_t clampedW = std::min(dirtyW, fullWidth - dirtyX);
        const uint32_t clampedH = std::min(dirtyH, fullHeight - dirtyY);
        const uint8_t* subPtr =
            fullRgba8.data() + (static_cast<size_t>(dirtyY) * static_cast<size_t>(fullWidth) +
                                static_cast<size_t>(dirtyX)) *
                                   4u;

        MetalImageSlot& slot = it->second;
        [slot.texture replaceRegion:MTLRegionMake2D(dirtyX, dirtyY, clampedW, clampedH)
                        mipmapLevel:0
                          withBytes:subPtr
                        bytesPerRow:static_cast<NSUInteger>(fullWidth) * 4u];
        m_impl->generateMipmapsSync(slot.texture);

        return ViewportTexture{
            static_cast<ImTextureID>(
                reinterpret_cast<uintptr_t>((__bridge void*)slot.texture)),
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
        };
    }
}

} // namespace rs::gfx::metal
