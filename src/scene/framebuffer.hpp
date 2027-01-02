#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <glm/glm.hpp>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace rs::scene {

struct DirtyRect {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    [[nodiscard]] bool valid() const noexcept { return width > 0u && height > 0u; }
};

/// Linear HDR accumulation buffer + tonemapped sRGB RGBA8 display buffer.
/// Shared contract between IRenderEngine and IViewportBackend::updateImageTexture.
///
/// Lock-free worker tile path:
/// - Concurrent worker tile/strip commits (`writeTile`, `writeMaskedTile`, `writePreResolvedStrip`)
///   acquire only a thread-local cache-line-isolated atomic stripe (`StripedRwGate` — zero
///   `std::shared_mutex`, zero internal mutex, zero cross-core cache-line bouncing) while keeping
///   contiguous plain `std::vector` storage for full SIMD `std::memcpy` memory bandwidth.
/// - Dirty bounding box `(minX, minY, maxX, maxY)` is packed into one 64-bit
/// `std::atomic<uint64_t>`
///   for single-instruction CAS expansion and tear-free snapshot claiming.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(uint32_t width, uint32_t height);

    void resize(uint32_t width, uint32_t height);
    void clear(const glm::vec3& linearColor = glm::vec3{0.0f}, float exposure = 1.0f,
               bool acesToneMap = false);

    /// Single-pass resize + clear avoiding double initialization of large buffers when resolution
    /// changes (reuses existing allocations when dimensions already match).
    void resizeAndClear(uint32_t width, uint32_t height,
                        const glm::vec3& linearColor = glm::vec3{0.0f}, float exposure = 1.0f,
                        bool acesToneMap = false);

    /// Writes a single linear RGB pixel and updates the corresponding sRGB RGBA8 texel.
    /// Intended for single-threaded callers; multithreaded engines should use writeTile().
    void setPixelLinear(uint32_t x, uint32_t y, const glm::vec3& linearRgb);

    /// Lock-freely commits a rendered rectangular tile (row-major, tileWidth * tileHeight),
    /// applying exposure, optional ACES filmic tone mapping, and IEC 61966-2-1 linear-to-sRGB
    /// encoding into RGBA8, then increments the revision counter.
    void writeTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                   std::span<const glm::vec3> linearTile, float exposure = 1.0f,
                   bool acesToneMap = false);

    /// Like writeTile(), but commits only pixels where `writeMask[i] != 0` (used by splatting
    /// render engines to update tile cores and already-rendered neighbor filter seams cleanly).
    void writeMaskedTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                         std::span<const glm::vec3> linearTile, std::span<const uint8_t> writeMask,
                         float exposure = 1.0f, bool acesToneMap = false);

    /// Commits a contiguous full-width horizontal strip that has already been tone-mapped and
    /// sRGB-encoded (e.g., directly from a GPU compute buffer) using two contiguous memmove calls.
    void writePreResolvedStrip(uint32_t y0, uint32_t stripHeight,
                               std::span<const glm::vec3> linearStrip,
                               std::span<const uint8_t> rgba8Strip, uint32_t expectedWidth = 0u);

    /// Resets optional first-hit G-Buffer auxiliary channels (albedo + world normal) so subsequent
    /// denoise calls only use fresh AOVs when explicitly written by a render engine.
    void clearAuxBuffers();

    /// Lock-freely commits a tile of first-hit G-Buffer auxiliary channels (linear albedo RGB,
    /// unit world-space shading normal or `{0,0,0}` for sky, and optional per-pixel perceptual
    /// mean-luminance variance `Var(Y)/N` or `-1` for 1-SPP fallback) for SVGF variance-guided
    /// joint-bilateral denoising. Lazily allocates backing storage only when called.
    void writeAuxTile(uint32_t x0, uint32_t y0, uint32_t tileWidth, uint32_t tileHeight,
                      std::span<const glm::vec3> albedoTile, std::span<const glm::vec3> normalTile,
                      std::span<const float> varianceTile = {});

    /// Lock-freely commits a contiguous full-width horizontal strip of first-hit G-Buffer
    /// auxiliary channels (used by GPU compute engines). Lazily allocates backing storage only
    /// when called.
    void writeAuxStrip(uint32_t y0, uint32_t stripHeight, std::span<const glm::vec3> albedoStrip,
                       std::span<const glm::vec3> normalStrip,
                       std::span<const float> varianceStrip = {}, uint32_t expectedWidth = 0u);

    /// Converts all linear RGB pixels into sRGB RGBA8 (with optional exposure & ACES tone mapping)
    /// and bumps the revision counter.
    void resolveToRgba8(float exposure = 1.0f, bool acesToneMap = false);

    /// Applies an edge-preserving À-Trous bilateral denoiser in linear HDR space, then re-resolves
    /// to sRGB RGBA8 and bumps the revision counter. Snapshots inputs under a brief lock and
    /// performs filtering outside the gate so UI reads never freeze during denoising.
    void applyEdgePreservingDenoise(float exposure = 1.0f, bool acesToneMap = true,
                                    uint32_t iterations = 3u, float strength = 1.0f,
                                    const std::atomic<bool>* cancelFlag = nullptr);

    /// Off-lock snapshot of linear HDR color + optional G-Buffer guides for pluggable neural
    /// denoisers (MetalFX / OIDN) so UI uploads and pixel reads never stall during inference.
    struct DenoiseSnapshot {
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint64_t resizeGeneration = 0u;
        std::vector<glm::vec3> linearRgb;
        std::vector<glm::vec3> auxAlbedo;
        std::vector<glm::vec3> auxNormal;
        bool hasGuides = false;
    };

    /// Captures a sanitized linear HDR + optional G-Buffer guide snapshot under a brief lock.
    /// Returns false if the framebuffer is empty.
    [[nodiscard]] bool snapshotForDenoise(DenoiseSnapshot& outSnapshot) const;

    /// Resolves externally denoised linear HDR pixels to sRGB RGBA8 off-lock, then atomically
    /// commits them if `resizeGeneration` and dimensions still match. Returns true if committed.
    bool commitDenoisedLinear(uint64_t expectedGeneration, uint32_t expectedWidth,
                              uint32_t expectedHeight, std::vector<glm::vec3> denoisedLinear,
                              float exposure = 1.0f, bool acesToneMap = true,
                              const std::atomic<bool>* cancelFlag = nullptr);

    /// Thread-safely copies the current RGBA8 buffer and dimensions for UI upload or PNG export.
    /// Returns false if the framebuffer is empty (width == 0 || height == 0).
    [[nodiscard]] bool copyRgba8(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                 uint32_t& outHeight) const;

    /// Thread-safely updates ONLY the accumulated dirty bounding box into `inOutRgba8` (falling
    /// back to a full copy if `inOutRgba8` dimensions do not match) and atomically resets the
    /// 64-bit packed dirty box.
    [[nodiscard]] bool copyDirtyRgba8(std::vector<uint8_t>& inOutRgba8, uint32_t& outWidth,
                                      uint32_t& outHeight, DirtyRect& outDirtyRect);

    /// Thread-safely reads a single linear HDR pixel (used by RenderPanel pixel inspector).
    [[nodiscard]] std::optional<glm::vec3> sampleLinearPixel(uint32_t x, uint32_t y) const;

    void bumpRevision() noexcept { m_revision.fetch_add(1, std::memory_order_release); }

    [[nodiscard]] uint32_t width() const noexcept {
        return m_width.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint32_t height() const noexcept {
        return m_height.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t revision() const noexcept {
        return m_revision.load(std::memory_order_acquire);
    }

    /// Direct non-locking inspection spans intended strictly for single-threaded / post-wait use.
    /// Concurrent readers must use `copyRgba8()`, `copyDirtyRgba8()`, or `sampleLinearPixel()`.
    [[nodiscard]] std::span<const glm::vec3> linearPixels() const noexcept { return m_linearRgb; }
    [[nodiscard]] std::span<const uint8_t> rgba8Pixels() const noexcept { return m_rgba8; }
    [[nodiscard]] bool hasAuxBuffers() const noexcept {
        return m_hasAuxBuffers.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::span<const glm::vec3> auxAlbedoPixels() const noexcept {
        return m_auxAlbedo;
    }
    [[nodiscard]] std::span<const glm::vec3> auxNormalPixels() const noexcept {
        return m_auxNormal;
    }
    [[nodiscard]] bool hasAuxVariance() const noexcept {
        return m_hasAuxVariance.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::span<const float> auxVariancePixels() const noexcept {
        return m_auxVariance;
    }

private:
    /// Cache-line-striped lock-free reader/writer gate: concurrent disjoint tile writers touch
    /// only their own core-local 128-byte stripe (zero `std::shared_mutex`, zero internal mutex,
    /// zero cross-core lock cache-line invalidations).
    struct StripedRwGate {
        static constexpr size_t kStripeCount = 32;

        struct alignas(128) Stripe {
            std::atomic<uint32_t> active{0};
        };

        struct SharedGuard {
            StripedRwGate* gate = nullptr;
            size_t stripe = 0;

            SharedGuard(StripedRwGate* g, size_t s) noexcept : gate(g), stripe(s) {}
            ~SharedGuard() {
                if (gate != nullptr) {
                    gate->unlockShared(stripe);
                }
            }
            SharedGuard(const SharedGuard&) = delete;
            SharedGuard& operator=(const SharedGuard&) = delete;
            SharedGuard(SharedGuard&& other) noexcept : gate(other.gate), stripe(other.stripe) {
                other.gate = nullptr;
            }
            SharedGuard& operator=(SharedGuard&&) = delete;
        };

        struct ExclusiveGuard {
            StripedRwGate* gate = nullptr;
            std::unique_lock<std::mutex> lock;

            explicit ExclusiveGuard(StripedRwGate* g) : gate(g), lock(g->m_exclusiveMutex) {
                gate->lockExclusiveLocked();
            }
            ~ExclusiveGuard() {
                if (gate != nullptr) {
                    gate->unlockExclusiveLocked();
                }
            }
            ExclusiveGuard(const ExclusiveGuard&) = delete;
            ExclusiveGuard& operator=(const ExclusiveGuard&) = delete;
            ExclusiveGuard(ExclusiveGuard&&) = delete;
            ExclusiveGuard& operator=(ExclusiveGuard&&) = delete;
        };

        [[nodiscard]] static size_t threadStripe() noexcept {
            static std::atomic<size_t> s_nextStripe{0};
            thread_local const size_t kStripe =
                s_nextStripe.fetch_add(1u, std::memory_order_relaxed) & (kStripeCount - 1u);
            return kStripe;
        }

        [[nodiscard]] SharedGuard lockShared() noexcept {
            const size_t stripe = threadStripe();
            for (;;) {
                m_stripes[stripe].active.fetch_add(1u, std::memory_order_seq_cst);
                if (!m_exclusiveRequested.load(std::memory_order_seq_cst)) {
                    return SharedGuard{this, stripe};
                }
                m_stripes[stripe].active.fetch_sub(1u, std::memory_order_release);
                while (m_exclusiveRequested.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
        }

        void unlockShared(size_t stripe) noexcept {
            m_stripes[stripe].active.fetch_sub(1u, std::memory_order_release);
        }

        [[nodiscard]] ExclusiveGuard lockExclusive() { return ExclusiveGuard{this}; }

        void lockExclusiveLocked() noexcept {
            m_exclusiveRequested.store(true, std::memory_order_seq_cst);
            for (size_t i = 0; i < kStripeCount; ++i) {
                while (m_stripes[i].active.load(std::memory_order_seq_cst) != 0u) {
                    std::this_thread::yield();
                }
            }
        }

        void unlockExclusiveLocked() noexcept {
            m_exclusiveRequested.store(false, std::memory_order_release);
        }

        std::mutex m_exclusiveMutex;
        alignas(128) std::atomic<bool> m_exclusiveRequested{false};
        std::array<Stripe, kStripeCount> m_stripes{};
    };

    static constexpr uint64_t kEmptyDirtyBox = (uint64_t{0xFFFFu}) | (uint64_t{0xFFFFu} << 16u);

    void ensureAuxAllocated(bool needVariance);
    void markDirtyRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) noexcept;
    void markAllDirtyLocked() noexcept;
    void resetDirtyAtomic() noexcept;

    mutable StripedRwGate m_gate;
    std::atomic<uint32_t> m_width{0};
    std::atomic<uint32_t> m_height{0};
    uint64_t m_resizeGeneration = 0;
    std::vector<glm::vec3> m_linearRgb;
    std::vector<uint8_t> m_rgba8;
    std::vector<glm::vec3> m_auxAlbedo;
    std::vector<glm::vec3> m_auxNormal;
    std::vector<float> m_auxVariance;
    std::atomic<bool> m_hasAuxBuffers{false};
    std::atomic<bool> m_hasAuxVariance{false};
    std::atomic<uint64_t> m_revision{0};
    std::atomic<bool> m_dirtyOverflow{false};
    alignas(128) std::atomic<uint64_t> m_dirtyBox{kEmptyDirtyBox};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace rs::scene
