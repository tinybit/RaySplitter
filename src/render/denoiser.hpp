#pragma once

#include "core/result.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <atomic>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace rs::render {

/// Configuration passed into any `IDenoiser` backend.
struct DenoiserParams {
    scene::DenoiserBackend backend = scene::DenoiserBackend::Svgf;
    float exposure = 1.0f;
    bool acesToneMap = true;
    uint32_t iterations = 3u;
    float strength = 1.0f;

    // Optional right-handed world-to-view and view-to-clip ([0, 1] ZO depth) matrices for neural
    // denoisers such as Apple MetalFX (identity fallback when omitted).
    glm::mat4 worldToView{1.0f};
    glm::mat4 viewToClip{1.0f};

    const std::atomic<bool>* cancelFlag = nullptr;
};

/// Result metadata returned by `applyDenoiser(...)`.
struct DenoiseOutcome {
    scene::DenoiserBackend requested = scene::DenoiserBackend::Svgf;
    scene::DenoiserBackend executed = scene::DenoiserBackend::Svgf;
    bool fellBackToSvgf = false;
    bool cancelled = false;
    std::string fallbackReason;
};

/// Clean pluggable denoiser interface (Issue #83).
/// All implementations must run heavy filtering completely outside Framebuffer locks so UI
/// uploads and pixel inspection never stall.
class IDenoiser {
public:
    virtual ~IDenoiser() = default;

    [[nodiscard]] virtual scene::DenoiserBackend backend() const noexcept = 0;
    [[nodiscard]] virtual std::string_view displayName() const noexcept = 0;
    [[nodiscard]] virtual bool isAvailable() const noexcept = 0;
    [[nodiscard]] virtual core::Result<void> denoise(scene::Framebuffer& framebuffer,
                                                     const DenoiserParams& params) const = 0;
};

/// Canonical lowercase identifier ("svgf", "metalfx", "oidn").
[[nodiscard]] std::string_view denoiserBackendToString(scene::DenoiserBackend backend) noexcept;

/// Human-friendly display label for UI & logs.
[[nodiscard]] std::string_view denoiserBackendDisplayName(scene::DenoiserBackend backend) noexcept;

/// Case-insensitive parser accepting canonical names ("svgf", "metalfx", "oidn") and common
/// aliases ("metal_fx", "openimagedenoise").
[[nodiscard]] std::optional<scene::DenoiserBackend>
parseDenoiserBackend(std::string_view text) noexcept;

/// Returns true iff `backend` is both compiled in AND supported at runtime on this machine.
[[nodiscard]] bool isDenoiserBackendAvailable(scene::DenoiserBackend backend) noexcept;

/// Creates an `IDenoiser` instance for the requested backend (always returns non-null).
[[nodiscard]] std::unique_ptr<IDenoiser> createDenoiser(scene::DenoiserBackend backend);

/// Applies the requested denoiser backend to `framebuffer`, gracefully falling back to built-in
/// SVGF if a neural backend is unavailable or encounters a runtime error.
/// When `params.backend == DenoiserBackend::Svgf`, delegates directly to
/// `framebuffer.applyEdgePreservingDenoise(...)`, preserving SVGF bit-for-bit.
[[nodiscard]] DenoiseOutcome applyDenoiser(scene::Framebuffer& framebuffer,
                                           const DenoiserParams& params);

namespace detail {
[[nodiscard]] std::unique_ptr<IDenoiser> createMetalFxDenoiser();
[[nodiscard]] std::unique_ptr<IDenoiser> createOidnDenoiser();
} // namespace detail

} // namespace rs::render
