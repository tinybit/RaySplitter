#include "render/denoiser.hpp"

#include "core/log.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace rs::render {

namespace {

[[nodiscard]] bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire);
}

class SvgfDenoiser final : public IDenoiser {
public:
    [[nodiscard]] scene::DenoiserBackend backend() const noexcept override {
        return scene::DenoiserBackend::Svgf;
    }

    [[nodiscard]] std::string_view displayName() const noexcept override {
        return "SVGF (Built-in)";
    }

    [[nodiscard]] bool isAvailable() const noexcept override { return true; }

    [[nodiscard]] core::Result<void> denoise(scene::Framebuffer& framebuffer,
                                             const DenoiserParams& params) const override {
        // Direct delegation guarantees bit-for-bit identical output to pre-existing SVGF.
        framebuffer.applyEdgePreservingDenoise(params.exposure, params.acesToneMap,
                                               params.iterations, params.strength,
                                               params.cancelFlag);
        return core::Result<void>::ok();
    }
};

#if !defined(__APPLE__)
class UnavailableMetalFxDenoiser final : public IDenoiser {
public:
    [[nodiscard]] scene::DenoiserBackend backend() const noexcept override {
        return scene::DenoiserBackend::MetalFx;
    }

    [[nodiscard]] std::string_view displayName() const noexcept override {
        return "Apple MetalFX (Neural)";
    }

    [[nodiscard]] bool isAvailable() const noexcept override { return false; }

    [[nodiscard]] core::Result<void> denoise(scene::Framebuffer& /*framebuffer*/,
                                             const DenoiserParams& /*params*/) const override {
        return core::Result<void>::err(
            "Apple MetalFX neural denoiser is only available on macOS with Apple Silicon.");
    }
};
#endif

} // namespace

#if !defined(__APPLE__)
namespace detail {
std::unique_ptr<IDenoiser> createMetalFxDenoiser() {
    return std::make_unique<UnavailableMetalFxDenoiser>();
}
} // namespace detail
#endif

std::string_view denoiserBackendToString(scene::DenoiserBackend backend) noexcept {
    switch (backend) {
    case scene::DenoiserBackend::Svgf:
        return "svgf";
    case scene::DenoiserBackend::MetalFx:
        return "metalfx";
    case scene::DenoiserBackend::Oidn:
        return "oidn";
    }
    return "svgf";
}

std::string_view denoiserBackendDisplayName(scene::DenoiserBackend backend) noexcept {
    switch (backend) {
    case scene::DenoiserBackend::Svgf:
        return "SVGF (Built-in)";
    case scene::DenoiserBackend::MetalFx:
        return "Apple MetalFX (Neural)";
    case scene::DenoiserBackend::Oidn:
        return "Intel OIDN (Neural)";
    }
    return "SVGF (Built-in)";
}

std::optional<scene::DenoiserBackend> parseDenoiserBackend(std::string_view text) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (unsigned char ch : text) {
        if (!std::isspace(ch)) {
            lower.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (lower == "svgf" || lower == "atrous" || lower == "bilateral") {
        return scene::DenoiserBackend::Svgf;
    }
    if (lower == "metalfx" || lower == "metal_fx" || lower == "metal-fx") {
        return scene::DenoiserBackend::MetalFx;
    }
    if (lower == "oidn" || lower == "openimagedenoise" || lower == "intel_oidn" ||
        lower == "intel-oidn") {
        return scene::DenoiserBackend::Oidn;
    }
    return std::nullopt;
}

std::unique_ptr<IDenoiser> createDenoiser(scene::DenoiserBackend backend) {
    switch (backend) {
    case scene::DenoiserBackend::Svgf:
        return std::make_unique<SvgfDenoiser>();
    case scene::DenoiserBackend::MetalFx:
        return detail::createMetalFxDenoiser();
    case scene::DenoiserBackend::Oidn:
        return detail::createOidnDenoiser();
    }
    return std::make_unique<SvgfDenoiser>();
}

bool isDenoiserBackendAvailable(scene::DenoiserBackend backend) noexcept {
    switch (backend) {
    case scene::DenoiserBackend::Svgf:
        return true;
    case scene::DenoiserBackend::MetalFx:
    case scene::DenoiserBackend::Oidn:
        try {
            auto denoiser = createDenoiser(backend);
            return denoiser && denoiser->isAvailable();
        } catch (...) {
            return false;
        }
    }
    return false;
}

DenoiseOutcome applyDenoiser(scene::Framebuffer& framebuffer, const DenoiserParams& params) {
    DenoiseOutcome outcome{};
    outcome.requested = params.backend;
    outcome.executed = scene::DenoiserBackend::Svgf;

    if (isCancelled(params.cancelFlag)) {
        outcome.cancelled = true;
        return outcome;
    }

    if (params.backend == scene::DenoiserBackend::Svgf) {
        framebuffer.applyEdgePreservingDenoise(params.exposure, params.acesToneMap,
                                               params.iterations, params.strength,
                                               params.cancelFlag);
        outcome.executed = scene::DenoiserBackend::Svgf;
        outcome.cancelled = isCancelled(params.cancelFlag);
        return outcome;
    }

    auto denoiser = createDenoiser(params.backend);
    if (denoiser && denoiser->isAvailable()) {
        auto res = denoiser->denoise(framebuffer, params);
        if (res.isOk()) {
            outcome.executed = params.backend;
            outcome.cancelled = isCancelled(params.cancelFlag);
            return outcome;
        }
        if (isCancelled(params.cancelFlag)) {
            outcome.cancelled = true;
            return outcome;
        }
        outcome.fellBackToSvgf = true;
        outcome.fallbackReason = res.error();
    } else {
        outcome.fellBackToSvgf = true;
        outcome.fallbackReason =
            std::string{denoiserBackendDisplayName(params.backend)} +
            " is unavailable on this host; falling back to built-in SVGF denoiser.";
    }

    core::logWarn("Denoiser", outcome.fallbackReason);
    framebuffer.applyEdgePreservingDenoise(params.exposure, params.acesToneMap, params.iterations,
                                           params.strength, params.cancelFlag);
    outcome.executed = scene::DenoiserBackend::Svgf;
    outcome.cancelled = isCancelled(params.cancelFlag);
    return outcome;
}

} // namespace rs::render
