#include "render/denoiser.hpp"

#if defined(RS_HAS_OIDN)
#include <algorithm>
#include <cmath>
#include <mutex>
#include <OpenImageDenoise/oidn.h>
#include <string>
#include <vector>
#endif

namespace rs::render {

namespace {

#if defined(RS_HAS_OIDN)

[[nodiscard]] bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire);
}

bool oidnProgressMonitor(void* userPtr, double /*n*/) {
    const auto* cancelFlag = static_cast<const std::atomic<bool>*>(userPtr);
    return !isCancelled(cancelFlag);
}

struct OidnDeviceHolder {
    std::mutex mutex;
    OIDNDevice device = nullptr;
    bool initialized = false;

    ~OidnDeviceHolder() {
        if (device != nullptr) {
            oidnReleaseDevice(device);
            device = nullptr;
        }
    }

    bool ensureDeviceLocked(std::string& outError) {
        if (initialized) {
            return device != nullptr;
        }
        initialized = true;
        device = oidnNewDevice(OIDN_DEVICE_TYPE_DEFAULT);
        if (device == nullptr) {
            device = oidnNewDevice(OIDN_DEVICE_TYPE_CPU);
        }
        if (device == nullptr) {
            outError = "Intel OIDN failed to initialize any compute or CPU device.";
            return false;
        }
        oidnCommitDevice(device);
        const char* errMsg = nullptr;
        if (oidnGetDeviceError(device, &errMsg) != OIDN_ERROR_NONE) {
            outError = std::string{"Intel OIDN device error: "} +
                       (errMsg != nullptr ? errMsg : "unknown error");
            oidnReleaseDevice(device);
            device = nullptr;
            return false;
        }
        return true;
    }
};

OidnDeviceHolder& sharedOidnDevice() {
    static OidnDeviceHolder s_holder;
    return s_holder;
}

class OidnDenoiser final : public IDenoiser {
public:
    [[nodiscard]] scene::DenoiserBackend backend() const noexcept override {
        return scene::DenoiserBackend::Oidn;
    }

    [[nodiscard]] std::string_view displayName() const noexcept override {
        return "Intel OIDN (Neural)";
    }

    [[nodiscard]] bool isAvailable() const noexcept override {
        OidnDeviceHolder& holder = sharedOidnDevice();
        std::scoped_lock lock(holder.mutex);
        std::string ignoredErr;
        return holder.ensureDeviceLocked(ignoredErr);
    }

    [[nodiscard]] core::Result<void> denoise(scene::Framebuffer& framebuffer,
                                             const DenoiserParams& params) const override {
        if (isCancelled(params.cancelFlag)) {
            return core::Result<void>::ok();
        }
        scene::Framebuffer::DenoiseSnapshot snap{};
        if (!framebuffer.snapshotForDenoise(snap)) {
            return core::Result<void>::ok();
        }
        if (isCancelled(params.cancelFlag)) {
            return core::Result<void>::ok();
        }

        const size_t pixelCount =
            static_cast<size_t>(snap.width) * static_cast<size_t>(snap.height);
        std::vector<glm::vec3> outputLinear(pixelCount, glm::vec3{0.0f});

        {
            OidnDeviceHolder& holder = sharedOidnDevice();
            std::scoped_lock lock(holder.mutex);
            std::string errMsg;
            if (!holder.ensureDeviceLocked(errMsg)) {
                return core::Result<void>::err(std::move(errMsg));
            }

            OIDNFilter filter = oidnNewFilter(holder.device, "RT");
            if (filter == nullptr) {
                return core::Result<void>::err("Intel OIDN failed to create RT filter.");
            }

            const size_t rowStride = static_cast<size_t>(snap.width) * sizeof(glm::vec3);
            const size_t byteSize = pixelCount * sizeof(glm::vec3);

            OIDNBuffer colorBuf = oidnNewBuffer(holder.device, byteSize);
            OIDNBuffer outputBuf = oidnNewBuffer(holder.device, byteSize);
            OIDNBuffer albedoBuf =
                snap.hasGuides ? oidnNewBuffer(holder.device, byteSize) : nullptr;
            OIDNBuffer normalBuf =
                snap.hasGuides ? oidnNewBuffer(holder.device, byteSize) : nullptr;

            auto cleanup = [&]() noexcept {
                if (normalBuf != nullptr) {
                    oidnReleaseBuffer(normalBuf);
                }
                if (albedoBuf != nullptr) {
                    oidnReleaseBuffer(albedoBuf);
                }
                if (outputBuf != nullptr) {
                    oidnReleaseBuffer(outputBuf);
                }
                if (colorBuf != nullptr) {
                    oidnReleaseBuffer(colorBuf);
                }
                oidnReleaseFilter(filter);
            };

            if (colorBuf == nullptr || outputBuf == nullptr ||
                (snap.hasGuides && (albedoBuf == nullptr || normalBuf == nullptr))) {
                cleanup();
                return core::Result<void>::err("Intel OIDN failed to allocate image buffers.");
            }

            oidnWriteBuffer(colorBuf, 0u, byteSize, snap.linearRgb.data());
            oidnSetFilterImage(filter, "color", colorBuf, OIDN_FORMAT_FLOAT3, snap.width,
                               snap.height, 0u, sizeof(glm::vec3), rowStride);
            if (snap.hasGuides) {
                oidnWriteBuffer(albedoBuf, 0u, byteSize, snap.auxAlbedo.data());
                oidnWriteBuffer(normalBuf, 0u, byteSize, snap.auxNormal.data());
                oidnSetFilterImage(filter, "albedo", albedoBuf, OIDN_FORMAT_FLOAT3, snap.width,
                                   snap.height, 0u, sizeof(glm::vec3), rowStride);
                oidnSetFilterImage(filter, "normal", normalBuf, OIDN_FORMAT_FLOAT3, snap.width,
                                   snap.height, 0u, sizeof(glm::vec3), rowStride);
            }
            oidnSetFilterImage(filter, "output", outputBuf, OIDN_FORMAT_FLOAT3, snap.width,
                               snap.height, 0u, sizeof(glm::vec3), rowStride);
            oidnSetFilterBool(filter, "hdr", true);
            oidnSetFilterBool(filter, "cleanAux", false);
            if (params.cancelFlag != nullptr) {
                oidnSetFilterProgressMonitorFunction(
                    filter, &oidnProgressMonitor,
                    const_cast<void*>(static_cast<const void*>(params.cancelFlag)));
            }

            oidnCommitFilter(filter);
            oidnExecuteFilter(filter);

            const char* oidnErr = nullptr;
            const OIDNError errCode = oidnGetDeviceError(holder.device, &oidnErr);
            if (errCode == OIDN_ERROR_CANCELLED || isCancelled(params.cancelFlag)) {
                cleanup();
                return core::Result<void>::ok();
            }
            if (errCode != OIDN_ERROR_NONE) {
                std::string msg = std::string{"Intel OIDN execution failed: "} +
                                  (oidnErr != nullptr ? oidnErr : "unknown error");
                cleanup();
                return core::Result<void>::err(std::move(msg));
            }

            oidnReadBuffer(outputBuf, 0u, byteSize, outputLinear.data());
            cleanup();
        }

        if (isCancelled(params.cancelFlag)) {
            return core::Result<void>::ok();
        }

        for (glm::vec3& px : outputLinear) {
            px.r = std::isfinite(px.r) ? std::max(0.0f, px.r) : 0.0f;
            px.g = std::isfinite(px.g) ? std::max(0.0f, px.g) : 0.0f;
            px.b = std::isfinite(px.b) ? std::max(0.0f, px.b) : 0.0f;
        }

        (void)framebuffer.commitDenoisedLinear(snap.resizeGeneration, snap.width, snap.height,
                                               std::move(outputLinear), params.exposure,
                                               params.acesToneMap, params.cancelFlag);
        return core::Result<void>::ok();
    }
};

#else // !defined(RS_HAS_OIDN)

class UnavailableOidnDenoiser final : public IDenoiser {
public:
    [[nodiscard]] scene::DenoiserBackend backend() const noexcept override {
        return scene::DenoiserBackend::Oidn;
    }

    [[nodiscard]] std::string_view displayName() const noexcept override {
        return "Intel OIDN (Neural)";
    }

    [[nodiscard]] bool isAvailable() const noexcept override { return false; }

    [[nodiscard]] core::Result<void> denoise(scene::Framebuffer& /*framebuffer*/,
                                             const DenoiserParams& /*params*/) const override {
        return core::Result<void>::err(
            "Intel Open Image Denoise (OIDN) is not enabled in this build (configure CMake with "
            "-DRS_ENABLE_OIDN=ON).");
    }
};

#endif // defined(RS_HAS_OIDN)

} // namespace

namespace detail {

std::unique_ptr<IDenoiser> createOidnDenoiser() {
#if defined(RS_HAS_OIDN)
    return std::make_unique<OidnDenoiser>();
#else
    return std::make_unique<UnavailableOidnDenoiser>();
#endif
}

} // namespace detail

} // namespace rs::render
