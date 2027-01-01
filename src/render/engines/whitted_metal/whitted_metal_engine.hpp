#pragma once

#include "render/render_engine.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace rs::render::whitted_metal {

/// Native Apple Metal GPU Whitted/Blinn-Phong ray-tracing engine (`whitted_metal_gpu`).
/// Implements the full RaySplitter Whitted shading, analytic primitives, SAH BVH, anti-aliasing,
/// adaptive sampling, reconstruction filters, thin-lens DoF, sky gradient, and fog on Metal compute
/// pipelines using Apple Silicon unified shared memory.
class WhittedMetalEngine final : public IRenderEngine {
public:
    WhittedMetalEngine();
    ~WhittedMetalEngine() override;

    WhittedMetalEngine(const WhittedMetalEngine&) = delete;
    WhittedMetalEngine& operator=(const WhittedMetalEngine&) = delete;
    WhittedMetalEngine(WhittedMetalEngine&&) = delete;
    WhittedMetalEngine& operator=(WhittedMetalEngine&&) = delete;

    /// Returns true if a usable Metal GPU device is available on this macOS host.
    [[nodiscard]] static bool isAvailable() noexcept;

    /// Returns the active Metal GPU device name (e.g. "Apple M5 Max") or empty if unavailable.
    [[nodiscard]] static std::string deviceName();

    [[nodiscard]] const char* id() const noexcept override { return "whitted_metal_gpu"; }
    [[nodiscard]] const char* displayName() const noexcept override {
        return "Whitted (Metal GPU)";
    }

    [[nodiscard]] core::Result<void> startRender(std::shared_ptr<const SceneSnapshot> snapshot,
                                                 const RenderConfig& config,
                                                 scene::Framebuffer& targetFramebuffer) override;

    void cancel() noexcept override;
    void wait() override;

    [[nodiscard]] RenderProgress progress() const override;
    [[nodiscard]] bool isRunning() const noexcept override {
        return m_running.load(std::memory_order_acquire);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;

    std::mutex m_lifecycleMutex;
    mutable std::mutex m_progressMutex;
    std::chrono::steady_clock::time_point m_startTime{};
    RenderProgress m_progress{};
    alignas(128) std::atomic<bool> m_cancelRequested{false};
    std::atomic<bool> m_running{false};
    std::thread m_workerThread;
};

} // namespace rs::render::whitted_metal
