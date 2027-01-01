#pragma once

#include "render/render_engine.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace rs::render::pathtracer_metal {

/// Native Apple Metal GPU progressive Monte Carlo PBR Path Tracer behind `IRenderEngine`.
/// Full feature parity with `PathTracerCpuEngine` (Heitz VNDF anisotropic GGX, clearcoat, rough &
/// smooth Beer-Lambert glass, Area/Point/Directional lights + 2D-CDF HDRI NEE/MIS, two-level
/// TLAS + per-mesh BLAS, surface textures & normal maps, thin-lens DoF, progressive passes).
class PathTracerMetalEngine final : public IRenderEngine {
public:
    PathTracerMetalEngine();
    ~PathTracerMetalEngine() override;

    PathTracerMetalEngine(const PathTracerMetalEngine&) = delete;
    PathTracerMetalEngine& operator=(const PathTracerMetalEngine&) = delete;
    PathTracerMetalEngine(PathTracerMetalEngine&&) = delete;
    PathTracerMetalEngine& operator=(PathTracerMetalEngine&&) = delete;

    [[nodiscard]] static bool isAvailable() noexcept;
    [[nodiscard]] static std::string deviceName();

    [[nodiscard]] const char* id() const noexcept override { return "pathtracer_metal_gpu"; }
    [[nodiscard]] const char* displayName() const noexcept override {
        return "Path Tracer (Metal GPU)";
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
    mutable std::mutex m_stateMutex;
    std::chrono::steady_clock::time_point m_startTime{};
    RenderProgress m_progress{};

    std::atomic<bool> m_running{false};
    std::atomic<bool> m_cancelRequested{false};
    std::atomic<uint32_t> m_passesCompleted{0};
    std::atomic<uint64_t> m_raysCast{0};
    std::atomic<uint64_t> m_samplesEvaluated{0};
    std::atomic<uint64_t> m_pixelsCompleted{0};
    std::atomic<const char*> m_staticErrorMessage{nullptr};

    std::thread m_workerThread;
};

} // namespace rs::render::pathtracer_metal
