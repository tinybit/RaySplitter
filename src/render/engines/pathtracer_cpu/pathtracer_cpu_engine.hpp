#pragma once

#include "render/render_engine.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

namespace rs::render::pathtracer {

/// Progressive multithreaded CPU Monte Carlo PBR Path Tracer behind `IRenderEngine`.
/// Implements Heitz (2018) VNDF anisotropic GGX microfacet specular, clearcoat, smooth & rough
/// dielectric glass with Beer-Lambert volume absorption, Next-Event Estimation + Power-Heuristic
/// MIS across Point, Directional, Area softbox lights & 2D-CDF HDRI environment maps, Russian
/// Roulette, thin-lens DoF, and two-level 4-wide SIMD TLAS/BLAS4/Tri4 traversal.
class PathTracerCpuEngine final : public IRenderEngine {
public:
    PathTracerCpuEngine() = default;
    ~PathTracerCpuEngine() override;

    PathTracerCpuEngine(const PathTracerCpuEngine&) = delete;
    PathTracerCpuEngine& operator=(const PathTracerCpuEngine&) = delete;

    [[nodiscard]] const char* id() const noexcept override { return "pathtracer_cpu"; }
    [[nodiscard]] const char* displayName() const noexcept override { return "Path Tracer (CPU)"; }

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
    void joinCoordinatorLocked();

    std::mutex m_lifecycleMutex;
    std::atomic<bool> m_running{false};
    std::atomic<bool> m_cancelRequested{false};
    std::atomic<uint32_t> m_tilesCompleted{0};
    std::atomic<uint64_t> m_raysCast{0};
    std::atomic<uint64_t> m_samplesEvaluated{0};
    std::atomic<uint64_t> m_pixelsCompleted{0};

    mutable std::mutex m_stateMutex;
    RenderProgress m_progress{};
    std::chrono::steady_clock::time_point m_startTime{};
    const char* m_staticErrorMessage = nullptr; // Allocation-free OOM/fatal error literal
    std::thread m_coordinatorThread;
};

} // namespace rs::render::pathtracer
