#pragma once

#include "render/render_engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rs::render::whitted {

/// Multithreaded CPU Whitted-style ray tracer with Blinn-Phong shading, hard/transmissive shadows,
/// recursive mirror reflections, dielectric Snell + Schlick Fresnel refraction, Binned-SAH BVH
/// traversal, PBRT-style Film-Tile Splatting (zero-atomic per-tile ring seams), thin-lens DoF,
/// and optional distance fog.
class WhittedCpuEngine final : public IRenderEngine {
public:
    WhittedCpuEngine() = default;
    ~WhittedCpuEngine() override;

    WhittedCpuEngine(const WhittedCpuEngine&) = delete;
    WhittedCpuEngine& operator=(const WhittedCpuEngine&) = delete;

    [[nodiscard]] const char* id() const noexcept override { return "whitted_cpu"; }
    [[nodiscard]] const char* displayName() const noexcept override { return "Whitted (CPU)"; }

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
    struct TileRect {
        uint32_t x0 = 0;
        uint32_t y0 = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t gridX = 0;
        uint32_t gridY = 0;
    };

    struct TileSeamStorage;

    void workerLoop(std::shared_ptr<const SceneSnapshot> snapshot, RenderConfig config,
                    scene::Framebuffer* framebuffer, std::shared_ptr<TileSeamStorage> seamStorage);
    void joinWorkersLocked();

    std::mutex m_lifecycleMutex;
    std::vector<std::thread> m_workers;
    std::vector<TileRect> m_tiles;

    // Separate read-mostly cancel flag onto its own cache line to avoid false sharing with
    // per-tile atomic progress counters.
    alignas(128) std::atomic<bool> m_cancelRequested{false};
    alignas(128) std::atomic<bool> m_running{false};
    std::atomic<uint32_t> m_startGate{0}; // 0 = waiting for setup, 1 = go, 2 = setup aborted
    std::atomic<uint32_t> m_nextTile{0};
    std::atomic<uint32_t> m_nextSeamTile{0};
    std::atomic<uint32_t> m_phase1Remaining{0};
    std::atomic<uint32_t> m_tilesCompleted{0};
    std::atomic<uint32_t> m_tilesTotal{0};
    std::atomic<uint32_t> m_activeWorkers{0};
    std::atomic<uint64_t> m_raysCast{0};
    std::atomic<uint64_t> m_samplesEvaluated{0};
    std::atomic<uint64_t> m_pixelsCompleted{0};

    mutable std::mutex m_stateMutex;
    RenderState m_state = RenderState::Idle;
    std::chrono::steady_clock::time_point m_startTime{};
    double m_setupTimeMs = 0.0;
    double m_finalElapsedMs = 0.0;
    std::atomic<bool> m_finalizing{false};
    std::string m_errorMessage;
    const char* m_staticErrorMessage = nullptr; // Allocation-free OOM/fatal worker error literal
};

} // namespace rs::render::whitted
