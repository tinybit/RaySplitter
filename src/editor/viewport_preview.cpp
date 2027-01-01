#include "editor/viewport_preview.hpp"

#include "core/log.hpp"
#include "render/registry.hpp"

#include <algorithm>
#include <cmath>
#include <thread>
#include <utility>

namespace rs::editor {

namespace {

constexpr uint32_t kPreviewImageSlot = 1u;
constexpr uint32_t kMinPreviewDim = 16u;
constexpr uint32_t kMaxGpuWhittedDim = 2560u;
constexpr uint32_t kMaxGpuPathTracerDim = 1920u;
constexpr uint32_t kMaxCpuWhittedDim = 1280u;
constexpr uint32_t kMaxCpuPathTracerDim = 1024u;
constexpr uint32_t kMaxGpuDraftDim = 960u;
constexpr uint32_t kMaxCpuDraftDim = 480u;
constexpr uint32_t kResizeDeadzonePx = 4u;

constexpr int64_t kProgressiveRevealThresholdMs = 90;
constexpr int64_t kProgressiveUploadIntervalMs = 45;
constexpr int64_t kRefineSettleDelayMs = 60;
constexpr int64_t kResizeSettleDelayMs = 110;

struct Dim2 {
    uint32_t width = kMinPreviewDim;
    uint32_t height = kMinPreviewDim;
};

[[nodiscard]] Dim2 computeAspectLockedDim(uint32_t framePxW, uint32_t framePxH, float targetAspect,
                                          float scale, uint32_t maxDim) noexcept {
    const float safeAspect = std::max(0.01f, targetAspect);
    float w = std::max(1.0f, static_cast<float>(framePxW) * scale);
    float h = w / safeAspect;
    const float targetH = std::max(1.0f, static_cast<float>(framePxH) * scale);
    if (h > targetH) {
        h = targetH;
        w = h * safeAspect;
    }

    const float maxF = static_cast<float>(maxDim);
    if (w > maxF) {
        const float k = maxF / w;
        w *= k;
        h *= k;
    }
    if (h > maxF) {
        const float k = maxF / h;
        w *= k;
        h *= k;
    }

    return Dim2{
        std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(w)), kMinPreviewDim, maxDim),
        std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(h)), kMinPreviewDim, maxDim),
    };
}

[[nodiscard]] bool dimsDifferSignificantly(uint32_t aW, uint32_t aH, uint32_t bW,
                                           uint32_t bH) noexcept {
    const uint32_t dw = (aW > bW) ? (aW - bW) : (bW - aW);
    const uint32_t dh = (aH > bH) ? (aH - bH) : (bH - aH);
    return dw >= kResizeDeadzonePx || dh >= kResizeDeadzonePx;
}

[[nodiscard]] bool isPathTracerEngine(std::string_view engineId) noexcept {
    return engineId.starts_with("pathtracer_");
}

} // namespace

ViewportPreview::~ViewportPreview() {
    shutdown();
}

bool ViewportPreview::isGpuEngine() const noexcept {
    return m_activeEngineId == "whitted_metal_gpu" || m_activeEngineId == "pathtracer_metal_gpu";
}

std::string ViewportPreview::shortEngineLabel() const {
    if (m_activeEngineId == "whitted_metal_gpu") {
        return "Whitted GPU";
    }
    if (m_activeEngineId == "pathtracer_metal_gpu") {
        return "Path Tracer GPU";
    }
    if (m_activeEngineId == "pathtracer_cpu") {
        return "Path Tracer CPU";
    }
    if (m_activeEngineId == "whitted_cpu") {
        return "Whitted CPU";
    }
    if (m_engine) {
        return m_engine->displayName();
    }
    return "Ray Tracer";
}

void ViewportPreview::recordFailure(std::string reason, uint64_t sceneVersion,
                                    const ViewportPreviewSettings& settings, uint32_t targetW,
                                    uint32_t targetH) {
    m_hasFailedPass = true;
    m_failedSceneVersion = sceneVersion;
    m_failedSettings = settings;
    m_failedTargetW = targetW;
    m_failedTargetH = targetH;
    m_failedEngineId = m_activeEngineId;
    m_lastError = std::move(reason);
    if (!m_lastError.empty()) {
        core::logError("ViewportPreview", m_lastError);
    }
}

bool ViewportPreview::matchesRecordedFailure(uint64_t sceneVersion,
                                             const ViewportPreviewSettings& settings,
                                             uint32_t targetW, uint32_t targetH) const noexcept {
    return m_hasFailedPass && m_failedSceneVersion == sceneVersion &&
           m_failedSettings == settings && m_failedEngineId == m_activeEngineId &&
           !dimsDifferSignificantly(m_failedTargetW, m_failedTargetH, targetW, targetH);
}

void ViewportPreview::clearFailure() noexcept {
    m_hasFailedPass = false;
    m_failedSceneVersion = 0;
    m_failedSettings = {};
    m_failedTargetW = 0;
    m_failedTargetH = 0;
    m_failedEngineId.clear();
    m_lastError.clear();
}

ViewportPreviewStatus ViewportPreview::buildStatus(bool paused) const {
    ViewportPreviewStatus status{};
    status.texture = m_displayTexture;
    status.hasTexture = m_displayTexture.valid();
    status.isRendering = m_inFlight && m_engine && m_engine->isRunning();
    status.isDraft = status.isRendering ? m_inFlightIsDraft : m_completedIsDraft;
    status.isPaused = paused && !status.isRendering;
    status.hasError = m_hasFailedPass && !status.isRendering;
    status.progress = status.isRendering ? m_engine->progress().fraction() : 1.0f;
    status.lastRenderMs = m_lastRenderMs;
    status.engineShortName = shortEngineLabel();
    status.lastError = m_lastError;
    return status;
}

void ViewportPreview::ensureEngine(std::string_view preferredEngineId) {
    std::string targetId{preferredEngineId};
    if (targetId.empty()) {
        const auto engines = render::availableRenderEngines();
        for (const auto& info : engines) {
            if (info.id == "whitted_metal_gpu") {
                targetId = info.id;
                break;
            }
        }
        if (targetId.empty() && !engines.empty()) {
            targetId = engines.front().id;
        }
    }
    if (targetId.empty()) {
        return;
    }
    if (m_engine && m_activeEngineId == targetId) {
        return;
    }

    // Never block the UI thread if an old engine is still finishing; cancel and switch next frame.
    if (m_engine && m_engine->isRunning()) {
        m_engine->cancel();
        return;
    }
    if (m_engine) {
        m_engine->wait();
        m_engine.reset();
    }

    auto created = render::createRenderEngine(targetId);
    if (created.isErr()) {
        core::logError("ViewportPreview", created.error());
        return;
    }

    m_engine = std::move(created.value());
    m_activeEngineId = std::move(targetId);
    m_inFlight = false;
    m_hasCompletedPass = false;
    clearFailure();
}

void ViewportPreview::syncCompletedOrProgressiveTexture(gfx::IViewportBackend& backend) {
    if (!m_engine || !m_inFlight) {
        return;
    }

    const bool running = m_engine->isRunning();
    const render::RenderProgress prog = m_engine->progress();

    if (!running) {
        m_engine->wait();
        m_inFlight = false;

        if (prog.state == render::RenderState::Completed && m_framebuffer.width() > 0 &&
            m_framebuffer.height() > 0) {
            uint32_t w = 0;
            uint32_t h = 0;
            try {
                if (m_framebuffer.copyRgba8(m_stagingRgba8, w, h)) {
                    m_displayTexture =
                        backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
                    m_textureWidth = w;
                    m_textureHeight = h;
                    m_uploadedRevision = m_framebuffer.revision();
                    m_hasCompletedPass = true;
                    m_completedIsDraft = m_inFlightIsDraft;
                    m_completedSceneVersion = m_inFlightSceneVersion;
                    m_completedSettings = m_inFlightSettings;
                    m_completedTargetW = m_inFlightTargetW;
                    m_completedTargetH = m_inFlightTargetH;
                    m_lastRenderMs = prog.elapsedMs;
                    m_lastUploadTime = std::chrono::steady_clock::now();
                    clearFailure();
                } else {
                    recordFailure("Preview framebuffer copy returned empty image",
                                  m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                                  m_inFlightTargetH);
                }
            } catch (const std::exception& ex) {
                recordFailure(std::string("Preview upload failed: ") + ex.what(),
                              m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                              m_inFlightTargetH);
            }
        } else if (prog.state == render::RenderState::Failed) {
            recordFailure(
                prog.errorMessage.empty() ? "Preview render engine failed" : prog.errorMessage,
                m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW, m_inFlightTargetH);
        }
        return;
    }

    // While running: keep fast draft & fast Whitted GPU refined passes completely atomic (zero
    // flicker). For Path Tracer refined passes and slower CPU refined passes (> 90ms) or the very
    // first render, stream progressive tiles / passes live.
    const bool isPathTracer = isPathTracerEngine(m_activeEngineId);
    const uint64_t rev = m_framebuffer.revision();
    const bool hasProgressiveData = isPathTracer
                                        ? (prog.tilesCompleted > 0 || rev != m_uploadedRevision)
                                        : (prog.tilesCompleted > 0);
    if (m_inFlightIsDraft || !hasProgressiveData) {
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    const int64_t runElapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - m_launchTime).count();
    const bool readyToReveal = !m_displayTexture.valid() ||
                               (isPathTracer && prog.tilesCompleted > 0) ||
                               runElapsedMs >= kProgressiveRevealThresholdMs;
    if (!readyToReveal) {
        return;
    }

    const int64_t sinceUploadMs =
        (m_lastUploadTime == std::chrono::steady_clock::time_point{})
            ? kProgressiveUploadIntervalMs
            : std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastUploadTime).count();
    if (sinceUploadMs < kProgressiveUploadIntervalMs) {
        return;
    }

    if (rev == m_uploadedRevision && m_displayTexture.valid()) {
        return;
    }

    uint32_t w = 0;
    uint32_t h = 0;
    scene::DirtyRect dirty{};
    try {
        if (m_framebuffer.copyDirtyRgba8(m_stagingRgba8, w, h, dirty)) {
            if (!m_displayTexture.valid() || m_textureWidth != w || m_textureHeight != h) {
                m_displayTexture =
                    backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
            } else if (dirty.valid()) {
                m_displayTexture =
                    backend.updateImageTextureRegion(kPreviewImageSlot, w, h, dirty.x0, dirty.y0,
                                                     dirty.width, dirty.height, m_stagingRgba8);
            } else {
                m_displayTexture =
                    backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
            }
            m_textureWidth = w;
            m_textureHeight = h;
            m_uploadedRevision = rev;
            m_lastUploadTime = now;
        }
    } catch (const std::exception& ex) {
        core::logError("ViewportPreview",
                       std::string("Progressive preview upload failed: ") + ex.what());
    }
}

void ViewportPreview::launchRender(const scene::Scene& scene, uint64_t sceneVersion,
                                   const ViewportPreviewSettings& previewSettings,
                                   uint32_t framePixelWidth, uint32_t framePixelHeight,
                                   bool draft) {
    if (!m_engine || m_engine->isRunning()) {
        return;
    }

    // Start from shared scene look settings (exposure, ACES, HDRI, DoF, fog, shading toggles),
    // then strictly override compute-budget fields (samples, bounces, resolution, denoise) from
    // `previewSettings` so ultra-high Final Render settings NEVER bog down live preview!
    render::RenderConfig cfg = render::RenderConfig::fromSceneSettings(scene.renderSettings());
    const float targetAspect = scene.renderSettings().aspectRatio();
    const bool gpu = isGpuEngine();
    const bool pathTracer = isPathTracerEngine(m_activeEngineId);

    // Keep CPU interactive viewport previews polite so half the host cores stay free for smooth UI.
    if (!gpu) {
        const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t politeCap = std::max(1u, hwThreads / 2u);
        cfg.threadCount = (cfg.threadCount > 0u) ? std::min(cfg.threadCount, politeCap) : politeCap;
    }

    if (draft) {
        // Locked ultra-fast draft budget while orbiting, dragging gizmos, or walking in Fly Mode.
        const Dim2 dim =
            computeAspectLockedDim(framePixelWidth, framePixelHeight, targetAspect,
                                   gpu ? 0.45f : 0.35f, gpu ? kMaxGpuDraftDim : kMaxCpuDraftDim);
        cfg.width = dim.width;
        cfg.height = dim.height;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = scene::ReconstructionFilter::Box;
        cfg.filterRadius = 0.5f;
        cfg.enableDenoise = false;
        if (pathTracer) {
            cfg.samplesPerPixel = 1u;
            cfg.pathTracerBounces = 3u;
            cfg.russianRouletteDepth = 2u;
        } else {
            cfg.samplesPerPixel = gpu ? 2u : 1u;
            cfg.maxDepth = gpu ? 4u : 3u;
        }
    } else {
        const float resScale = std::clamp(previewSettings.resolutionScale, 0.25f, 1.0f);
        const uint32_t maxDim = gpu ? (pathTracer ? kMaxGpuPathTracerDim : kMaxGpuWhittedDim)
                                    : (pathTracer ? kMaxCpuPathTracerDim : kMaxCpuWhittedDim);
        const Dim2 dim = computeAspectLockedDim(framePixelWidth, framePixelHeight, targetAspect,
                                                resScale, maxDim);
        cfg.width = dim.width;
        cfg.height = dim.height;

        const uint32_t previewSpp = std::clamp(previewSettings.samplesPerPixel, 1u, 256u);
        const uint32_t previewBounces = std::clamp(previewSettings.maxBounces, 1u, 16u);
        cfg.samplesPerPixel = previewSpp;
        cfg.minAdaptiveSamples = std::min<uint32_t>(cfg.minAdaptiveSamples, previewSpp);
        cfg.pathTracerBounces = previewBounces;
        cfg.maxDepth = std::min<uint32_t>(previewBounces, 12u);
        cfg.russianRouletteDepth = std::min<uint32_t>(cfg.russianRouletteDepth, 3u);
        cfg.enableDenoise = previewSettings.enableDenoise;
        cfg.denoiseStrength = 1.0f;
        cfg.denoisePasses = 3u;
    }

    auto snapshot = render::SceneSnapshot::buildFromScene(scene);
    const uint64_t preStartRev = m_framebuffer.revision();
    const auto startRes = m_engine->startRender(std::move(snapshot), cfg, m_framebuffer);
    if (startRes.isErr()) {
        recordFailure(startRes.error(), sceneVersion, previewSettings, framePixelWidth,
                      framePixelHeight);
        return;
    }

    m_inFlight = true;
    m_inFlightIsDraft = draft;
    m_inFlightSceneVersion = sceneVersion;
    m_inFlightSettings = previewSettings;
    m_inFlightTargetW = framePixelWidth;
    m_inFlightTargetH = framePixelHeight;
    m_uploadedRevision = preStartRev;
    m_launchTime = std::chrono::steady_clock::now();
    m_lastUploadTime = {};
}

ViewportPreviewStatus ViewportPreview::pollStatus(gfx::IViewportBackend& backend) {
    syncCompletedOrProgressiveTexture(backend);
    return buildStatus(false);
}

ViewportPreviewStatus ViewportPreview::update(const scene::Scene& scene, uint64_t sceneVersion,
                                              std::string_view preferredEngineId,
                                              const ViewportPreviewSettings& previewSettings,
                                              uint32_t framePixelWidth, uint32_t framePixelHeight,
                                              bool interacting, bool paused,
                                              gfx::IViewportBackend& backend) {
    const auto now = std::chrono::steady_clock::now();
    const uint32_t safeW = std::max(kMinPreviewDim, framePixelWidth);
    const uint32_t safeH = std::max(kMinPreviewDim, framePixelHeight);

    // If re-enabling preview after the scene changed while preview was OFF, drop any stale texture
    // from an earlier camera angle and clear prior failures so the user gets a clean retry.
    if (!m_wasActiveLastFrame) {
        m_wasActiveLastFrame = true;
        clearFailure();
        if (m_hasCompletedPass &&
            (m_completedSceneVersion != sceneVersion || m_completedSettings != previewSettings)) {
            m_displayTexture = {};
            m_textureWidth = 0;
            m_textureHeight = 0;
            m_hasCompletedPass = false;
        }
    }

    if (interacting) {
        m_lastInteractTime = now;
    }
    if (m_lastSeenTargetW == 0 || m_lastSeenTargetH == 0) {
        m_lastSeenTargetW = safeW;
        m_lastSeenTargetH = safeH;
    } else if (dimsDifferSignificantly(safeW, safeH, m_lastSeenTargetW, m_lastSeenTargetH)) {
        m_lastSeenTargetW = safeW;
        m_lastSeenTargetH = safeH;
        m_lastSizeChangeTime = now;
    }

    // 1. Harvest any finished render or stream progressive tiles.
    syncCompletedOrProgressiveTexture(backend);

    // 2. While detached Render Output is actively rendering, pause live viewport preview so we
    // never run two concurrent Path Tracers (zero CPU overload or Metal GPU contention).
    if (paused) {
        if (m_engine && m_engine->isRunning()) {
            m_engine->cancel();
        }
        return buildStatus(true);
    }

    // 3. Ensure the engine matches Live Preview's selected engine (falling back to preferred).
    const std::string_view effectiveEngineId = !previewSettings.engineId.empty()
                                                   ? std::string_view{previewSettings.engineId}
                                                   : preferredEngineId;
    ensureEngine(effectiveEngineId);

    // 4. Decide whether to cancel an outdated refined render or start a new Draft / Refined pass.
    if (m_engine) {
        const bool engineMismatch =
            !effectiveEngineId.empty() && m_activeEngineId != effectiveEngineId;

        if (m_inFlight && m_engine->isRunning()) {
            const bool sceneOutdated = (m_inFlightSceneVersion != sceneVersion);
            const bool settingsOutdated = (m_inFlightSettings != previewSettings);
            const bool sizeOutdated =
                dimsDifferSignificantly(m_inFlightTargetW, m_inFlightTargetH, safeW, safeH);
            // Cancel slow refined passes immediately on scene/settings/resize/engine change, but
            // let fast in-flight draft passes complete (~3-6ms) so dragging updates smoothly!
            if (engineMismatch ||
                (!m_inFlightIsDraft && (sceneOutdated || settingsOutdated || sizeOutdated))) {
                m_engine->cancel();
            }
        } else if (!engineMismatch && !m_engine->isRunning() &&
                   !matchesRecordedFailure(sceneVersion, previewSettings, safeW, safeH)) {
            const bool sceneChanged =
                !m_hasCompletedPass || m_completedSceneVersion != sceneVersion;
            const bool settingsChanged =
                !m_hasCompletedPass || (m_completedSettings != previewSettings);
            const bool sizeChanged =
                !m_hasCompletedPass ||
                dimsDifferSignificantly(m_completedTargetW, m_completedTargetH, safeW, safeH);
            const bool needsRefine = m_hasCompletedPass && m_completedIsDraft;

            const int64_t msSinceInteract =
                (m_lastInteractTime == std::chrono::steady_clock::time_point{})
                    ? kRefineSettleDelayMs
                    : std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                            m_lastInteractTime)
                          .count();
            const int64_t msSinceResize =
                (m_lastSizeChangeTime == std::chrono::steady_clock::time_point{})
                    ? kResizeSettleDelayMs
                    : std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                            m_lastSizeChangeTime)
                          .count();

            if (interacting) {
                if (sceneChanged || (sizeChanged && !m_hasCompletedPass)) {
                    launchRender(scene, sceneVersion, previewSettings, safeW, safeH,
                                 /*draft=*/true);
                }
            } else if (sceneChanged || settingsChanged || needsRefine ||
                       (sizeChanged && msSinceResize >= kResizeSettleDelayMs)) {
                const bool recentlyInteracted =
                    m_hasCompletedPass && (msSinceInteract < kRefineSettleDelayMs);
                if (!recentlyInteracted) {
                    launchRender(scene, sceneVersion, previewSettings, safeW, safeH,
                                 /*draft=*/false);
                }
            }
        }
    }

    return buildStatus(false);
}

void ViewportPreview::deactivate() noexcept {
    m_wasActiveLastFrame = false;
    clearFailure();
    if (m_engine) {
        if (m_engine->isRunning()) {
            m_engine->cancel();
        } else if (m_inFlight) {
            try {
                m_engine->wait();
            } catch (...) {
            }
            m_inFlight = false;
        }
    }
}

void ViewportPreview::shutdown() {
    m_wasActiveLastFrame = false;
    clearFailure();
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
        m_engine.reset();
    }
    m_inFlight = false;
    m_hasCompletedPass = false;
    m_displayTexture = {};
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
}

} // namespace rs::editor
