#include "editor/viewport_preview.hpp"

#include "core/log.hpp"
#include "gfx/gizmo_math.hpp"
#include "render/registry.hpp"

#include <algorithm>
#include <exception>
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
constexpr uint32_t kFailureCooldownThreshold = 3u;
constexpr uint32_t kMaxConsecutiveFailures = 1000u;
constexpr int64_t kFailureCooldownMs = 1000;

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

std::string ViewportPreview::shortEngineLabelForId(std::string_view engineId) const {
    if (engineId == "whitted_metal_gpu") {
        return "Whitted GPU";
    }
    if (engineId == "pathtracer_metal_gpu") {
        return "Path Tracer GPU";
    }
    if (engineId == "pathtracer_cpu") {
        return "Path Tracer CPU";
    }
    if (engineId == "whitted_cpu") {
        return "Whitted CPU";
    }
    if (m_engine && (engineId.empty() || engineId == m_activeEngineId)) {
        return m_engine->displayName();
    }
    if (!engineId.empty()) {
        return std::string{engineId};
    }
    return "Ray Tracer";
}

std::string ViewportPreview::shortEngineLabel() const {
    return shortEngineLabelForId(m_activeEngineId);
}

void ViewportPreview::recordFailure(std::string reason, uint64_t sceneVersion,
                                    const ViewportPreviewSettings& settings, uint32_t targetW,
                                    uint32_t targetH, bool isDraft) {
    m_hasFailedPass = true;
    m_failedIsDraft = isDraft;
    m_failedSceneVersion = sceneVersion;
    m_failedSettings = settings;
    m_failedTargetW = targetW;
    m_failedTargetH = targetH;
    m_failedEngineId = m_activeEngineId;
    m_lastError = std::move(reason);
    ++m_failedCount;
    if (m_consecutiveFailures < kMaxConsecutiveFailures) {
        ++m_consecutiveFailures;
    }
    m_lastFailureTime = std::chrono::steady_clock::now();
    if (!m_lastError.empty()) {
        core::logError("ViewportPreview", m_lastError);
    }
}

bool ViewportPreview::matchesRecordedFailure(uint64_t sceneVersion,
                                             const ViewportPreviewSettings& settings,
                                             uint32_t targetW, uint32_t targetH,
                                             bool isDraft) const noexcept {
    return m_hasFailedPass && m_failedIsDraft == isDraft && m_failedSceneVersion == sceneVersion &&
           m_failedSettings == settings && m_failedEngineId == m_activeEngineId &&
           !dimsDifferSignificantly(m_failedTargetW, m_failedTargetH, targetW, targetH);
}

bool ViewportPreview::isInFailureCooldown(const ViewportPreviewSettings& settings,
                                          bool isDraft) const noexcept {
    if (m_consecutiveFailures < kFailureCooldownThreshold ||
        m_lastFailureTime == std::chrono::steady_clock::time_point{}) {
        return false;
    }
    if (m_failedEngineId != m_activeEngineId || m_failedSettings != settings ||
        m_failedIsDraft != isDraft) {
        return false;
    }
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - m_lastFailureTime)
                               .count();
    return elapsedMs < kFailureCooldownMs;
}

void ViewportPreview::clearFailure() noexcept {
    m_hasFailedPass = false;
    m_failedIsDraft = false;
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
    status.isDraft =
        status.isRendering ? m_inFlightIsDraft : (m_hasCompletedPass && m_completedIsDraft);
    status.isPaused = paused && !status.isRendering;
    if (!m_failedEngineCreateId.empty()) {
        status.hasError = !status.isRendering;
        status.lastError = m_failedEngineCreateError;
        status.engineShortName = shortEngineLabelForId(m_failedEngineCreateId);
        status.lastRenderMs = 0.0;
    } else {
        status.hasError = m_hasFailedPass && !status.isRendering;
        status.lastError = m_lastError;
        status.engineShortName = shortEngineLabel();
        status.lastRenderMs = m_lastRenderMs;
    }
    status.progress = status.isRendering ? m_engine->progress().fraction() : 1.0f;
    status.launchCount = m_launchCount;
    status.cancelCount = m_cancelCount;
    status.completedCount = m_completedCount;
    status.failedCount = m_failedCount;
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
    if (!m_failedEngineCreateId.empty() && m_failedEngineCreateId == targetId) {
        return;
    }
    if (m_engine && m_activeEngineId == targetId) {
        if (!m_failedEngineCreateId.empty()) {
            m_failedEngineCreateId.clear();
            m_failedEngineCreateError.clear();
            clearFailure();
            m_consecutiveFailures = 0;
            m_lastFailureTime = {};
        }
        return;
    }

    // Never block the UI thread if an old engine is still finishing; cancel and switch next frame.
    if (m_engine && m_engine->isRunning()) {
        m_engine->cancel();
        return;
    }

    // Create the requested engine BEFORE destroying the active working engine so a creation
    // failure keeps the prior working engine intact if the user switches back.
    auto created = render::createRenderEngine(targetId);
    if (created.isErr()) {
        const std::string errMsg = created.error().empty()
                                       ? ("Failed to create render engine: " + targetId)
                                       : created.error();
        m_failedEngineCreateId = targetId;
        m_failedEngineCreateError = errMsg;
        m_hasFailedPass = true;
        m_lastError = errMsg;
        ++m_failedCount;
        m_lastRenderMs = 0.0;
        core::logError("ViewportPreview", m_failedEngineCreateError);
        return;
    }

    if (m_engine) {
        m_engine->wait();
        m_engine.reset();
    }

    m_engine = std::move(created.value());
    m_activeEngineId = std::move(targetId);
    m_inFlight = false;
    m_hasCompletedPass = false;
    m_lastRenderMs = 0.0;
    m_consecutiveFailures = 0;
    m_lastFailureTime = {};
    m_failedEngineCreateId.clear();
    m_failedEngineCreateError.clear();
    clearFailure();
}

void ViewportPreview::syncCompletedOrProgressiveTexture(gfx::IViewportBackend& backend) {
    if (!m_engine || !m_inFlight) {
        return;
    }

    const bool running = m_engine->isRunning();

    if (!running) {
        m_engine->wait();
        m_inFlight = false;
        const render::RenderProgress prog = m_engine->progress();

        if (prog.state == render::RenderState::Completed) {
            if (m_framebuffer.width() > 0u && m_framebuffer.height() > 0u) {
                uint32_t w = 0;
                uint32_t h = 0;
                try {
                    if (m_framebuffer.copyRgba8(m_stagingRgba8, w, h)) {
                        const gfx::ViewportTexture uploaded =
                            backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
                        if (!uploaded.valid()) {
                            recordFailure("Preview GPU texture upload failed",
                                          m_inFlightSceneVersion, m_inFlightSettings,
                                          m_inFlightTargetW, m_inFlightTargetH, m_inFlightIsDraft);
                            return;
                        }
                        m_displayTexture = uploaded;
                        m_textureWidth = w;
                        m_textureHeight = h;
                        m_uploadedRevision = m_framebuffer.revision();
                        m_displayTextureIsPartial = false;
                        m_hasCompletedPass = true;
                        m_completedIsDraft = m_inFlightIsDraft;
                        m_completedSceneVersion = m_inFlightSceneVersion;
                        m_completedSettings = m_inFlightSettings;
                        m_completedTargetW = m_inFlightTargetW;
                        m_completedTargetH = m_inFlightTargetH;
                        m_lastRenderMs = prog.elapsedMs;
                        m_lastUploadTime = std::chrono::steady_clock::now();
                        ++m_completedCount;
                        m_consecutiveFailures = 0;
                        m_lastFailureTime = {};
                        clearFailure();
                    } else {
                        recordFailure("Preview framebuffer copy returned empty image",
                                      m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                                      m_inFlightTargetH, m_inFlightIsDraft);
                    }
                } catch (const std::exception& ex) {
                    recordFailure(std::string("Preview upload failed: ") + ex.what(),
                                  m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                                  m_inFlightTargetH, m_inFlightIsDraft);
                } catch (...) {
                    recordFailure("Unknown error uploading completed preview",
                                  m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                                  m_inFlightTargetH, m_inFlightIsDraft);
                }
            } else {
                recordFailure("Preview completed with empty framebuffer", m_inFlightSceneVersion,
                              m_inFlightSettings, m_inFlightTargetW, m_inFlightTargetH,
                              m_inFlightIsDraft);
            }
        } else if (prog.state == render::RenderState::Cancelled) {
            ++m_cancelCount;
        } else if (prog.state == render::RenderState::Failed) {
            recordFailure(prog.errorMessage.empty() ? "Preview render engine failed"
                                                    : prog.errorMessage,
                          m_inFlightSceneVersion, m_inFlightSettings, m_inFlightTargetW,
                          m_inFlightTargetH, m_inFlightIsDraft);
        }
        return;
    }

    const render::RenderProgress prog = m_engine->progress();

    // Never block the UI thread contending with CPU SVGF denoiser's exclusive framebuffer lock.
    if (prog.finalizing) {
        return;
    }

    // While running: keep fast draft & fast Whitted GPU refined passes completely atomic (zero
    // flicker). For Path Tracer refined passes and slower CPU refined passes (> 90ms) or the very
    // first render, stream progressive tiles / passes live only after at least one tile has
    // completed so resizeAndClear() bumping framebuffer revision never flashes a blank black frame.
    const bool isPathTracer = isPathTracerEngine(m_activeEngineId);
    const bool hasProgressiveData = (prog.tilesCompleted > 0u);
    if (m_inFlightIsDraft || !hasProgressiveData) {
        return;
    }

    const uint64_t rev = m_framebuffer.revision();
    const auto now = std::chrono::steady_clock::now();
    const int64_t runElapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - m_launchTime).count();
    const bool readyToReveal = !m_displayTexture.valid() ||
                               (isPathTracer && prog.tilesCompleted > 0u) ||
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
            gfx::ViewportTexture uploaded{};
            if (!m_displayTexture.valid() || m_textureWidth != w || m_textureHeight != h) {
                uploaded = backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
            } else if (dirty.valid()) {
                uploaded =
                    backend.updateImageTextureRegion(kPreviewImageSlot, w, h, dirty.x0, dirty.y0,
                                                     dirty.width, dirty.height, m_stagingRgba8);
            } else {
                uploaded = backend.updateImageTexture(kPreviewImageSlot, w, h, m_stagingRgba8);
            }
            if (uploaded.valid()) {
                m_displayTexture = uploaded;
                m_textureWidth = w;
                m_textureHeight = h;
                m_uploadedRevision = rev;
                m_lastUploadTime = now;
                m_displayTextureIsPartial = true;
                m_hasCompletedPass = false;
            }
        }
    } catch (const std::exception& ex) {
        core::logError("ViewportPreview",
                       std::string("Progressive preview upload failed: ") + ex.what());
    } catch (...) {
        core::logError("ViewportPreview", "Unknown error during progressive preview upload");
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
    render::RenderConfig cfg =
        render::RenderConfig::fromSceneSettings(scene.renderSettings(), m_activeEngineId);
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
        const gfx::PreviewDimensions dim = gfx::computeAspectLockedPreviewDim(
            framePixelWidth, framePixelHeight, targetAspect, gpu ? 0.45f : 0.35f,
            gpu ? kMaxGpuDraftDim : kMaxCpuDraftDim, kMinPreviewDim);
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
            // Keep interactive 1-2 spp Whitted draft passes noise-free & instant while dragging.
            cfg.enableSoftShadows = false;
            cfg.enableGlossyReflRefr = false;
            cfg.enableAmbientOcclusion = false;
            cfg.enableVolumetricFog = false;
        }
    } else {
        const float resScale = std::clamp(previewSettings.resolutionScale, 0.25f, 1.0f);
        const uint32_t maxDim = gpu ? (pathTracer ? kMaxGpuPathTracerDim : kMaxGpuWhittedDim)
                                    : (pathTracer ? kMaxCpuPathTracerDim : kMaxCpuWhittedDim);
        const gfx::PreviewDimensions dim = gfx::computeAspectLockedPreviewDim(
            framePixelWidth, framePixelHeight, targetAspect, resScale, maxDim, kMinPreviewDim);
        cfg.width = dim.width;
        cfg.height = dim.height;

        const uint32_t previewSpp = std::clamp(previewSettings.samplesPerPixel, 1u, 256u);
        const uint32_t previewBounces = std::clamp(previewSettings.maxBounces, 1u, 16u);
        const uint32_t whittedDepth = std::clamp(previewSettings.maxBounces, 1u, 12u);
        cfg.samplesPerPixel = previewSpp;
        cfg.minAdaptiveSamples = std::min<uint32_t>(cfg.minAdaptiveSamples, previewSpp);
        cfg.pathTracerBounces = previewBounces;
        cfg.maxDepth = whittedDepth;
        cfg.russianRouletteDepth = std::min<uint32_t>(cfg.russianRouletteDepth, 3u);
        cfg.enableDenoise = previewSettings.enableDenoise;
        if (previewSettings.denoiserBackend.has_value()) {
            cfg.denoiserBackend = *previewSettings.denoiserBackend;
        }
        cfg.denoiseStrength = 1.0f;
        cfg.denoisePasses = 3u;
    }

    uint64_t preStartRev = 0;
    try {
        auto snapshot = render::SceneSnapshot::buildFromScene(scene);
        preStartRev = m_framebuffer.revision();
        const auto startRes = m_engine->startRender(std::move(snapshot), cfg, m_framebuffer);
        if (startRes.isErr()) {
            recordFailure(startRes.error(), sceneVersion, previewSettings, framePixelWidth,
                          framePixelHeight, draft);
            return;
        }
    } catch (const std::exception& ex) {
        recordFailure(std::string("Preview launch failed: ") + ex.what(), sceneVersion,
                      previewSettings, framePixelWidth, framePixelHeight, draft);
        return;
    } catch (...) {
        recordFailure("Unknown error launching preview render", sceneVersion, previewSettings,
                      framePixelWidth, framePixelHeight, draft);
        return;
    }

    m_inFlight = true;
    ++m_launchCount;
    m_inFlightIsDraft = draft;
    m_inFlightSceneVersion = sceneVersion;
    m_inFlightSettings = previewSettings;
    m_inFlightTargetW = framePixelWidth;
    m_inFlightTargetH = framePixelHeight;
    m_uploadedRevision = preStartRev;
    m_launchTime = std::chrono::steady_clock::now();
    m_lastUploadTime = {};
}

ViewportPreviewStatus ViewportPreview::pollStatus(gfx::IViewportBackend& backend, bool paused) {
    syncCompletedOrProgressiveTexture(backend);
    return buildStatus(paused);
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

    // If re-enabling preview after the scene/settings changed while preview was OFF (or if the last
    // displayed texture was only a partial progressive pass), drop the stale texture and clear
    // prior failures so the user gets a clean retry.
    if (!m_wasActiveLastFrame) {
        m_wasActiveLastFrame = true;
        clearFailure();
        m_failedEngineCreateId.clear();
        m_failedEngineCreateError.clear();
        m_consecutiveFailures = 0;
        m_lastFailureTime = {};
        if (m_displayTextureIsPartial ||
            (m_hasCompletedPass &&
             (m_completedSceneVersion != sceneVersion || m_completedSettings != previewSettings))) {
            m_displayTexture = {};
            m_textureWidth = 0;
            m_textureHeight = 0;
            m_uploadedRevision = 0;
            m_displayTextureIsPartial = false;
            m_hasCompletedPass = false;
            m_lastRenderMs = 0.0;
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

    // Reset stale timing / consecutive failure counters whenever preview settings change.
    if (!m_hasLastObservedSettings) {
        m_hasLastObservedSettings = true;
        m_lastObservedSettings = previewSettings;
    } else if (m_lastObservedSettings != previewSettings) {
        m_lastObservedSettings = previewSettings;
        m_lastRenderMs = 0.0;
        m_consecutiveFailures = 0;
        m_lastFailureTime = {};
        if (m_hasFailedPass && m_failedSettings != previewSettings) {
            clearFailure();
        }
    }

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
        // Harvest any render that finished in the narrow window between step 1 and step 4 so a
        // completed/failed pass is never discarded or restarted over an unjoined worker.
        if (m_inFlight && !m_engine->isRunning()) {
            syncCompletedOrProgressiveTexture(backend);
        }

        const bool engineCreateFailed =
            !m_failedEngineCreateId.empty() &&
            (effectiveEngineId.empty() || effectiveEngineId == m_failedEngineCreateId);
        if (!engineCreateFailed) {
            const bool engineMismatch =
                !effectiveEngineId.empty() && m_activeEngineId != effectiveEngineId;

            if (m_inFlight && m_engine->isRunning()) {
                const bool sceneOutdated = (m_inFlightSceneVersion != sceneVersion);
                const bool settingsOutdated = (m_inFlightSettings != previewSettings);
                const bool sizeOutdated =
                    dimsDifferSignificantly(m_inFlightTargetW, m_inFlightTargetH, safeW, safeH);
                // Cancel slow refined passes immediately on scene/settings/resize/engine change,
                // but let fast in-flight draft passes complete (~3-6ms) so dragging updates
                // smoothly!
                if (engineMismatch ||
                    (!m_inFlightIsDraft && (sceneOutdated || settingsOutdated || sizeOutdated))) {
                    m_engine->cancel();
                }
            } else if (!m_inFlight && !engineMismatch && !m_engine->isRunning()) {
                const bool sceneChanged =
                    !m_hasCompletedPass || m_completedSceneVersion != sceneVersion;
                const bool settingsChanged =
                    !m_hasCompletedPass || (m_completedSettings != previewSettings);
                const bool sizeChanged =
                    !m_hasCompletedPass ||
                    dimsDifferSignificantly(m_completedTargetW, m_completedTargetH, safeW, safeH);
                const bool needsRefine = m_hasCompletedPass && m_completedIsDraft;

                if (m_hasFailedPass && !sceneChanged && !settingsChanged && !sizeChanged &&
                    !needsRefine) {
                    clearFailure();
                }

                const int64_t msSinceInteract =
                    (m_lastInteractTime == std::chrono::steady_clock::time_point{})
                        ? kRefineSettleDelayMs
                        : std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                                m_lastInteractTime)
                              .count();
                const int64_t msSinceResize =
                    (m_lastSizeChangeTime == std::chrono::steady_clock::time_point{})
                        ? kResizeSettleDelayMs
                        : std::chrono::duration_cast<std::chrono::milliseconds>(
                              now - m_lastSizeChangeTime)
                              .count();
                const bool activelyResizing =
                    (m_lastSizeChangeTime != std::chrono::steady_clock::time_point{}) &&
                    (msSinceResize < kResizeSettleDelayMs);

                bool shouldLaunch = false;
                bool wantDraft = false;
                if (interacting) {
                    if (sceneChanged || (sizeChanged && !m_hasCompletedPass)) {
                        shouldLaunch = true;
                        wantDraft = true;
                    }
                } else if ((sceneChanged || settingsChanged || needsRefine || sizeChanged) &&
                           !activelyResizing) {
                    const bool recentlyInteracted =
                        m_hasCompletedPass && (msSinceInteract < kRefineSettleDelayMs);
                    if (!recentlyInteracted) {
                        shouldLaunch = true;
                        wantDraft = false;
                    }
                }

                if (shouldLaunch &&
                    !matchesRecordedFailure(sceneVersion, previewSettings, safeW, safeH,
                                            wantDraft) &&
                    !isInFailureCooldown(previewSettings, wantDraft)) {
                    if (m_hasFailedPass) {
                        clearFailure();
                    }
                    launchRender(scene, sceneVersion, previewSettings, safeW, safeH, wantDraft);
                }
            }
        }
    }

    bool upToDate = false;
    if (m_engine && !m_inFlight && !m_engine->isRunning() && !interacting) {
        const bool engineMismatch =
            !preferredEngineId.empty() && m_activeEngineId != preferredEngineId;
        const bool sceneMatches = m_hasCompletedPass && (m_completedSceneVersion == sceneVersion);
        const bool settingsMatch = m_hasCompletedPass && (m_completedSettings == previewSettings);
        const bool sizeMatches =
            m_hasCompletedPass &&
            !dimsDifferSignificantly(m_completedTargetW, m_completedTargetH, safeW, safeH);
        const int64_t msSinceResize =
            (m_lastSizeChangeTime == std::chrono::steady_clock::time_point{})
                ? kResizeSettleDelayMs
                : std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastSizeChangeTime)
                      .count();
        const bool activelyResizing =
            (m_lastSizeChangeTime != std::chrono::steady_clock::time_point{}) &&
            (msSinceResize < kResizeSettleDelayMs);
        upToDate = !engineMismatch && m_displayTexture.valid() && sceneMatches && settingsMatch &&
                   sizeMatches && !m_completedIsDraft && !activelyResizing;
    }

    ViewportPreviewStatus st = buildStatus(false);
    st.isUpToDate = upToDate;
    return st;
}

void ViewportPreview::deactivate() noexcept {
    m_wasActiveLastFrame = false;
    clearFailure();
    m_failedEngineCreateId.clear();
    m_failedEngineCreateError.clear();
    m_consecutiveFailures = 0;
    m_lastFailureTime = {};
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

void ViewportPreview::invalidateTexture() noexcept {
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
    } else {
        m_inFlight = false;
    }
    m_displayTexture = {};
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
    m_displayTextureIsPartial = false;
    m_hasCompletedPass = false;
    m_lastRenderMs = 0.0;
    m_wasActiveLastFrame = false;
    m_hasLastObservedSettings = false;
    m_lastObservedSettings = {};
    m_consecutiveFailures = 0;
    m_lastFailureTime = {};
    m_failedEngineCreateId.clear();
    m_failedEngineCreateError.clear();
    clearFailure();
}

void ViewportPreview::cancelAndWait() {
    const bool hadInFlight = m_inFlight && m_engine && m_engine->isRunning();
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
    }
    if (hadInFlight) {
        ++m_cancelCount;
    }
    m_inFlight = false;
}

void ViewportPreview::shutdown() {
    m_wasActiveLastFrame = false;
    clearFailure();
    m_failedEngineCreateId.clear();
    m_failedEngineCreateError.clear();
    m_consecutiveFailures = 0;
    m_lastFailureTime = {};
    if (m_engine) {
        m_engine->cancel();
        m_engine->wait();
        m_engine.reset();
    }
    m_activeEngineId.clear();
    m_inFlight = false;
    m_hasCompletedPass = false;
    m_displayTexture = {};
    m_textureWidth = 0;
    m_textureHeight = 0;
    m_uploadedRevision = 0;
    m_displayTextureIsPartial = false;
    m_lastRenderMs = 0.0;
    m_hasLastObservedSettings = false;
    m_lastObservedSettings = {};
    m_lastSizeChangeTime = {};
    m_lastInteractTime = {};
    m_lastSeenTargetW = 0;
    m_lastSeenTargetH = 0;
}

} // namespace rs::editor
