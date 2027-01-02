# RaySplitter — Embedded Lua 5.4 Scripting & Observability API

RaySplitter embeds **Lua 5.4.7** (pinned via `cmake/deps_versions.cmake`, MIT) directly inside both the headless CLI (`raysplitter-cli`) and the desktop GUI (`RaySplitter.app` / `raysplitter`) for procedural scene construction, deterministic rendering diagnostics, visual regression verification, and non-blocking GUI automation.

---

## 1. Design & Layering

Scripting follows RaySplitter's strict compile-time module boundaries:

| Target | Namespaces | Dependencies | Execution Model |
| --- | --- | --- | --- |
| **`rs_script`** (headless static lib) | `rs.scene`, `rs.camera`, `rs.render`, `rs.image`, `rs.log` | `rs_io`, `rs_render_whitted`, `rs_lua` (**zero** SDL3, ImGui, OpenGL, or viewport GUI dependencies; headless Metal HW RT engines remain available in CLI on macOS) | Synchronous `runFile()` / `runString()`, plus coroutine host (`startCoroutineFile()` / `resumeCoroutine()`) |
| **`rs_editor`** (`EditorLuaRunner`) | `rs.ui` (registered via `LuaEngine::registerExtension`) | `rs_script`, `rs_gfx_api`, `SDL3`, `ImGui` | Coroutine-driven frame stepping (`tickFrame()` after `endFrame()`) so blocking-looking Lua scripts run without freezing SDL3/Metal/OpenGL |

Key invariants:
- Headless scripts using `rs.scene`, `rs.camera`, `rs.render`, `rs.image`, and `rs.log` run identically in `raysplitter-cli`, `Catch2` tests, and `RaySplitter.app`.
- `rs.ui` exists **only** inside the desktop editor executable; headless scripts never require a window or GPU display context.
- Every `rs.ui` wait or capture call (`waitFrames`, `waitPreviewSettled`, `waitFinalRender`, `mouseDrag`, `screenshot`, `quit`) yields the Lua coroutine cleanly and resumes once the main loop satisfies the wait condition.
- On an unhandled Lua error in GUI mode, `EditorLuaRunner` logs the error via `rs::core::logError`, shuts the app down cleanly, and exits with status code `1`.

---

## 2. CLI & GUI Invocation Flags

### Headless CLI (`raysplitter-cli`)

```bash
# Run a Lua script against the default starter scene
raysplitter-cli --lua scripts/verify_scene.lua

# Pre-load a .raysplitter archive or .scene.json before running Lua
raysplitter-cli --scene scenes/studio.raysplitter --lua scripts/audit.lua

# Evaluate an inline Lua snippet with structured JSON-Lines logs
raysplitter-cli --lua-eval "print(rs.scene.health().objectCount)" \
  --log-level debug --log-json /tmp/rs.jsonl
```

| Flag | Description |
| --- | --- |
| `--scene <file>` (or positional `<file>`) | Pre-load `.raysplitter` or `.scene.json` before running Lua (defaults to `Scene::createDefaultScene()`). |
| `--lua <script.lua>` | Execute a Lua 5.4 script headlessly (`0` on success, `1` on error). Mutually exclusive with `--lua-eval`. |
| `--lua-eval <code>` | Execute an inline Lua 5.4 chunk headlessly (`0` on success, `1` on error). |
| `--log-json <file.jsonl>` | Stream structured JSON-Lines log records (`ts_ms`, `level`, `category`, `message`) to disk. |
| `--log-level <debug\|info\|warn\|error>` | Set minimum log verbosity across console, JSON-Lines sink, and `rs.log` ring buffer. |

### Desktop GUI (`RaySplitter.app` / `raysplitter`)

```bash
# Automated Metal GUI test on macOS with deterministic window size and JSON logs
build/macos-release/RaySplitter.app/Contents/MacOS/RaySplitter \
  --gfx=metal --window-size 1280x800 --lua scripts/gui_smoke.lua \
  --log-json /tmp/gui.jsonl --log-level info

# Same script verified on the OpenGL backend with a pre-loaded scene
build/macos-release/RaySplitter.app/Contents/MacOS/RaySplitter \
  --gfx=opengl --window-size=1280x800 --lua=scripts/gui_smoke.lua scenes/demo.raysplitter
```

| Flag | Description |
| --- | --- |
| `--lua <script.lua>` | Launch the editor and execute `<script.lua>` as a per-frame coroutine. Exits cleanly when the script finishes or calls `rs.ui.quit([code])`. |
| `--window-size <WxH>` | Set initial logical window size in points (e.g. `1280x720`; range `320x240`..`7680x4320`, default `1600x960`). |
| `--gfx=<metal\|opengl>` | Select interactive viewport graphics backend (`metal` default on macOS, `opengl` on Linux/Windows). |
| `--log-json <file.jsonl>` | Write structured JSON-Lines logs to `<file.jsonl>` (flushed and closed cleanly on exit). |
| `--log-level <debug\|info\|warn\|error>` | Set minimum log verbosity. |

---

## 3. Headless API Reference (`rs_script`)

All vectors are passed/returned as 3-element arrays `{x, y, z}` (or `{r, g, b}` in linear RGB). Entity IDs are positive integers matching RaySplitter's typed IDs.

### 3.1 `rs.scene` — Scene Graph, Assets & Health Inspection

| Function | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.scene.reset()` | `()` | Replace the active scene with `Scene::createDefaultScene()`. |
| `rs.scene.clear()` | `()` | Clear all objects and lights to an empty scene (keeps default material). |
| `rs.scene.load(path)` | `(path: string)` | Load a `.raysplitter` archive or `.scene.json` file into the active scene. |
| `rs.scene.save(path)` | `(path: string)` | Save the active scene as `.raysplitter` or `.scene.json`. |
| `rs.scene.importModel(path [, opts])` | `(path: string [, opts: table]) -> table` | Import `.obj`/`.gltf`/`.glb` (`normalizeScale`, `targetMaxExtent`, `placeOnGroundPlane`, `centerXZ`). Returns added IDs and triangle count. |
| `rs.scene.loadHdri(path)` | `(path: string) -> integer` | Load equirectangular `.hdr`/`.png`/`.jpg` environment map, bind it to `renderSettings.environmentTextureId`, and return `textureId`. |
| `rs.scene.loadTexture(path [, colorSpace])` | `(path: string [, colorSpace?: "srgb"\|"linear"\|"hdr"]) -> integer` | Load a 2D surface texture image (`.png`/`.jpg`/`.hdr`) into the scene asset table and return `textureId`. |
| `rs.scene.addMaterial(props)` | `(props: table) -> integer` | Create a PBR material (`name`, `albedo`, `specular`, `shininess`, `metallic`, `roughness`, `reflectivity`, `transmission`, `ior`, `emission`, `emissiveStrength`, `clearcoat`, `clearcoatRoughness`, `anisotropy`, `anisotropyRotationDeg`, `volumeAttenuationColor`, `volumeAttenuationDistance`, `alphaMode` (`"opaque"\|"mask"\|"blend"`), `alphaCutoff`, `opacity`, `sheenColor`, `sheenRoughness` (`0.01..1.0`), `iridescence` (`0..1`), `iridescenceIor` (`1.0..3.0`), `iridescenceThicknessMin` (`0..2000`), `iridescenceThicknessMax` (`0..2000`), `dispersion` (`0..5.0`), `mediumPriority` (`-100..100`), `subsurfaceWeight` (`0..1`), `subsurfaceRadius` (vec3, `0.001..100.0` m per channel), `subsurfaceAnisotropy` (`-0.9..0.9`), `normalStrength`, `albedoTextureId`, `normalTextureId`, `metallicRoughnessTextureId`, `emissiveTextureId`, `sheenColorTextureId`, `sheenRoughnessTextureId`, `iridescenceTextureId`, `iridescenceThicknessTextureId`) and return `materialId`. |
| `rs.scene.addObject(primitive, props)` | `(primitive: string, props?: table) -> integer` | Add `"sphere"`, `"box"`, `"cylinder"`, `"cone"`, or `"plane"` with optional `name`, `position`, `rotation`, `scale`, `materialId`, `visible`. Returns `objectId`. |
| `rs.scene.addMesh(spec)` | `(spec: table) -> integer, integer` | Build a finalized procedural `TriangleMesh` (with BLAS4 + Tri4 + tangents) directly in memory with zero temp files. Requires `positions = {{x,y,z}, ...}` (`3..2000000`) and 0-based `indices = {i0,i1,i2, ...}` (multiple of 3); optional `normals`, `texCoords`, `name`, `position`, `rotation`, `scale`, `materialId`, `visible`. Returns `(objectId, meshId)`. |
| `rs.scene.updateObject(id, props)` | `(id: integer, props: table)` | Patch any subset of `name`, `position`, `rotation`, `scale`, `materialId`, or `visible` on an existing object. |
| `rs.scene.removeObject(id)` | `(id: integer) -> boolean` | Remove object by ID. |
| `rs.scene.objects()` | `() -> table[]` | List scene objects (`id`, `name`, `primitive`, `materialId`, `visible`, `position`, `rotation`, `scale`). |
| `rs.scene.addLight(type, props)` | `(type: string, props?: table) -> integer` | Add `"point"`, `"directional"`, or `"area"` light (`name`, `position`, `rotation`, `color`, `intensity`, `radius`, `angularRadiusDeg`, `width`, `height`, `doubleSided`, `enabled`). Returns `lightId`. |
| `rs.scene.removeLight(id)` | `(id: integer) -> boolean` | Remove light by ID. |
| `rs.scene.lights()` | `() -> table[]` | List scene lights with type, transform, color, and intensity. |
| `rs.scene.renderSettings()` | `() -> table` | Return scene-level `RenderSettings` (`width`, `height`, `backgroundColor`, `exposure`, `acesToneMap`, `enableDof`, `aperture`, `focusDistance`, `enableFog`, `fogDensity`, `fogColor`, `useSkyGradient`, `environmentIntensity`, `environmentRotationDeg`, `threadCount`, `pathTracer = {...}`, `whitted = {...}`). `pathTracer` includes `samplesPerPixel`, `maxBounces`, `russianRouletteDepth`, `fireflyClamp`, `enableShadows`, `enableReflections`, `enableRefractions`, `enableNextEventEstimation`, `enableHdriImportanceSampling`, `enableDenoise`, `denoiserBackend` (`"svgf"` \| `"metalfx"` \| `"oidn"`), `denoiseStrength`, `denoisePasses`, `enableVolumetricFog`, `volumeScatterAlbedo` (`{r, g, b}` in `0..0.99`), `volumeAnisotropy` (`-0.9..0.9`), `volumeHeightFalloff` (`0..5.0`), `volumeBaseHeight` (`-1000..1000`), `volumeNoiseStrength` (`0..1`), `volumeNoiseScale` (`0.01..50`), `maxVolumeBounces` (`1..16`), `enableCaustics`, `causticPhotonCount` (`1000..2000000`), `causticGatherRadius` (`0.005..2.0`), `causticIntensity` (`0..5.0`), `enableRestirDi`, `restirCandidates` (`4..64`), `restirSpatialPasses` (`0..3`), `enablePathGuiding`, `guidingProbability` (`0.1..0.85`), and `guidingTrainingSpp` (`1..16`). |
| `rs.scene.setRenderSettings(props)` | `(props: table)` | Patch any subset of top-level, `pathTracer` (including volumetric delta/ratio-tracking fields `enableVolumetricFog`, `volumeScatterAlbedo`, `volumeAnisotropy`, `volumeHeightFalloff`, `volumeBaseHeight`, `volumeNoiseStrength`, `volumeNoiseScale`, `maxVolumeBounces`, caustic photon map fields `enableCaustics`, `causticPhotonCount`, `causticGatherRadius`, `causticIntensity`, ReSTIR DI direct-lighting resampling fields `enableRestirDi`, `restirCandidates`, `restirSpatialPasses`, and online path guiding fields `enablePathGuiding`, `guidingProbability`, `guidingTrainingSpp`), or `whitted` scene `RenderSettings` (persisted when saving `.raysplitter` / `.scene.json`). |
| `rs.scene.health()` | `() -> table` | Run `inspectSceneHealth()`: returns `objectCount`, `visibleObjectCount`, `materialCount`, `lightCount`, `meshCount`, `textureCount`, `bounds` (`min`/`max`), `objects` (per-object world AABB, triangle/vertex counts, tilted-normal %, non-finite vertex count, missing mesh/material flags), and `warnings`. |

### 3.2 `rs.camera` — Render Camera Control

| Function | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.camera.get()` | `() -> table` | Return active Render Camera (`position`, `target`, `up`, `fovYDeg`, `nearPlane`, `farPlane`, `projection`, `orthoHalfHeight`). |
| `rs.camera.set(props)` | `(props: table)` | Update any subset of camera fields (`position`, `target`, `up`, `fovYDeg`, `projection`, `orthoHalfHeight`, `nearPlane`, `farPlane`). |
| `rs.camera.lookAt(pos, target [, up])` | `(pos: vec3, target: vec3 [, up: vec3])` | Position camera and aim at `target` (default `up = {0, 1, 0}`). |

### 3.3 `rs.render` — Ray Tracing, Diagnostic AOVs & Pixel Path Debugging

| Function | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.render.engines()` | `() -> table[]` | List compiled engines (`id`, `displayName`, `details`), e.g. `whitted_cpu`, `pathtracer_cpu`, and on macOS `whitted_metal_gpu`, `pathtracer_metal_gpu`. |
| `rs.render.denoisers()` | `() -> table[]` | List pluggable path-tracer denoiser backends (`id`, `displayName`, `available`), covering `"svgf"`, `"metalfx"`, and `"oidn"`. |
| `rs.render.render([opts])` | `(opts?: table) -> RsImage, table` | Render the active scene synchronously and return `(img, metrics)`. Defaults to `engine = "pathtracer_cpu"`, `width = 320`, `height = 240`, `spp = 16`. `opts` supports `engine`, `width`, `height`, `spp`, `bounces` (`1..32`), `maxDepth`, `denoise`, `denoiser` (`"svgf"` \| `"metalfx"` \| `"oidn"` — alias `denoiserBackend`, implies `denoise = true` when `denoise` is omitted), `denoiseStrength`, `denoisePasses`, `fireflyClamp`, `nee`, `hdriImportanceSampling`, `useBvh`, `dof`, `aperture`, `focusDistance`, `fog`, `volumetricFog`, `caustics`, `causticPhotons` (`1000..2000000`), `causticRadius` (`0.005..2.0`), `causticIntensity` (`0..5.0`), `restirDi`, `restirCandidates` (`4..64`), `restirSpatialPasses` (`0..3`), `pathGuiding`, `guidingProbability` (`0.1..0.85`), `guidingTrainingSpp` (`1..16`), `exposure`, `acesToneMap`, `threads`, `output` (optional PNG path). `metrics` includes `elapsedMs`, `setupTimeMs`, `raysCast`, `samplesEvaluated`, `mRaysPerSec`. |
| `rs.render.aov(mode [, opts])` | `(mode: string [, opts?: table]) -> RsImage` | Render a deterministic diagnostic AOV (`"albedo"` sRGB-encoded; `"shading-normals"`, `"geom-normals"`, `"normal-deviation"`, `"depth"`, `"object-id"` linearly encoded without sRGB gamma distortion). Optional `opts`: `width` (default `320`), `height` (default `240`), `output`. |
| `rs.render.tracePixel(px, py [, opts])` | `(px: integer, py: integer [, opts?: table]) -> table` | Run deterministic single-pixel diagnostic ray debugger (`tracePixelDebug`, pixel-center ray through BVH4 + Principled BSDF, normal maps, area-light hits, and Beer–Lambert absorption). Optional `opts`: `width` (default `320`), `height` (default `240`), `sampleIndex`, `bounces` (`1..32`), `nee`. Returns `px`, `py`, `rayOrigin`, `rayDir`, `finalRadiance`, `terminatedReason`, and `bounces[]`. |
| `rs.render.tracePixels(coords [, opts])` | `(coords: {px,py}[], opts?: table) -> table[]` | Batch variant of `tracePixel`: builds `SceneSnapshot` + BVH4 **once** and traces up to `262144` `{px, py}` coordinates with identical per-pixel output schema (ideal for scanning silhouettes, scanlines, or regions on large meshes). |

### 3.4 `rs.image` & `RsImage` — Image I/O, Quality Stats & Quantitative Diffing

`RsImage` is an immutable, metatable-protected RGBA8 image userdata returned by `rs.render.render()`, `rs.render.aov()`, `rs.image.load()`, `rs.image.diff()`, and `rs.ui.screenshot()`.

| Function / Method | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.image.load(path)` | `(path: string) -> RsImage` | Decode a PNG/JPG image from disk into an `RsImage` userdata. |
| `rs.image.diff(a, b [, opts])` | `(a: RsImage, b: RsImage [, opts?: table]) -> table, RsImage?` | Compute exact per-channel RGB error metrics between equal-sized opaque images (`width`, `height`, `mae`, `rmse`, `psnrDb` — finite `999.0` on exact match, `maxChannelDelta`, `meanLumRatio`, `differentPixels`). Returns `(stats, heatmapImg)` by default; pass `opts = { heatmap = false }` for metrics-only without allocating a heatmap, or `{ amplify = 8.0, output = "diff.png" }` to save the amplified false-color error heatmap. |
| `img:width()` / `img:height()` | `() -> integer` | Query pixel width / height. |
| `img:save(path)` | `(path: string)` | Atomically export `RsImage` to a PNG file on disk. |
| `img:pixel(x, y)` | `(x: integer, y: integer) -> integer, integer, integer, integer` | Read top-down pixel `(x, y)` as 8-bit `r, g, b, a` in `[0, 255]`. |
| `img:stats()` | `() -> table` | Compute `ImageQualityStats`: `width`, `height`, `pixelCount`, `nanInfPixels`, `clippedWhitePixels`, `clippedWhitePct`, `minLuminance`, `meanLuminance`, `p50Luminance`, `p95Luminance`, `maxLuminance`, `meanRgb`, `fireflySpeckleCount`, `laplacianSharpness`. Fresh `rs.render.render()` images report pre-tone-map linear HDR stats (including `nanInfPixels`); loaded PNGs, AOVs, and GUI screenshots report display-referred linear stats decoded from RGBA8. |

### 3.5 `rs.log` — Structured Logging & In-Memory Log Assertions

| Function | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.log.debug(msg [, cat])` | `(msg: string [, category: string])` | Emit a `debug` log message (default category `"Lua"`). |
| `rs.log.info(msg [, cat])` | `(msg: string [, category: string])` | Emit an `info` log message. |
| `rs.log.warn(msg [, cat])` | `(msg: string [, category: string])` | Emit a `warn` log message. |
| `rs.log.error(msg [, cat])` | `(msg: string [, category: string])` | Emit an `error` log message. |
| `rs.log.setLevel(level)` | `(level: "debug"\|"info"\|"warn"\|"error")` | Change minimum log verbosity dynamically at runtime. |
| `rs.log.entries()` | `() -> table[]` | Snapshot captured log entries (`timestampMs`, `level`, `category`, `message`). |
| `rs.log.errorCount()` | `() -> integer` | Return total `error`-level log count observed since startup or last `clear()`. |
| `rs.log.clear()` | `()` | Clear the in-memory captured log ring buffer and reset `errorCount()` to `0`. |

---

## 4. GUI Automation API Reference (`rs.ui` — `rs_editor` Only)

All `rs.ui.*` coordinates are logical window coordinates in points (`(0, 0)` = top-left of the main SDL window). Functions marked **(yields)** pause the Lua coroutine while the real SDL3 + ImGui + Metal/OpenGL loop continues pumping normally.

| Function | Arguments & Returns | Description |
| --- | --- | --- |
| `rs.ui.waitFrames([n])` | `(n?: integer = 1)` **(yields)** | Wait until `n` full main-loop frames (`1..1000000`) have completed. |
| `rs.ui.waitPreviewSettled([timeoutMs])` | `(timeoutMs?: number = 15000) -> boolean` **(yields)** | Wait until Live Preview (`ViewportPreview`) reports `!isPaused && !isRendering && isUpToDate` for 2 consecutive frames (ensuring resize/interaction debounces and scene/engine updates have completed). Returns `true` if settled cleanly, `false` on error or timeout. |
| `rs.ui.waitFinalRender([timeoutMs])` | `(timeoutMs?: number = 60000) -> boolean` **(yields)** | Wait until `RenderPanel` finishes rendering and uploads the completed image texture. Returns `true` on `RenderState::Completed`, `false` on failure, cancellation, or timeout. |
| `rs.ui.setWindowSize(width, height)` | `(width: integer, height: integer)` | Resize the main SDL window (`320..7680` x `240..4320`). |
| `rs.ui.setWorkspace(mode)` | `(mode: "edit" \| "render")` | Switch between the 2x2 Edit workspace and the maximized Render Studio workspace. |
| `rs.ui.setRenderView(mode)` | `(mode: "live" \| "final")` | Switch Render Studio between Live Preview (`"live"`) and in-place Final Render viewer (`"final"`). |
| `rs.ui.setEngine(engineId)` | `(engineId: string)` | Select the active ray-tracing engine (validated against `availableRenderEngines()`; shared by Final Render and Live Preview). |
| `rs.ui.selectObject(idOrName)` | `(idOrName: integer \| string)` | Select a single scene object by numeric `ObjectId` or exact object `name` (raises Lua error if not found). |
| `rs.ui.clearSelection()` | `()` | Clear the current editor selection. |
| `rs.ui.triggerFinalRender()` | `()` | Launch a Final Render through the exact same action path as clicking the Render button / pressing `F9`. |
| `rs.ui.cancelFinalRender()` | `()` | Request cancellation of an active Final Render. |
| `rs.ui.mouseMove(x, y)` | `(x: number, y: number)` | Push a real `SDL_EVENT_MOUSE_MOTION` event at window coordinates `(x, y)`. |
| `rs.ui.mouseClick(x, y [, button])` | `(x: number, y: number [, button?: "left"\|"right"\|"middle"])` | Push mouse move + `SDL_EVENT_MOUSE_BUTTON_DOWN` + `SDL_EVENT_MOUSE_BUTTON_UP`. |
| `rs.ui.mouseDrag(x1, y1, x2, y2 [, steps [, button]])` | `(x1, y1, x2, y2 [, steps?: integer = 8 [, button?: string = "left"]])` **(yields)** | Press mouse button at `(x1, y1)`, interpolate motion across `steps` frames (`1..600`) to `(x2, y2)`, then release and wait one frame for release processing. |
| `rs.ui.mouseWheel(x, y, deltaY [, deltaX])` | `(x: number, y: number, deltaY: number [, deltaX?: number = 0])` | Push mouse move to `(x, y)` followed by `SDL_EVENT_MOUSE_WHEEL`. |
| `rs.ui.pinch(x, y, deltaScale)` | `(x: number, y: number, deltaScale: number)` | Push mouse move to `(x, y)` followed by `SDL_EVENT_PINCH_BEGIN`, `SDL_EVENT_PINCH_UPDATE(deltaScale)`, and `SDL_EVENT_PINCH_END` (`deltaScale > 1.0` zooms in, `< 1.0` zooms out). |
| `rs.ui.keyPress(keyName [, mods])` | `(keyName: string [, mods?: table])` | Push `SDL_EVENT_KEY_DOWN` + `SDL_EVENT_KEY_UP`. Supports `"a"`..`"z"`, `"0"`..`"9"`, `"f1"`..`"f12"`, `"escape"`, `"enter"`, `"space"`, `"tab"`, `"delete"`, `"backspace"`, `"up"`, `"down"`, `"left"`, `"right"`, with strict boolean `mods = { cmd = bool, ctrl = bool, shift = bool, alt = bool }`. Note: on macOS, AppKit native menu key equivalents (`Cmd+S`/`Z`/`D`/`N`/`O`/`I`/`R`) are handled by macOS menus rather than SDL key events; prefer direct `rs.scene.*` / `rs.ui.*` APIs for portable automation. |
| `rs.ui.screenshot(path)` | `(path: string) -> RsImage` **(yields)** | Arm swapchain capture on the active Metal/OpenGL backend, yield one frame for `endFrame()` capture at native drawable (HiDPI) resolution, save top-down RGBA8 PNG to `path`, and return the loaded `RsImage` userdata. |
| `rs.ui.state()` | `() -> table` | Return live diagnostic snapshot (see schema below). |
| `rs.ui.quit([exitCode])` | `(exitCode?: integer = 0)` **(yields)** | Shut down the application cleanly with `exitCode` in `0..255` (default `0`). `os.exit()` is also routed through `rs.ui.quit()` in GUI mode. |

### `rs.ui.state()` Schema

```lua
{
    windowWidth = 1280, windowHeight = 800,
    drawableWidth = 2560, drawableHeight = 1600,
    gfxBackend = "metal",        -- "metal" | "opengl" | "vulkan"
    frameCount = 42,
    workspace = "render",        -- "edit" | "render"
    renderView = "live",         -- "live" | "final"
    activeEngine = "pathtracer_metal_gpu",
    sceneVersion = 3,
    objectCount = 6,
    lightCount = 2,
    selectedObjectId = 2,        -- integer or nil
    preview = {
        hasTexture = true, isRendering = false, isDraft = false,
        isPaused = false, isUpToDate = true, hasError = false, progress = 1.0,
        lastRenderMs = 18.4, launchCount = 2, cancelCount = 0,
        completedCount = 2, failedCount = 0,
        engineShortName = "Path Tracer GPU", lastError = "",
    },
    finalRender = {
        isRendering = false, hasImage = true, hasExportableImage = true,
        state = "completed", error = "",
        zoom = 1.5, fitToWindow = false,
    },
    logErrorCount = 0,
}
```

---

## 5. Examples

### Example A — Headless Render + AOV + Pixel Trace + Diff Verification

Run with: `raysplitter-cli --lua scripts/verify_render.lua`

```lua
-- Inspect scene geometry & normal health before rendering
local health = rs.scene.health()
assert(health.objectCount >= 1, "Scene must contain geometry")
assert(#health.warnings == 0, "Unexpected scene health warnings")

-- Render a baseline and a high-SPP reference, plus a shading-normal AOV
local fastImg, fastMetrics = rs.render.render({
    engine = "pathtracer_cpu",
    width = 320, height = 180, spp = 16, bounces = 6,
    output = "/tmp/rs_fast.png",
})
local refImg = rs.render.render({
    engine = "pathtracer_cpu",
    width = 320, height = 180, spp = 64, bounces = 6,
    output = "/tmp/rs_ref.png",
})
local normalAov = rs.render.aov("shading-normals", {
    width = 320, height = 180,
    output = "/tmp/rs_normals.png",
})

-- Quantitative image sanity & diff verification
local stats = fastImg:stats()
assert(stats.nanInfPixels == 0, "Found NaN/Inf pixels")
assert(stats.meanLuminance > 0.02, "Render unexpectedly dark")

local diff, heatmap = rs.image.diff(fastImg, refImg, {
    amplify = 8.0,
    output = "/tmp/rs_diff.png",
})
assert(diff.psnrDb > 22.0, string.format("PSNR too low: %.2f dB", diff.psnrDb))

-- Single-pixel bounce inspection at image center
local trace = rs.render.tracePixel(160, 90, { width = 320, height = 180, sampleIndex = 0 })
assert(#trace.bounces >= 1 and trace.bounces[1].hit, "Center ray missed scene")

rs.log.info(string.format(
    "Verified %dx%d render in %.1f ms (PSNR=%.2f dB, hit=%s, normalAov=%dx%d, diff=%dx%d)",
    fastImg:width(), fastImg:height(), fastMetrics.elapsedMs, diff.psnrDb,
    trace.bounces[1].objectName, normalAov:width(), normalAov:height(),
    heatmap:width(), heatmap:height()))
```

### Example B — GUI Automated Screenshot + IPR Settle + Zoom Verification

Run with: `RaySplitter.app/Contents/MacOS/RaySplitter --gfx=metal --window-size 1280x800 --lua scripts/verify_gui.lua`

```lua
-- 1. Settle into Edit workspace and capture initial composited window screenshot
rs.ui.waitFrames(3)
local editShot = rs.ui.screenshot("/tmp/gui_edit.png")
assert(editShot:width() >= 1280 and editShot:stats().nanInfPixels == 0)

-- 2. Switch to Render workspace, wait for Live Preview (IPR) to settle, verify no retry loop
rs.ui.setWorkspace("render")
assert(rs.ui.waitPreviewSettled(15000), "Live Preview timed out")
local stBefore = rs.ui.state()
assert(stBefore.workspace == "render" and stBefore.preview.hasTexture and not stBefore.preview.hasError)
local launchesBefore = stBefore.preview.launchCount

-- Confirm IPR stays idle across 10 subsequent frames (regression check against infinite relaunches)
rs.ui.waitFrames(10)
assert(rs.ui.state().preview.launchCount == launchesBefore, "Unexpected IPR relaunch while idle")
local iprShot = rs.ui.screenshot("/tmp/gui_ipr.png")
assert(iprShot:stats().meanLuminance > 0.01)

-- 3. Trigger Final Render, wait for completion, and verify trackpad pinch zoom inside Final viewer
rs.ui.triggerFinalRender()
assert(rs.ui.waitFinalRender(60000), "Final Render timed out")
rs.ui.waitFrames(2)

local stFinal = rs.ui.state()
assert(stFinal.renderView == "final" and stFinal.finalRender.hasExportableImage)
local zoomBefore = stFinal.finalRender.zoom

-- Pinch-zoom at center of the 1280x800 window
rs.ui.pinch(640, 400, 1.5)
rs.ui.waitFrames(2)

local stZoomed = rs.ui.state()
assert(stZoomed.finalRender.zoom > zoomBefore, "Expected pinch gesture to increase Final Render zoom")
local zoomedShot = rs.ui.screenshot("/tmp/gui_final_zoomed.png")
assert(zoomedShot:stats().meanLuminance > 0.01)
assert(stZoomed.logErrorCount == 0, "Unexpected runtime errors during GUI automation")

rs.ui.quit(0)
```
