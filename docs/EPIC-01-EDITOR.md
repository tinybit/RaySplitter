# Epic 1 — Foundations & Quad-View 3D Scene Editor

> **Status: Completed** (merged in PRs #1–#10; refined in PRs #12–#15, #24–#26, #28–#32, and #34–#35).
> Subsequent UX upgrades replaced `ImGuizmo` with our unified native `TransformGizmo` (`src/editor/transform_gizmo.{hpp,cpp}`), added a native macOS AppKit menu bar with persistent **`File → Open Recent`** (`rs::io::RecentFiles`), smooth live window resizing, a dedicated top studio icon toolbar + sidebar toggles, per-pane 8-mode view dropdowns (`Perspective`, `Render Camera`, `Top`/`Bottom`/`Front`/`Back`/`Right`/`Left`), Left-drag marquee box selection + multi-object rigid group transforms + unified `Option+Left-drag` pan / `Right-drag` 3D orbit, collapsible model groups, Photoshop-style eye visibility icons + semantic vector entity type icons + double-click/`F2` inline renaming, live in-viewport ray-traced **Render Preview (IPR)** (`ViewportPreview`), first-person **Fly Mode** (`WASD` + trackpad/mouse free-look), orthographic blueprint grids behind 3D geometry, and Maya-style thick parametric selection cages via a GLSL 410 geometry shader.

This document is the original implementation blueprint for **Epic 1** of **RaySplitter**. No ray-tracing rendering engine is implemented in Epic 1 yet; instead, we establish the permanent modular layered codebase, cross-platform CMake build (macOS, Windows, and Linux), interactive 4-viewport 3D scene editor, shared geometric ray-intersection layer (used immediately for picking and reused directly in Epic 2), and lossless `.scene.json` persistence.

---

## 1. Goals & Explicit Non-Goals

### Goals (In Scope for Epic 1)
- Clean, compiler-enforced CMake target hierarchy (`rs_core`, `rs_scene`, `rs_io`, `rs_gfx_api`, `rs_gfx_opengl`, `rs_editor`, `raysplitter`, `rs_tests`).
- Swappable `IViewportBackend` interface implemented first by `OpenGLBackend` (OpenGL 4.1 Core, macOS + Windows + Linux).
- Classic **4-viewport 3D editor** inside a Dear ImGui docking workspace:
  - **Top** (Orthographic), **Front** (Orthographic), **Right / Side** (Orthographic), and **Perspective / Render Camera** (toggleable between free orbit camera and locked Scene Render Camera).
  - Ability to maximize any single viewport and toggle back to 2×2 quad view.
  - Per-viewport Wireframe / Shaded toggle and reference grids + world axes.
- Scene authoring for core primitives & scene entities:
  - Primitives: **Sphere**, **Box**, **Cylinder**, **Cone**, **Plane**.
  - Lights: **Point Light**, **Directional Light** (visualized as wireframe gizmos/icons in viewports, selectable and movable).
  - **Scene Render Camera** (visualized as a wireframe frustum in the 3 orthographic views and in free Perspective view; selectable/movable like any object, or controlled directly when "Camera View" is active).
- Interactive manipulation:
  - Click-to-select in any viewport via **shared CPU ray-scene intersection** (identical across every GPU backend).
  - `ImGuizmo` interactive **Translate (`W`)**, **Rotate (`E`)**, and **Scale (`R`)** in all 4 viewports (World/Local toggle + optional snap).
  - Scene Hierarchy panel (select, rename, duplicate, hide/show, delete).
  - Inspector panel (Transform, Geometry parameters, Material properties, Light properties, Render Camera FOV/near/far/aspect/look-at).
- **Undo / Redo** (`Cmd+Z` / `Cmd+Shift+Z` on macOS, `Ctrl+Z` / `Ctrl+Y` on Windows & Linux).
- **Save / Load** scenes as versioned human-readable `.scene.json` files using native OS dialogs (`SDL_ShowOpenFileDialog` / `SDL_ShowSaveFileDialog`, backed by AppKit on macOS, Win32 on Windows, and XDG Desktop Portal / Zenity on Linux), plus a built-in default starter scene so launching RaySplitter immediately shows something interesting.
- **Stub Render button / Render Output panel hook** (placeholder or clean architectural slot ready for Epic 2's `IRenderEngine` without needing to refactor the editor shell).
- Headless **Catch2** unit tests + GitHub Actions CI building and testing on `macos-latest`, `windows-latest`, and `ubuntu-latest`.

### Explicit Non-Goals (Deferred to Later Epics)
- CPU/GPU ray-tracing pixel generation (Epic 2).
- `.obj` / `.gltf` / `.glb` mesh import, texture loading, and BVH acceleration (Epic 3).
- PBR path tracing, HDRI lighting, Metal/Vulkan viewport backends (Epic 4).
- Multi-selection / parent-child scene graph parenting (keep flat object list with clean IDs in Epic 1; optional hierarchy parenting can be added cleanly later when glTF node trees arrive in Epic 3).

---

## 2. Detailed Module & Interface Design

### 2.1 `rs_core` (`src/core/`)
**Links:** `glm::glm` only. **Zero** SDL, ImGui, JSON, or GPU headers.

- `types.hpp` / `ids.hpp`:
  - Strongly typed opaque IDs (`ObjectId`, `MaterialId`, `LightId`, `MeshId`) wrapping `uint64_t` (`0` = invalid) so IDs cannot be accidentally mixed.
- `math.hpp`:
  - `struct Ray { glm::vec3 origin; glm::vec3 dir; };`
  - `struct Aabb { glm::vec3 min; glm::vec3 max; ... };`
  - `struct Transform`:
    - Fields: `glm::vec3 position{0.0f}`, `glm::vec3 rotationDeg{0.0f}` (Euler XYZ degrees), `glm::vec3 scale{1.0f}`.
    - Helpers: `safeScale()` (clamps each component magnitude to `>= 1e-4f`), `modelMatrix()`, `invModelMatrix()`, `normalMatrix()`, `fromMatrix(const glm::mat4&)` (for decomposing `ImGuizmo` outputs cleanly).
- `log.hpp`:
  - Minimal structured logger (`Info`, `Warn`, `Error`) writing to `stderr` (and optionally an in-editor ring buffer for a status bar / log panel).

### 2.2 `rs_scene` (`src/scene/`)
**Links:** `rs_core` only.

- `camera.hpp`:
  - `enum class ProjectionType { Perspective, Orthographic };`
  - `struct Camera`:
    - `ProjectionType projection`
    - `glm::vec3 position`, `glm::vec3 target`, `glm::vec3 up{0, 1, 0}`
    - Perspective params: `float fovYDeg = 45.0f`, `float nearPlane = 0.05f`, `float farPlane = 500.0f`
    - Orthographic params: `float orthoHalfHeight = 5.0f`, `float orthoNear = -500.0f`, `float orthoFar = 500.0f`
    - Pure geometric helpers:
      - `glm::mat4 viewMatrix() const`
      - `glm::mat4 projectionMatrixGL(float aspect) const` (RH, depth `[-1, 1]`)
      - `glm::mat4 projectionMatrixZO(float aspect) const` (RH, depth `[0, 1]` — ready for Metal/Vulkan)
      - `core::Ray screenPointToRay(glm::vec2 uv01, float aspect) const` — generates the exact world-space ray for both perspective AND orthographic cameras (`uv01 ∈ [0,1]^2`, `(0,0)` = top-left). Used for viewport picking in Epic 1 and camera ray generation in Epic 2!
      - `std::array<glm::vec3, 8> frustumCornersWorld(float aspect, float visFar) const` — used to draw the Render Camera frustum wireframe in ortho/perspective views.
- `material.hpp`:
  - Forward-compatible `struct Material`:
    - `MaterialId id`, `std::string name`
    - `glm::vec3 albedo{0.8f, 0.8f, 0.8f}` (linear RGB)
    - `glm::vec3 specular{1.0f, 1.0f, 1.0f}`
    - `float shininess = 32.0f` (Phong exponent for Epic 2)
    - `float reflectivity = 0.0f` (`[0, 1]`)
    - `float transmission = 0.0f` (`[0, 1]`)
    - `float ior = 1.5f` (index of refraction)
    - `glm::vec3 emission{0.0f}`
    - Future PBR fields stored with clean defaults now (`float metallic = 0.0f`, `float roughness = 0.5f`) so `.scene.json` stays forward-compatible.
- `primitive.hpp`:
  - `enum class PrimitiveType { Sphere, Box, Cylinder, Cone, Plane };`
  - Canonical unit-space ray intersection functions (`HitResult intersectUnitPrimitive(PrimitiveType, const Ray& localRay, float tMin, float tMax)`):
    - Exact analytic intersections for unit Sphere (`r = 0.5`), unit Box (`[-0.5, 0.5]^3`), capped unit Cylinder (`r = 0.5, y ∈ [-0.5, 0.5]`), capped unit Cone (`r = 0.5` at `y = -0.5` to apex at `y = 0.5`), and unit Plane quad (`x,z ∈ [-0.5, 0.5], y = 0`).
    - Returns `{ bool hit; float t; glm::vec3 localNormal; }`.
- `light.hpp`:
  - `enum class LightType { Point, Directional };`
  - `struct Light { LightId id; std::string name; LightType type; Transform transform; glm::vec3 color{1.0f}; float intensity = 1.0f; bool enabled = true; };`
  - Note: For `Directional` lights, direction is derived from `transform` rotation applied to `(0, -1, 0)` so users can rotate directional lights with `ImGuizmo` just like objects!
- `scene.hpp`:
  - `struct SceneObject { ObjectId id; std::string name; PrimitiveType primitive; Transform transform; MaterialId materialId; bool visible = true; };`
  - `struct RenderSettings` (persisted alongside the scene so Epic 2 plugs right in): `uint32_t width = 1280`, `uint32_t height = 720`, `uint32_t samplesPerPixel = 4`, `uint32_t maxDepth = 5`, `glm::vec3 backgroundColor{0.08f, 0.09f, 0.11f}`.
  - `class Scene`:
    - Owns `std::vector<SceneObject>`, `std::vector<Material>`, `std::vector<Light>`, `Camera renderCamera`, `RenderSettings renderSettings`, and monotonic ID generators.
    - Clean CRUD helpers (`addObject`, `removeObject`, `duplicateObject`, `findObject`, `addLight`, `addMaterial`, `createDefaultScene()`).
    - Value-copyable (`Scene` copy is cheap in Epic 1–2 → powers both `UndoStack` and Epic 2's `SceneSnapshot`!).
- `picking.hpp`:
  - `struct PickResult { enum class Kind { None, Object, Light, RenderCamera }; Kind kind; uint64_t id; float distance; };`
  - `PickResult pickScene(const Scene& scene, const Ray& worldRay)`:
    - Tests all visible `SceneObject`s by transforming `worldRay` into local unit space via `invModelMatrix`, intersecting the unit primitive, and comparing world-space ray distance `t`.
    - Also tests `Light` gizmo proxy spheres and the `RenderCamera` proxy sphere so clicking a light or camera in any viewport selects it too!
- `framebuffer.hpp`:
  - Included cleanly in `rs_scene` now (`width`, `height`, linear `std::vector<glm::vec3> linearRgb`, `std::vector<uint8_t> rgba8`, `std::atomic<uint64_t> revision`) so `IViewportBackend::updateImageTexture` is already wired against the real type before Epic 2 begins.

### 2.3 `rs_io` (`src/io/`)
**Links:** `rs_scene`, `nlohmann_json::nlohmann_json`.

- `scene_json.hpp` / `scene_json.cpp`:
  - `std::expected<void, std::string> saveSceneToFile(const Scene& scene, const std::filesystem::path& path);` *(or clean `Result<T>` struct if targeting widest Apple Clang / MSVC C++20 compatibility without relying on C++23 `std::expected`!)*
    - **Decision:** Use a tiny `rs::core::Result<T>` (value or `std::string error`) in `rs_core` so we stay strictly standard **C++20** across Apple Clang and MSVC.
  - `Result<Scene> loadSceneFromFile(const std::filesystem::path& path);`
  - **Atomic save:** Writes JSON to `path + ".tmp"` and renames onto `path`, preventing truncated/corrupted scene files if anything fails mid-write.
  - **Schema (`schemaVersion: 1`):**
    ```json
    {
      "schemaVersion": 1,
      "app": "RaySplitter",
      "renderSettings": { "width": 1280, "height": 720, "samplesPerPixel": 4, "maxDepth": 5, "backgroundColor": [0.08, 0.09, 0.11] },
      "renderCamera": { "position": [4, 3, 6], "target": [0, 0.5, 0], "up": [0, 1, 0], "fovYDeg": 45, "nearPlane": 0.05, "farPlane": 500 },
      "materials": [ { "id": 1, "name": "Default Matte", "albedo": [0.8, 0.8, 0.8], "specular": [1, 1, 1], "shininess": 32, "reflectivity": 0, "transmission": 0, "ior": 1.5, "emission": [0, 0, 0], "metallic": 0, "roughness": 0.5 } ],
      "objects": [ { "id": 1, "name": "Sphere 1", "primitive": "sphere", "visible": true, "materialId": 1, "transform": { "position": [0, 0.5, 0], "rotationDeg": [0, 0, 0], "scale": [1, 1, 1] } } ],
      "lights": [ { "id": 1, "name": "Key Light", "type": "point", "enabled": true, "color": [1, 0.98, 0.95], "intensity": 2.0, "transform": { "position": [3, 5, 4], "rotationDeg": [0, 0, 0], "scale": [1, 1, 1] } } ]
    }
    ```
  - Validates required fields, rejects unknown future `schemaVersion`, tolerates missing optional fields with safe defaults, and restores ID generator high-water marks after load so newly added objects never collide with loaded IDs.

### 2.4 `rs_gfx_api` & `rs_gfx_opengl` (`src/gfx/`)
**Links (`rs_gfx_api`):** `rs_scene`, `SDL3::SDL3-static`, `imgui` (interface only).
**Links (`rs_gfx_opengl`):** `rs_gfx_api`, `glad` (OpenGL 4.1 Core).

#### The Viewport Backend Interface (`src/gfx/viewport_backend.hpp`)
```cpp
namespace rs::gfx {

enum class BackendType { OpenGL, Metal, Vulkan };

struct ViewportTexture {
    ImTextureID textureId = 0; // Opaque to editor
    glm::vec2 uv0{0.0f, 0.0f}; // Handles GL bottom-left vs Metal/Vulkan top-left
    glm::vec2 uv1{1.0f, 1.0f};
};

enum class ShadingMode { Shaded, Wireframe, ShadedWireframe };

struct SelectionHighlight {
    scene::PickResult::Kind kind = scene::PickResult::Kind::None;
    uint64_t id = 0;
};

struct ViewportRenderRequest {
    uint32_t viewportSlot = 0; // 0..3 for quad views
    uint32_t pixelWidth = 1;   // Native Retina/HiDPI pixel dimensions
    uint32_t pixelHeight = 1;
    scene::Camera camera;
    ShadingMode shadingMode = ShadingMode::Shaded;
    bool showGrid = true;
    int gridPlane = 1;         // 0=YZ (Right), 1=XZ (Top/Persp), 2=XY (Front)
    bool showRenderCameraFrustum = true;
    bool showLightGizmos = true;
    float renderCameraAspect = 16.0f / 9.0f;
    SelectionHighlight selection;
    glm::vec3 clearColor{0.13f, 0.14f, 0.16f};
};

class IViewportBackend {
public:
    virtual ~IViewportBackend() = default;

    virtual BackendType type() const = 0;
    virtual const char* name() const = 0;

    // Called BEFORE SDL_CreateWindow so backend specifies SDL_WINDOW_OPENGL / METAL / VULKAN
    virtual SDL_WindowFlags requiredWindowFlags() const = 0;
    virtual void configureWindowHints() const {}

    virtual core::Result<void> init(SDL_Window* window) = 0;
    virtual void shutdown() = 0;

    virtual void processEvent(const SDL_Event& event) = 0;
    virtual void beginFrame() = 0;
    virtual void endFrame() = 0; // Renders ImGui draw data & presents swapchain

    virtual ViewportTexture renderViewport(
        const scene::Scene& scene,
        const ViewportRenderRequest& request) = 0;

    // Uploads RGBA8 pixel buffer (used in Epic 2+ for live ray-traced output)
    virtual ViewportTexture updateImageTexture(
        uint32_t imageSlot,
        uint32_t width,
        uint32_t height,
        std::span<const uint8_t> rgba8) = 0;
};

std::unique_ptr<IViewportBackend> createViewportBackend(BackendType type);

} // namespace rs::gfx
```

#### `OpenGLBackend` Implementation Details (`src/gfx/backends/opengl/`)
- Requests OpenGL **4.1 Core Profile** (`SDL_GL_CONTEXT_MAJOR_VERSION = 4`, `MINOR = 1`, `CORE`, `FORWARD_COMPATIBLE_FLAG` on macOS).
- Initializes `gladLoadGLLoader(reinterpret_cast<GLADloadproc>(SDL_GL_GetProcAddress))`, `ImGui_ImplSDL3_InitForOpenGL`, and `ImGui_ImplOpenGL3_Init("#version 410 core")`.
- Pre-generates clean unit primitive GPU meshes once at `init()` (unit Sphere 32×24, unit Box, capped unit Cylinder 32-seg, capped unit Cone 32-seg, unit Plane quad) using exact canonical dimensions matching `rs_scene::primitive.hpp`.
- Maintains 4 offscreen FBOs (`GL_RGBA8` color texture + `GL_DEPTH24_STENCIL8` renderbuffer, lazily resized when `pixelWidth`/`pixelHeight` changes) and returns `ViewportTexture { texId, uv0=(0,1), uv1=(1,0) }` to flip OpenGL's bottom-left origin cleanly for `ImGui::Image`.
- Uses only **2 tiny GLSL 410 shaders**:
  1. `mesh_shader` — simple double-sided headlight + scene directional/point preview lighting (`albedo`, `normalMatrix`, subtle selection tint/highlight).
  2. `line_shader` — unlit vertex-colored lines for adaptive ortho/perspective grids, colored XYZ world axes, wireframe overlays, light icons (diamond/sun-ray lines), and the Render Camera wireframe frustum.
- Renders Wireframe via `glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)` (supported in OpenGL 4.1 Core) and ShadedWireframe with subtle `glPolygonOffset` so edges don't Z-fight.

### 2.5 `rs_editor` (`src/editor/`)
**Links:** `rs_scene`, `rs_io`, `rs_gfx_api`, `imgui`, `imguizmo`.

#### 4-Viewport Layout & Controls (`quad_viewport.hpp/.cpp`)
Default layout inside a full-window Dear ImGui DockSpace:
- **Top Menu Bar:** `File` (New, Open, Save, Save As, Quit), `Edit` (Undo, Redo, Duplicate, Delete), `Add` (Sphere, Box, Cylinder, Cone, Plane, Point Light, Directional Light), `View` (Quad View / Maximize Active Viewport, Reset Cameras, Grid toggle), `Render` (Render Settings / Epic 2 Render trigger placeholder).
- **Left Dock:** **Scene Hierarchy** (Objects list, Lights list, Render Camera entry, quick `+` Add dropdown, visibility eyeball toggle, selection highlight).
- **Center Dock:** **Quad Viewport** (2×2 equal grid by default; clicking `[Max]` or pressing `Alt+W` toggles between 2×2 and full-size active viewport):
  - **Slot 0 (Top-Left): Top** — Orthographic looking down `-Y` (`up = (0, 0, -1)`), XZ grid.
  - **Slot 1 (Top-Right): Front** — Orthographic looking along `-Z` (`up = (0, 1, 0)`), XY grid.
  - **Slot 2 (Bottom-Left): Right** — Orthographic looking along `-X` (`up = (0, 1, 0)`), YZ grid.
  - **Slot 3 (Bottom-Right): Perspective / Render Camera** — Toggle button in viewport header switches between **Free Perspective** (orbit/pan/zoom around pivot) and **Render Camera** (looks through `scene.renderCamera`; orbiting/panning/zooming moves the Render Camera itself, with aspect-ratio framing guides!).
- **Right Dock:** **Inspector** (context-sensitive for selected Object, Light, or Render Camera):
  - Name, Visibility/Enabled toggle, Transform (`Position`, `Rotation`, `Scale` drag widgets with undo coalescing), Primitive type selector, Material selector + inline Material property editor (color picker, specular, shininess, reflectivity, transmission, IOR, emission), Render Camera properties (FOV, Near, Far, Aspect/Resolution), and Render Settings preview.
- **Bottom Status Bar:** Active backend name (`OpenGL 4.1 Core`), active tool (`Translate [W] / Rotate [E] / Scale [R]`), World/Local mode, Snap status, dirty `*` indicator + current scene file path, FPS/frame time.

#### Viewport Navigation & Gizmo Ergonomics
- **Orthographic views (Top / Front / Right):**
  - **Right-mouse drag or Middle-mouse drag:** Pan (exact 1:1 world-to-pixel movement matching `orthoHalfHeight`).
  - **Mouse wheel:** Zoom smoothly toward cursor (adjusts `orthoHalfHeight` clamped to `[0.1, 200.0]`).
  - **Left-click (when not dragging gizmo):** CPU ray-pick object/light/camera at cursor.
  - **`F` key:** Frame selected object (or scene origin) across active viewport (or all 4 with `Shift+F`).
- **Perspective view:**
  - **Right-mouse drag (or Alt+Left-drag):** Orbit yaw/pitch around target.
  - **Middle-mouse drag (or Shift+Right-drag):** Pan target in camera plane.
  - **Mouse wheel:** Dolly zoom toward target.
  - **Left-click:** CPU ray-pick.
- **Gizmo Manipulation (`ImGuizmo`):**
  - Hotkeys: `Q` (Select only), `W` (Translate), `E` (Rotate), `R` (Scale), `X` (Toggle World/Local).
  - Each viewport uses `ImGuizmo::SetID(slot)`, `SetDrawlist()`, `SetRect(...)`, and `SetOrthographic(isOrtho)`.
  - Only the active/hovered viewport accepts gizmo clicks to prevent cross-viewport conflicts; non-hovered viewports still update live at 60Hz as you drag an object in another viewport!
  - **Undo coalescing:** Captures a `Scene` snapshot at the exact frame `ImGuizmo::IsUsing()` transitions `false → true`, and commits one clean entry to `UndoStack` when it transitions `true → false`. Same pattern for ImGui `DragFloat3` / `ColorEdit3` using `IsItemActivated()` / `IsItemDeactivatedAfterEdit()`.

#### Async Native File Dialog Bridge (`file_dialogs.hpp/.cpp`)
- Wraps `SDL_ShowOpenFileDialog` and `SDL_ShowSaveFileDialog` with `.scene.json` filter (`{"RaySplitter Scene", "json"}`).
- Because SDL3 dialog callbacks can execute on an OS worker thread, the callback simply pushes the chosen path (or cancel/error) into a `std::mutex`-guarded queue that `EditorApp::update()` drains safely on the main thread every frame.

---

## 3. Build System, Dependencies & Cross-Platform Strategy

### Pinned Dependencies (CMake `FetchContent` + 1 vendored loader)
| Library | Pin / Strategy | Purpose | License |
| --- | --- | --- | --- |
| `SDL3` (`libsdl-org/SDL`) | Tag `release-3.4.22`, static (`SDL_SHARED OFF`, `SDL_STATIC ON`) | Windowing, input, GL context, native file dialogs | zlib |
| `Dear ImGui` (`ocornut/imgui`) | Tag `v1.93.1-docking` | Docking editor UI, `imgui_impl_sdl3`, `imgui_impl_opengl3` | MIT |
| `ImGuizmo` (`CedricGuillemet/ImGuizmo`) | Pinned `master` SHA post-PR #434 (`49f0102` or newer) for ImGui 1.93 compatibility | 3D/Ortho Translate/Rotate/Scale gizmos | MIT |
| `glm` (`g-truc/glm`) | Tag `1.0.3` | Vectors, matrices, quaternions | MIT |
| `nlohmann/json` | Tag `v3.12.0` | `.scene.json` serialization | MIT |
| `Catch2` (`catchorg/Catch2`) | Tag `v3.16.1` | Headless unit tests (`rs_tests`) | BSL-1.0 |
| `glad` (OpenGL 4.1 Core) | Pre-generated C/H files vendored in `third_party/glad/` | OpenGL 4.1 Core loader with zero Python dependency at configure time | Public Domain / MIT |

### CMake Targets & Dependency Rules
- `rs_core` → `glm::glm`
- `rs_scene` → `rs_core`
- `rs_io` → `rs_scene`, `nlohmann_json::nlohmann_json`
- `rs_gfx_api` → `rs_scene`, `SDL3::SDL3-static`, `rs_imgui`
- `rs_gfx_opengl` → `rs_gfx_api`, `rs_glad` (links `OpenGL::GL` on macOS, Windows, and Linux)
- `rs_editor` → `rs_scene`, `rs_io`, `rs_gfx_api`, `rs_imgui`, `rs_imguizmo`
- `raysplitter` (executable) → `rs_editor`, `rs_gfx_opengl` *(linked only at the app/factory boundary!)*
- `rs_tests` (executable) → `rs_core`, `rs_scene`, `rs_io`, `Catch2::Catch2WithMain` *(100% headless!)*

### Cross-Platform Hygiene (macOS, Windows, and Linux)
- Strict **C++20** (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_STANDARD_REQUIRED ON`, `CMAKE_CXX_EXTENSIONS OFF`).
- Compiler flags:
  - Clang / Apple Clang / GCC: `-Wall -Wextra -Wpedantic` (applied to RaySplitter targets only, never polluting third-party code).
  - MSVC: `/W4 /permissive- /Zc:__cplusplus` + `NOMINMAX` / `WIN32_LEAN_AND_MEAN`.
  - macOS OpenGL target only: `-DGL_SILENCE_DEPRECATION` scoped strictly to `rs_gfx_opengl`.
- Linux build dependencies: standard X11/Wayland/OpenGL dev headers for SDL3 (e.g. `libx11-dev`, `libxext-dev`, `libwayland-dev`, `libxkbcommon-dev`, `libgl-dev`, `libdbus-1-dev`), documented in `README.md` and installed automatically in CI. SDL3 handles Wayland/X11 and XDG Desktop Portal file dialogs out of the box.
- `CMakePresets.json` providing clean presets: `macos-debug`, `macos-release`, `windows-debug`, `windows-release`, `linux-debug`, `linux-release`.
- `.github/workflows/ci.yml` compiling and running `ctest` on `macos-latest`, `windows-latest`, and `ubuntu-latest` on every push/PR.

---

## 4. Technical Risk Register & Mitigations

| Risk | Why It Matters | Mitigation |
| --- | --- | --- |
| **ImGui v1.93 + ImGuizmo API mismatch** | Dear ImGui v1.92.8/1.93 changed `ImDrawList` signatures (`AddRect`/`AddPolyline` flags/thickness order, `ImDrawFlags_RoundAll`). Older `ImGuizmo 1.10` fails to compile. | Pin `ImGuizmo` to a commit on `master` after PR #434 (`49f0102`), verified during Milestone 1.1 build. |
| **Blurry viewports on Retina / Windows HiDPI** | ImGui reports widget sizes in logical points; rendering OpenGL FBOs at logical size looks blurry on 2x macOS Retina or 150% Windows displays. | Multiply ImGui `ContentRegionAvail` by `ImGui::GetIO().DisplayFramebufferScale` when allocating/rendering offscreen FBOs, and enable `SDL_WINDOW_HIGH_PIXEL_DENSITY`. |
| **SDL3 file dialog thread safety** | `SDL_ShowOpenFileDialog` / `SDL_ShowSaveFileDialog` callbacks may fire off the main thread. | Never mutate `Scene` or ImGui state inside the callback; push results into a `std::mutex` queue polled on the main loop. |
| **Zero-scale `NaN` explosion** | Dragging Scale to `0.0` in Inspector or `ImGuizmo` makes `modelMatrix` singular → `inverse(modelMatrix)` yields `NaN`s in picking & ray tracing. | Enforce `safeScale()` (`|s| >= 1e-4f`) inside `Transform` and clamp scale edits in Inspector/Gizmo. |
| **Non-uniform scale shading artifacts** | Transforming normals by `mat3(model)` instead of `transpose(inverse(mat3(model)))` distorts lighting on squashed spheres/cylinders. | Compute and pass `normalMatrix` everywhere (both OpenGL shader and CPU ray hit normal transforms). |
| **Quad-viewport `ImGuizmo` conflict** | Calling `ImGuizmo::Manipulate` across 4 ImGui windows in one frame without unique IDs/gating causes gizmo state corruption. | Assign unique `ImGuizmo::SetID(slot)` per viewport, disable interaction on non-hovered viewports when another viewport is actively dragging, and test dragging from all 4 views. |

---

## 5. Sub-Milestones & Definition of Done

We build Epic 1 in four incremental, runnable, verifiable slices:

### Milestone 1.1 — Build Skeleton, Layered Layout & Quad Viewport Shell
- Set up `CMakeLists.txt`, `CMakePresets.json`, `.gitignore`, vendored `third_party/glad/`, and all static library targets.
- Implement `rs_core` (`math`, `ids`, `log`, `result`), initial `rs_scene` (`Camera`, `Transform`, `Scene` stub), `rs_gfx_api` (`IViewportBackend`), and `rs_gfx_opengl` (`OpenGLBackend` with 4 offscreen FBOs + grid/axes shader).
- Implement Dear ImGui docking shell with 2×2 **Quad Viewport** (Top / Front / Right ortho + Perspective) with smooth pan, zoom, orbit, and single-viewport maximize.
- **Exit Criteria:** Clean C++20 build on macOS with zero warnings in RaySplitter targets; launches a crisp Retina window with 4 live navigable viewports; `ctest` runs initial `rs_core` & `Camera` math tests green.

### Milestone 1.2 — Primitives, Lights, Camera Frustum & CPU Ray Picking
- Implement full `Scene`, `Material`, `Light`, `SceneObject`, and unit-space analytic ray intersections (`Sphere`, `Box`, `Cylinder`, `Cone`, `Plane`) in `rs_scene`.
- Add unit preview mesh generators + lit shading + Wireframe / ShadedWireframe modes + Light gizmos + Render Camera wireframe frustum in `OpenGLBackend`.
- Wire CPU ray picking (`pickScene`) into all 4 viewports (both orthographic and perspective rays!) and build the **Scene Hierarchy** panel + `Add` menu + built-in starter scene.
- **Exit Criteria:** Can add/select/hide/delete all 5 primitives and both light types; Render Camera frustum visibly updates in Top/Front/Side views; clicking any object in any of the 4 views selects it accurately; Catch2 tests cover every unit primitive intersection (including rotated & non-uniformly scaled objects!).

### Milestone 1.3 — Transform Gizmos, Inspector, Undo/Redo & Scene Save/Load
- Integrate `ImGuizmo` across all 4 viewports (`W`/`E`/`R`, World/Local, snap, ortho + perspective).
- Build the complete **Inspector** panel (Transform, Geometry, Material, Light, Render Camera, Render Settings) and "Lock Perspective to Render Camera" toggle.
- Implement snapshot-based `UndoStack` with drag/edit coalescing (`Cmd/Ctrl+Z`, `Shift+Cmd+Z` / `Ctrl+Y`).
- Implement `rs_io` (`.scene.json` atomic save/load + schema validation) and thread-safe SDL3 native Open/Save dialogs (`New`, `Open`, `Save`, `Save As`, dirty-state prompt).
- **Exit Criteria:** Build a multi-object scene using all 4 views + gizmos + materials + lights + positioned Render Camera, undo/redo edits cleanly, save to `.scene.json`, restart app, load the file back identically; Catch2 tests verify JSON round-trip and error handling on malformed/corrupt files.

### Milestone 1.4 — Hardening, Cross-Platform CI & Epic 1 Exit Gate
- Add `.github/workflows/ci.yml` building & running `ctest` on `macos-latest`, `windows-latest`, and `ubuntu-latest`.
- Verify zero leaky includes across CMake targets (confirm `rs_core`, `rs_scene`, `rs_io` build completely headless without SDL/OpenGL/ImGui).
- Add a clean `README.md` with build/run instructions (macOS, Windows, Linux) and keyboard shortcuts, plus the Epic 2 handoff stub (`Render` menu/button wired cleanly to where `IRenderEngine` will attach).
- **Exit Criteria:** CI green on macOS, Windows, and Linux; clean working app verified interactively on macOS; ready to start **Epic 2 (Basic CPU Ray Tracer)**.
