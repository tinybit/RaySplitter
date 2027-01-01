# Epic 5A — `.raysplitter` Self-Contained Project Archive & glTF 2.0 `.glb` Exporter

> **Status: Completed** (merged in [PR #42](https://github.com/tinybit/RaySplitter/pull/42))

Building on Epic 1–4's glTF 2.0 PBR material model, two-level SIMD mesh pipeline, and dual Whitted / Monte Carlo Path Tracing engines, **Epic 5A** introduces RaySplitter's native single-file project format (**`.raysplitter`**) and standalone **glTF 2.0 binary (`.glb`) export**.

---

## 1. Archive Format (`my_shot.raysplitter`)

A `.raysplitter` file is a standard ZIP archive (inspectable with any unzip tool, backed by vendored MIT `miniz` v3.0.2 with zero external dependencies):

```text
my_shot.raysplitter
├── scene.glb             # Standard Khronos glTF 2.0 binary (ZIP_STORED for fast ~15 ms saves):
│                         #   • All TriangleMesh binary float32/uint32 geometry (deduplicated/instanced)
│                         #   • Proxy unit meshes for analytic primitives (so QuickLook/Blender open it!)
│                         #   • All surface textures embedded directly (original JPG/PNG bytes preserved!)
│                         #   • All standard glTF 2.0 PBR materials + KHR_materials_* extensions
│                         #     (anisotropy, clearcoat, transmission, ior, volume, emissive_strength)
│                         #   • Lights (KHR_lights_punctual), Render Camera, and collapsible group nodes
├── environment.hdr       # Optional Radiance .hdr float32 (or .png/.jpg LDR) environment map (deflated)
└── studio.json           # Compact (~1 KB) RaySplitter-only studio metadata (deflated):
                          #   • RenderSettings (resolution, SPP, AA/filter, DoF, fog, exposure, ACES,
                          #     Path Tracer GI bounces, RR, fireflyClamp, NEE, HDRI IS, Denoise)
                          #   • Exact Render Camera look-at target, up vector, & name
                          #   • Per-node analytic primitive overrides (Sphere/Box/Cylinder/Cone/Plane),
                          #     visibility, groupName, and Whitted-specific material parameters
                          #   • Per-light physical emitter overrides (Area width/height/doubleSided,
                          #     Point radius, Directional sun angle, enabled flag)
```

---

## 2. Key Design Invariants

- **Zero Material Duplication:** Standard PBR materials live canonically in `scene.glb` (including `KHR_materials_anisotropy`, `KHR_materials_clearcoat`, `KHR_materials_transmission`, `KHR_materials_ior`, `KHR_materials_volume`, and `KHR_materials_emissive_strength`).
- **Zero Re-Compression Lag:** `rs::scene::Texture` optionally retains original encoded PNG/JPEG/HDR bytes loaded from disk or `.glb` so saving a 9×4K-texture asset (like Poly Haven `Camera_01_4k.gltf`) embeds the exact compact bytes in ~15 ms with zero quality loss.
- **100% Portable & Lossless:** Deleting or moving original imported `.obj`/`.gltf`/`.glb`/`.hdr` files never breaks a saved `.raysplitter` project; analytic primitives round-trip as exact mathematical shapes while still displaying as proxy meshes when `scene.glb` is opened in macOS QuickLook, Blender, Three.js, or Unreal.
- **Atomic Persistence & Backward Compatibility:** Writes atomically via `<path>.tmp` → rename (with Windows fallback); `.scene.json` remains fully supported for Open/Save As, tests, and CLI scripts.
- **Native Desktop Integration:** Default Save format is `.raysplitter`, `File → Export glTF (.glb)...` exports standalone `.glb` files, macOS `Info.plist` registers `.raysplitter` document types, `EditorApp` supports drag-and-drop (`SDL_EVENT_DROP_FILE`), and `raysplitter-cli` loads `.raysplitter` archives directly.
