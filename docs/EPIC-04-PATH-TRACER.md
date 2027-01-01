# Epic 4 — Monte Carlo PBR Path Tracer (CPU + Apple Metal GPU)

> **Status: Completed** (merged in [PR #37](https://github.com/tinybit/RaySplitter/pull/37); soft lighting, detached Live Preview popover, Denoise controls & SVGF/HW-RT v2 refined in PRs [#38](https://github.com/tinybit/RaySplitter/pull/38)–[#41](https://github.com/tinybit/RaySplitter/pull/41), [#44](https://github.com/tinybit/RaySplitter/pull/44)–[#45](https://github.com/tinybit/RaySplitter/pull/45))

Building on Epic 1–3's layered architecture, two-level SIMD `Bvh4` + `Tri4Block` acceleration, and glTF 2.0 asset pipeline, **Epic 4** introduces two new physically-based **Monte Carlo PBR Path Tracing engines** behind `rs::render::IRenderEngine` — **`Path Tracer (CPU)`** (`pathtracer_cpu`, cross-platform) and **`Path Tracer (Metal GPU)`** (`pathtracer_metal_gpu`, Apple Silicon native Metal compute) — bringing true **Global Illumination**, **soft shadows**, **anisotropic brushed-metal & clearcoat BSDFs**, **tinted Beer-Lambert glass**, and **HDRI importance sampling** to `Render Output`, live in-viewport **`Render Preview (IPR)`**, **`Fly Mode`**, and **`raysplitter-cli`**.

---

## 1. Physically-Based Scene Extensions

### 1.1 glTF 2.0 PBR Material Extensions (`rs::scene::Material`)
Backward-compatible with v1–v3 `.scene.json` files and imported directly from glTF 2.0 / `.glb` (`cgltf`):
- **`emissiveStrength`** (`KHR_materials_emissive_strength`): HDR radiance multiplier for emissive mesh lights.
- **`anisotropy` & `anisotropyRotationDeg`** (`KHR_materials_anisotropy`): Tangent-aligned brushed metal / machined dial microfacet roughness (`α_x`, `α_y`).
- **`clearcoat` & `clearcoatRoughness`** (`KHR_materials_clearcoat`): Dielectric IOR 1.5 top lacquer coat over diffuse/metallic substrates.
- **`volumeAttenuationColor` & `volumeAttenuationDistance`** (`KHR_materials_volume`): Beer-Lambert volumetric absorption `exp(-σ_a * dist)` inside transmissive glass.

### 1.2 Physical Area Lights & Soft Emitters (`rs::scene::Light`)
- **`LightType::Area`:** Rectangular studio softbox emitter (`width`, `height`, `doubleSided`, emitting along `worldDirection()` with local orthonormal basis `worldRight()` / `worldUp()`), visualized as a crisp softbox wireframe + emission arrow in interactive viewports (Apple Metal & OpenGL) and selectable/rotatable with `TransformGizmo`.
- **Soft Point & Sun Lights:** `radius > 0` gives spherical soft-shadow emission for Point lights; `angularRadiusDeg > 0` gives solar-disk soft shadows for Directional lights.

### 1.3 Path Tracer `RenderSettings`
- `pathTracerBounces` (default `8`, `1..32`): Maximum GI bounce depth.
- `russianRouletteDepth` (default `3`, `1..16`): Unbiased path termination depth.
- `fireflyClamp` (default `10.0`, `0` = unclamped): Soft indirect-bounce radiance clamp.
- `enableNextEventEstimation` (default `true`): Explicit direct-light sampling + Power-Heuristic Multiple Importance Sampling (MIS).
- `enableHdriImportanceSampling` (default `true`): Precomputed 2D equirectangular HDRI marginal/conditional CDF (`HdriImportanceTable`) with MIS.
- `enableDenoise` (default `false`), `denoiseStrength` (`0.25..2.50`, default `1.0`), `denoisePasses` (`1..5`, default `3`): Optional linear HDR edge-preserving À-Trous post-filter (upgraded in Epic 6A to SVGF per-pixel variance-guided G-Buffer Albedo & World-Normal denoising alongside Apple Silicon Hardware RT — see `docs/EPIC-06A-PATHTRACER-V2.md`).

---

## 2. Principled Monte Carlo BSDF & Progressive Integration (CPU + Metal GPU Parity)
- **Energy-Conserving Principled BSDF:**
  - Cosine-weighted diffuse Lambertian base.
  - **Heitz (2018) VNDF Anisotropic GGX** microfacet specular (`D_GGX_Aniso`, Smith height-correlated `G2`, Schlick Fresnel).
  - **Isotropic GGX Clearcoat** top lobe attenuating base reflection by `(1 - clearcoat * F_coat)`.
  - **Smooth & Rough Dielectric Glass Transmission** with Snell/Schlick Fresnel splitting, TIR, and Beer-Lambert interior volume absorption.
- **Next-Event Estimation (NEE) + Power-Heuristic MIS (`w = p_a² / (p_a² + p_b²)`):**
  - Samples Point (hard or spherical), Directional (sharp or sun-disk), Rectangular Area softboxes (also directly hitable by BSDF rays for crisp reflections!), and 2D CDF HDRI Environment Maps.
- **Progressive Sample Accumulation:**
  - Renders progressive passes (`1 → 2 → 4 → 8 → ...` SPP) across the full image so `Render Output` and live IPR display the whole frame immediately and refine smoothly without waiting for tile-by-tile completion.
