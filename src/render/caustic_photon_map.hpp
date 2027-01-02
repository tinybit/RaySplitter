#pragma once

#include "render/render_engine.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace rs::render {

/// Compact 48-byte caustic photon deposited on a diffuse receiver surface after traversing at
/// least one specular/dielectric interface (`L S+ D`). Strictly 16-byte aligned so it uploads
/// directly to Metal GPU compute kernels without repacking.
struct alignas(16) CausticPhoton {
    float posAndPad[4]{};    // xyz = world position, w = 0
    float fluxAndPad[4]{};   // rgb = radiant flux (Watts), w = 0
    float normalAndPad[4]{}; // xyz = receiver geometric normal (unit), w = 0
};
static_assert(sizeof(CausticPhoton) == 48, "CausticPhoton must be 48 bytes (3 x float4)");

/// Spatial-hash caustic photon map shared identically by `PathTracerCpuEngine` and
/// `PathTracerMetalEngine`. Hash bucket `h = hashCell(ix, iy, iz) & hashMask` spans
/// `photons[cellOffsets[h] .. cellOffsets[h + 1] - 1]`.
struct CausticPhotonMap {
    std::vector<CausticPhoton> photons;
    std::vector<uint32_t> cellOffsets; // size == (hashMask + 1) + 1 when valid
    float gatherRadius = 0.08f;
    float intensity = 1.0f;
    uint32_t hashMask = 0u; // power-of-two tableSize - 1

    [[nodiscard]] bool valid() const noexcept {
        return !photons.empty() && hashMask > 0u &&
               cellOffsets.size() == static_cast<size_t>(hashMask) + 2u && gatherRadius > 1e-4f &&
               intensity > 0.0f;
    }

    /// Deterministic 3D integer grid hash matching Metal GPU `hashCausticCell` identically.
    [[nodiscard]] static inline uint32_t hashCell(int32_t ix, int32_t iy, int32_t iz,
                                                  uint32_t mask) noexcept {
        const uint32_t ux = static_cast<uint32_t>(ix) * 73856093u;
        const uint32_t uy = static_cast<uint32_t>(iy) * 19349663u;
        const uint32_t uz = static_cast<uint32_t>(iz) * 83492791u;
        return (ux ^ uy ^ uz) & mask;
    }
};

/// Traces forward caustic photons from explicit lights (Point, Directional, Area) and emissive
/// geometry strictly through specular/dielectric chains (`L S+ D`, honoring nested dielectrics,
/// Beer-Lambert volume absorption, and Cauchy chromatic dispersion), deposits photons onto
/// non-specular diffuse receivers, and packs them into an O(1) spatial hash grid.
[[nodiscard]] CausticPhotonMap buildCausticPhotonMap(const SceneSnapshot& snapshot,
                                                     const RenderConfig& config);

} // namespace rs::render
