#pragma once

#include "render/render_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace rs::render {

inline constexpr uint32_t kGuidingGridDim = 8u;
inline constexpr uint32_t kGuidingBinCount =
    kGuidingGridDim * kGuidingGridDim; // 64 equal-area bins
inline constexpr uint32_t kGuidingCellCount = 4096u;
inline constexpr uint32_t kGuidingCellMask = kGuidingCellCount - 1u;

/// Compact 272-byte directional guiding cell (65-entry monotonic CDF over 64 exact equal-area
/// cylindrical sphere bins, each of solid angle `4*pi / 64 = pi / 16` + validity flag).
/// Strictly 16-byte aligned for direct Metal upload.
struct alignas(16) GuidingCell {
    float cdf[kGuidingBinCount + 1u]{}; // monotonic in [0, 1], cdf[0]=0, cdf[64]=1
    uint32_t valid = 0u;                // 1 iff cell collected positive indirect radiance
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GuidingCell) == 272, "GuidingCell must be 272 bytes (17 x float4)");

/// Spatial-hash equal-area spherical directional guiding field shared identically by CPU and Metal.
struct PathGuidingField {
    std::vector<GuidingCell> cells; // size == kGuidingCellCount when valid
    glm::vec3 origin{0.0f};
    float invCellSize = 1.0f;
    float guidingProbability = 0.5f;
    uint32_t validCellCount = 0u;

    [[nodiscard]] bool valid() const noexcept {
        return cells.size() == kGuidingCellCount && validCellCount > 0u && invCellSize > 0.0f &&
               guidingProbability > 0.0f;
    }

    /// Deterministic spatial grid hash matching Metal GPU `hashGuidingCell` identically.
    [[nodiscard]] static inline uint32_t hashCell(int32_t ix, int32_t iy, int32_t iz) noexcept {
        const uint32_t ux = static_cast<uint32_t>(ix) * 73856093u;
        const uint32_t uy = static_cast<uint32_t>(iy) * 19349663u;
        const uint32_t uz = static_cast<uint32_t>(iz) * 83492791u;
        return (ux ^ uy ^ uz) & kGuidingCellMask;
    }

    /// Exact equal-area Archimedes cylindrical projection (`dOmega = 4*pi * du * dv` everywhere!):
    /// Maps unit world direction `d` -> `[0, 1)^2` with zero distortion bias.
    [[nodiscard]] static inline glm::vec2 dirToEqualAreaUv(const glm::vec3& d) noexcept {
        float u = std::atan2(d.z, d.x) * (1.0f / core::kTwoPi) + 0.5f;
        u = u - std::floor(u);
        if (u >= 1.0f || u < 0.0f || !std::isfinite(u)) {
            u = 0.0f;
        }
        const float v = std::clamp(0.5f * (1.0f - std::clamp(d.y, -1.0f, 1.0f)), 0.0f, 0.999999f);
        return glm::vec2{u, v};
    }

    /// Exact inverse of `dirToEqualAreaUv`: maps `(u, v) in [0, 1)^2` -> unit world direction
    /// with constant Jacobian `4*pi` (each of the 64 bins has exact solid angle `pi / 16`).
    [[nodiscard]] static inline glm::vec3 equalAreaUvToDir(const glm::vec2& uv) noexcept {
        const float y = std::clamp(1.0f - 2.0f * uv.y, -1.0f, 1.0f);
        const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float phi = (uv.x - 0.5f) * core::kTwoPi;
        return glm::vec3{r * std::cos(phi), y, r * std::sin(phi)};
    }

    [[nodiscard]] static inline uint32_t dirToBin(const glm::vec3& d) noexcept {
        const glm::vec2 uv = dirToEqualAreaUv(d);
        const uint32_t bx =
            std::min(static_cast<uint32_t>(uv.x * float(kGuidingGridDim)), kGuidingGridDim - 1u);
        const uint32_t by =
            std::min(static_cast<uint32_t>(uv.y * float(kGuidingGridDim)), kGuidingGridDim - 1u);
        return by * kGuidingGridDim + bx;
    }
};

/// Traces fast multithreaded online training paths to learn a spatial-hash 8×8 equal-area
/// directional radiance field for one-sample MIS path guiding on occluded indirect interiors.
[[nodiscard]] PathGuidingField buildPathGuidingField(const SceneSnapshot& snapshot,
                                                     const RenderConfig& config);

} // namespace rs::render
