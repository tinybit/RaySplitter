#include "render/render_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rs::render {

namespace {

[[nodiscard]] inline float safeNonNegFinite(float v, float fallback = 0.0f) noexcept {
    return (std::isfinite(v) && v >= 0.0f) ? v : fallback;
}

[[nodiscard]] inline float safeClampFinite(float v, float lo, float hi, float fallback) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

[[nodiscard]] inline glm::vec3
safeNonNegVec3(const glm::vec3& v, const glm::vec3& fallback = glm::vec3{0.0f}) noexcept {
    return glm::vec3{
        safeNonNegFinite(v.x, fallback.x),
        safeNonNegFinite(v.y, fallback.y),
        safeNonNegFinite(v.z, fallback.z),
    };
}

[[nodiscard]] inline glm::vec3
safeFiniteVec3(const glm::vec3& v, const glm::vec3& fallback = glm::vec3{0.0f}) noexcept {
    return glm::vec3{
        std::isfinite(v.x) ? v.x : fallback.x,
        std::isfinite(v.y) ? v.y : fallback.y,
        std::isfinite(v.z) ? v.z : fallback.z,
    };
}

[[nodiscard]] inline double srgbByteToLinear(uint8_t byte) noexcept {
    const double c = static_cast<double>(byte) / 255.0;
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

[[nodiscard]] inline double texelLuminanceSafe(const scene::Texture& tex, uint32_t sx,
                                               uint32_t sy) noexcept {
    const size_t idx =
        static_cast<size_t>(sy) * static_cast<size_t>(tex.width) + static_cast<size_t>(sx);
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
    if (tex.colorSpace == scene::TextureColorSpace::HdrFloat) {
        const size_t base = idx * 3u;
        const float fr = tex.rgbFloat[base + 0u];
        const float fg = tex.rgbFloat[base + 1u];
        const float fb = tex.rgbFloat[base + 2u];
        r = (std::isfinite(fr) && fr > 0.0f) ? static_cast<double>(fr) : 0.0;
        g = (std::isfinite(fg) && fg > 0.0f) ? static_cast<double>(fg) : 0.0;
        b = (std::isfinite(fb) && fb > 0.0f) ? static_cast<double>(fb) : 0.0;
    } else if (tex.colorSpace == scene::TextureColorSpace::Srgb) {
        const size_t base = idx * 4u;
        r = srgbByteToLinear(tex.rgba8[base + 0u]);
        g = srgbByteToLinear(tex.rgba8[base + 1u]);
        b = srgbByteToLinear(tex.rgba8[base + 2u]);
    } else {
        const size_t base = idx * 4u;
        r = static_cast<double>(tex.rgba8[base + 0u]) / 255.0;
        g = static_cast<double>(tex.rgba8[base + 1u]) / 255.0;
        b = static_cast<double>(tex.rgba8[base + 2u]) / 255.0;
    }
    // Clamp extreme HDR values before accumulation so totalWeight never overflows double/float.
    const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    return std::isfinite(lum) ? std::clamp(lum, 0.0, 1e12) : 0.0;
}

/// Builds a normalized 2D piecewise-constant CDF (marginal over rows, conditional per row) over
/// an equirectangular environment texture weighted by `luminance * sin(theta)` for low-variance
/// HDRI importance sampling and MIS. Area-integrates EVERY source texel inside each CDF bin (so
/// small 8K suns are never skipped), sanitizes NaN texels individually without pole bleed,
/// accumulates in double precision, and derives `pixelPdf` strictly from exact quantized CDF steps.
[[nodiscard]] HdriImportanceTable buildHdriImportanceTable(const scene::Texture& tex) {
    HdriImportanceTable table{};
    if (!tex.valid()) {
        return table;
    }

    const uint32_t cdfW = std::min(tex.width, 512u);
    const uint32_t cdfH = std::min(tex.height, 256u);
    if (cdfW == 0u || cdfH == 0u) {
        return table;
    }

    const size_t wSz = static_cast<size_t>(cdfW);
    const size_t hSz = static_cast<size_t>(cdfH);
    const size_t rowStride = wSz + 1u;

    table.width = cdfW;
    table.height = cdfH;
    table.marginalCdf.assign(hSz + 1u, 0.0f);
    table.conditionalCdf.assign(hSz * rowStride, 0.0f);
    table.pixelPdf.assign(wSz * hSz, 0.0f);

    std::vector<double> weights(wSz * hSz, 0.0);
    std::vector<double> rowSums(hSz, 0.0);
    double totalSum = 0.0;

    const double invH = 1.0 / static_cast<double>(cdfH);

    for (uint32_t y = 0u; y < cdfH; ++y) {
        const uint32_t sy0 = static_cast<uint32_t>((static_cast<uint64_t>(y) * tex.height) / cdfH);
        const uint32_t sy1 = std::max(
            sy0 + 1u,
            std::min(tex.height,
                     static_cast<uint32_t>((static_cast<uint64_t>(y + 1u) * tex.height) / cdfH)));

        const double v = (static_cast<double>(y) + 0.5) * invH;
        const double theta = v * static_cast<double>(core::kPi);
        const double sinTheta = std::max(std::sin(theta), 1e-4);

        const size_t ySz = static_cast<size_t>(y);
        const size_t pixelRowBase = ySz * wSz;
        const size_t cdfRowBase = ySz * rowStride;

        double rowSum = 0.0;
        for (uint32_t x = 0u; x < cdfW; ++x) {
            const uint32_t sx0 =
                static_cast<uint32_t>((static_cast<uint64_t>(x) * tex.width) / cdfW);
            const uint32_t sx1 = std::max(
                sx0 + 1u,
                std::min(tex.width, static_cast<uint32_t>(
                                        (static_cast<uint64_t>(x + 1u) * tex.width) / cdfW)));

            double cellLumSum = 0.0;
            uint64_t sampleCount = 0u;
            for (uint32_t sy = sy0; sy < sy1; ++sy) {
                for (uint32_t sx = sx0; sx < sx1; ++sx) {
                    cellLumSum += texelLuminanceSafe(tex, sx, sy);
                    ++sampleCount;
                }
            }
            const double avgLum =
                (sampleCount > 0u) ? (cellLumSum / static_cast<double>(sampleCount)) : 0.0;
            const double lum = std::max(avgLum, 1e-5);
            const double w = lum * sinTheta;
            weights[pixelRowBase + static_cast<size_t>(x)] = w;
            rowSum += w;
        }

        rowSums[ySz] = rowSum;
        totalSum += rowSum;

        table.conditionalCdf[cdfRowBase] = 0.0f;
        const double invRowSum = (rowSum > 0.0) ? (1.0 / rowSum) : 0.0;
        double running = 0.0;
        for (uint32_t x = 0u; x < cdfW; ++x) {
            const size_t xSz = static_cast<size_t>(x);
            running += weights[pixelRowBase + xSz];
            const float prev = table.conditionalCdf[cdfRowBase + xSz];
            const float c = static_cast<float>(running * invRowSum);
            table.conditionalCdf[cdfRowBase + xSz + 1u] = std::clamp(c, prev, 1.0f);
        }
        table.conditionalCdf[cdfRowBase + wSz] = 1.0f;
    }

    if (!(totalSum > 0.0) || !std::isfinite(totalSum)) {
        return HdriImportanceTable{};
    }

    table.totalWeight = static_cast<float>(
        std::min<double>(totalSum, static_cast<double>(std::numeric_limits<float>::max())));

    const double invTotal = 1.0 / totalSum;
    table.marginalCdf[0] = 0.0f;
    double runningMarginal = 0.0;
    for (uint32_t y = 0u; y < cdfH; ++y) {
        const size_t ySz = static_cast<size_t>(y);
        runningMarginal += rowSums[ySz];
        const float prev = table.marginalCdf[ySz];
        const float c = static_cast<float>(runningMarginal * invTotal);
        table.marginalCdf[ySz + 1u] = std::clamp(c, prev, 1.0f);
    }
    table.marginalCdf[hSz] = 1.0f;

    // Derive discrete pixelPdf strictly from the quantized float32 CDF differences so MIS PDF
    // evaluation agrees 100% with the exact probabilities sampled from marginalCdf/conditionalCdf.
    for (uint32_t y = 0u; y < cdfH; ++y) {
        const size_t ySz = static_cast<size_t>(y);
        const float pRow = std::max(0.0f, table.marginalCdf[ySz + 1u] - table.marginalCdf[ySz]);
        const size_t pixelRowBase = ySz * wSz;
        const size_t cdfRowBase = ySz * rowStride;
        for (uint32_t x = 0u; x < cdfW; ++x) {
            const size_t xSz = static_cast<size_t>(x);
            const float pCol = std::max(0.0f, table.conditionalCdf[cdfRowBase + xSz + 1u] -
                                                  table.conditionalCdf[cdfRowBase + xSz]);
            table.pixelPdf[pixelRowBase + xSz] = pRow * pCol;
        }
    }

    return table;
}

/// Transforms the 8 canonical unit-primitive corners into world space to form a tight AABB.
/// Flat planes are padded slightly in Y (and any collapsed world axis is padded to >= 2e-4)
/// so axis-aligned slab intersection never misses a zero-thickness surface.
[[nodiscard]] core::Aabb computeWorldAabb(scene::PrimitiveType type,
                                          const glm::mat4& modelMatrix) noexcept {
    constexpr float kHalfExtent = 0.5f;
    constexpr float kPlaneLocalPad = 1e-4f;
    constexpr float kMinWorldPad = 1e-4f;

    const float halfY = (type == scene::PrimitiveType::Plane) ? kPlaneLocalPad : kHalfExtent;

    core::Aabb bounds;
    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? -kHalfExtent : kHalfExtent;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? -halfY : halfY;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? -kHalfExtent : kHalfExtent;
                const glm::vec3 worldCorner = glm::vec3{modelMatrix * glm::vec4{x, y, z, 1.0f}};
                bounds.expand(worldCorner);
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        if (bounds.max[axis] - bounds.min[axis] < 2.0f * kMinWorldPad) {
            bounds.min[axis] -= kMinWorldPad;
            bounds.max[axis] += kMinWorldPad;
        }
    }
    return bounds;
}

/// Transforms all 8 corners of an arbitrary local-space AABB (e.g. TriangleMesh::localBounds)
/// into world space and pads any collapsed world axis by `1e-4f` so slab tests stay watertight.
[[nodiscard]] core::Aabb computeWorldAabbFromLocal(const core::Aabb& localBounds,
                                                   const glm::mat4& modelMatrix) noexcept {
    constexpr float kMinWorldPad = 1e-4f;

    core::Aabb bounds;
    if (!localBounds.valid()) {
        const glm::vec3 origin = glm::vec3{modelMatrix[3]};
        bounds.min = origin - glm::vec3{kMinWorldPad};
        bounds.max = origin + glm::vec3{kMinWorldPad};
        return bounds;
    }

    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? localBounds.min.x : localBounds.max.x;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? localBounds.min.y : localBounds.max.y;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? localBounds.min.z : localBounds.max.z;
                const glm::vec3 worldCorner = glm::vec3{modelMatrix * glm::vec4{x, y, z, 1.0f}};
                bounds.expand(worldCorner);
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        if (bounds.max[axis] - bounds.min[axis] < 2.0f * kMinWorldPad) {
            bounds.min[axis] -= kMinWorldPad;
            bounds.max[axis] += kMinWorldPad;
        }
    }
    return bounds;
}

struct TextureEmissionStats {
    double avgLum = 0.0;
    double maxLum = 0.0;
    bool computed = false;
};

[[nodiscard]] TextureEmissionStats computeTextureEmissionStats(const scene::Texture& tex) noexcept {
    TextureEmissionStats stats{};
    stats.computed = true;
    if (!tex.valid()) {
        return stats;
    }
    const uint64_t totalTexels =
        static_cast<uint64_t>(tex.width) * static_cast<uint64_t>(tex.height);
    if (totalTexels == 0u) {
        return stats;
    }
    double sumLum = 0.0;
    double maxLum = 0.0;
    for (uint32_t y = 0u; y < tex.height; ++y) {
        for (uint32_t x = 0u; x < tex.width; ++x) {
            const double lum = texelLuminanceSafe(tex, x, y);
            sumLum += lum;
            if (lum > maxLum) {
                maxLum = lum;
            }
        }
    }
    stats.avgLum = std::isfinite(sumLum) ? (sumLum / static_cast<double>(totalTexels)) : 0.0;
    stats.maxLum = std::isfinite(maxLum) ? maxLum : 0.0;
    return stats;
}

/// Builds a power-weighted 1D CDF over all visible emissive geometry (mesh triangles and analytic
/// primitives) with exact area-PDF factors and O(1) per-object offsets for Veach MIS.
[[nodiscard]] EmissiveTable buildEmissiveTable(const SceneSnapshot& snapshot) {
    EmissiveTable table{};
    const size_t objCount = snapshot.objects.size();
    table.objectOffsets.assign(objCount, -1);
    if (objCount == 0u) {
        return table;
    }

    constexpr double kPiD = 3.14159265358979323846;
    constexpr double kSphereLocalAreaD = kPiD;
    constexpr double kCylinderLocalAreaD = 1.5 * kPiD;
    // Cone: base area pi/4 + slant lateral area pi*0.5*sqrt(1.25) = pi*sqrt(5)/4.
    const double kConeLocalAreaD = 0.25 * (1.0 + std::sqrt(5.0)) * kPiD;
    constexpr double kMinAreaD = 1e-12;
    constexpr double kMinDetD = 1e-18;
    constexpr double kMaxWeightD = 1e18;
    constexpr size_t kMaxTotalEmitters = static_cast<size_t>(std::numeric_limits<int32_t>::max());

    std::vector<TextureEmissionStats> texStatsCache(snapshot.textures.size());
    auto getTexStats = [&](int32_t texIdx) -> const TextureEmissionStats& {
        TextureEmissionStats& entry = texStatsCache[static_cast<size_t>(texIdx)];
        if (!entry.computed) {
            const auto& texPtr = snapshot.textures[static_cast<size_t>(texIdx)];
            if (texPtr && texPtr->valid()) {
                entry = computeTextureEmissionStats(*texPtr);
            } else {
                entry.computed = true;
            }
        }
        return entry;
    };

    std::vector<double> weights;

    for (size_t objIdx = 0u; objIdx < objCount; ++objIdx) {
        const CompiledObject& obj = snapshot.objects[objIdx];
        const scene::Material& mat = obj.material;
        const glm::vec3 baseEm =
            safeNonNegVec3(mat.emission) * safeNonNegFinite(mat.emissiveStrength, 0.0f);
        const float maxBaseEm = std::max({baseEm.r, baseEm.g, baseEm.b});
        if (!(maxBaseEm > 1e-8f) || !std::isfinite(maxBaseEm)) {
            continue;
        }
        const double baseLum = 0.2126 * static_cast<double>(baseEm.r) +
                               0.7152 * static_cast<double>(baseEm.g) +
                               0.0722 * static_cast<double>(baseEm.b);
        // Preserve strictly positive luminance weight even for extreme pure-blue emitters.
        const double effectiveBaseLum = std::max(baseLum, 0.01 * static_cast<double>(maxBaseEm));

        if (obj.primitive == scene::PrimitiveType::Mesh) {
            if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snapshot.meshes.size()) {
                continue;
            }
            const auto& meshPtr = snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
            if (!meshPtr || meshPtr->empty()) {
                continue;
            }
            const scene::TriangleMesh& mesh = *meshPtr;
            const uint32_t triCount = mesh.triangleCount();
            if (triCount == 0u ||
                static_cast<size_t>(triCount) > (kMaxTotalEmitters - table.emitters.size())) {
                continue;
            }

            const bool useEmissiveTex =
                mesh.hasTexCoords && obj.emissiveTexIndex >= 0 &&
                static_cast<size_t>(obj.emissiveTexIndex) < snapshot.textures.size() &&
                snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)] &&
                snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)]->valid();
            double texAvgLum = 1.0;
            const scene::Texture* emTex = nullptr;
            if (useEmissiveTex) {
                const TextureEmissionStats& ts = getTexStats(obj.emissiveTexIndex);
                if (!(ts.maxLum > 1e-12)) {
                    continue;
                }
                texAvgLum = std::max(ts.avgLum, 1e-4 * ts.maxLum);
                emTex = snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)].get();
            }

            const glm::dmat4 mD{obj.modelMatrix};
            const size_t baseOffset = table.emitters.size();
            table.emitters.reserve(baseOffset + static_cast<size_t>(triCount));
            weights.reserve(baseOffset + static_cast<size_t>(triCount));

            bool anyPositive = false;
            for (uint32_t tri = 0u; tri < triCount; ++tri) {
                const uint32_t i0 = mesh.indices[static_cast<size_t>(tri) * 3u + 0u];
                const uint32_t i1 = mesh.indices[static_cast<size_t>(tri) * 3u + 1u];
                const uint32_t i2 = mesh.indices[static_cast<size_t>(tri) * 3u + 2u];
                if (i0 >= mesh.positions.size() || i1 >= mesh.positions.size() ||
                    i2 >= mesh.positions.size()) {
                    table.emitters.push_back(
                        EmissiveEmitter{static_cast<uint32_t>(objIdx), tri, 0.0f, 0.0f});
                    weights.push_back(0.0);
                    continue;
                }

                const glm::dvec3 w0{mD * glm::dvec4{mesh.positions[i0], 1.0}};
                const glm::dvec3 w1{mD * glm::dvec4{mesh.positions[i1], 1.0}};
                const glm::dvec3 w2{mD * glm::dvec4{mesh.positions[i2], 1.0}};
                const double areaD = 0.5 * glm::length(glm::cross(w1 - w0, w2 - w0));

                if (!std::isfinite(areaD) || areaD <= kMinAreaD) {
                    table.emitters.push_back(
                        EmissiveEmitter{static_cast<uint32_t>(objIdx), tri, 0.0f, 0.0f});
                    weights.push_back(0.0);
                    continue;
                }

                const double invAreaD = 1.0 / areaD;
                const float invAreaF = static_cast<float>(invAreaD);
                if (!std::isfinite(invAreaF) || invAreaF <= 0.0f) {
                    table.emitters.push_back(
                        EmissiveEmitter{static_cast<uint32_t>(objIdx), tri, 0.0f, 0.0f});
                    weights.push_back(0.0);
                    continue;
                }

                double triLum = effectiveBaseLum;
                if (emTex != nullptr && i0 < mesh.texCoords.size() && i1 < mesh.texCoords.size() &&
                    i2 < mesh.texCoords.size()) {
                    const glm::vec2 uv0 = mesh.texCoords[i0];
                    const glm::vec2 uv1 = mesh.texCoords[i1];
                    const glm::vec2 uv2 = mesh.texCoords[i2];
                    const glm::vec2 uvC = (uv0 + uv1 + uv2) * (1.0f / 3.0f);
                    auto evalSampleLum = [&](const glm::vec2& uv) noexcept -> double {
                        const glm::vec4 s = emTex->sampleBilinear(uv);
                        const glm::vec3 em = baseEm * safeNonNegVec3(glm::vec3{s});
                        return 0.2126 * static_cast<double>(em.r) +
                               0.7152 * static_cast<double>(em.g) +
                               0.0722 * static_cast<double>(em.b);
                    };
                    const double avg4 = 0.25 * (evalSampleLum(uv0) + evalSampleLum(uv1) +
                                                evalSampleLum(uv2) + evalSampleLum(uvC));
                    // Floor by 25% of global texture average luminance so triangles with dark
                    // vertices but bright interior texels never receive zero CDF probability.
                    triLum = std::max(avg4, 0.25 * effectiveBaseLum * texAvgLum);
                }

                const double flux = std::clamp(areaD * triLum, 0.0, kMaxWeightD);
                if (flux > 0.0 && std::isfinite(flux)) {
                    anyPositive = true;
                    table.emitters.push_back(
                        EmissiveEmitter{static_cast<uint32_t>(objIdx), tri, 0.0f, invAreaF});
                    weights.push_back(flux);
                } else {
                    table.emitters.push_back(
                        EmissiveEmitter{static_cast<uint32_t>(objIdx), tri, 0.0f, 0.0f});
                    weights.push_back(0.0);
                }
            }

            if (anyPositive) {
                table.objectOffsets[objIdx] = static_cast<int32_t>(baseOffset);
            } else {
                table.emitters.resize(baseOffset);
                weights.resize(baseOffset);
            }
            continue;
        }

        // Analytic primitives (Sphere, Box, Cylinder, Cone, Plane)
        if (table.emitters.size() >= kMaxTotalEmitters) {
            continue;
        }

        const glm::dvec3 c0{obj.modelMatrix[0]};
        const glm::dvec3 c1{obj.modelMatrix[1]};
        const glm::dvec3 c2{obj.modelMatrix[2]};
        const double sx = glm::length(c0);
        const double sy = glm::length(c1);
        const double sz = glm::length(c2);
        const double absDetL = std::abs(glm::dot(c0, glm::cross(c1, c2)));

        double areaEstD = 0.0;
        double invAreaOrScaleD = 0.0;

        switch (obj.primitive) {
        case scene::PrimitiveType::Plane: {
            const double areaD = glm::length(glm::cross(c0, c2));
            if (std::isfinite(areaD) && areaD > kMinAreaD) {
                areaEstD = areaD;
                invAreaOrScaleD = 1.0 / areaD;
            }
            break;
        }
        case scene::PrimitiveType::Box: {
            const double aX = glm::length(glm::cross(c1, c2));
            const double aY = glm::length(glm::cross(c2, c0));
            const double aZ = glm::length(glm::cross(c0, c1));
            const double areaD = 2.0 * (aX + aY + aZ);
            if (std::isfinite(areaD) && areaD > kMinAreaD) {
                areaEstD = areaD;
                invAreaOrScaleD = 1.0 / areaD;
            }
            break;
        }
        case scene::PrimitiveType::Sphere: {
            if (std::isfinite(absDetL) && absDetL > kMinDetD) {
                invAreaOrScaleD = 1.0 / (kSphereLocalAreaD * absDetL);
                // Knud Thomsen ellipsoid surface area estimate (exact for uniform spheres).
                constexpr double kP = 1.6075;
                const double term =
                    (std::pow(sx * sy, kP) + std::pow(sy * sz, kP) + std::pow(sz * sx, kP)) / 3.0;
                areaEstD = kPiD * std::pow(std::max(term, 0.0), 1.0 / kP);
            }
            break;
        }
        case scene::PrimitiveType::Cylinder: {
            if (std::isfinite(absDetL) && absDetL > kMinDetD) {
                invAreaOrScaleD = 1.0 / (kCylinderLocalAreaD * absDetL);
                areaEstD = 0.5 * kPiD * (sx + sz) * sy + 0.5 * kPiD * sx * sz;
            }
            break;
        }
        case scene::PrimitiveType::Cone: {
            if (std::isfinite(absDetL) && absDetL > kMinDetD) {
                invAreaOrScaleD = 1.0 / (kConeLocalAreaD * absDetL);
                const double rAvg = 0.25 * (sx + sz);
                const double slantEst = std::hypot(rAvg, sy);
                areaEstD = kPiD * rAvg * slantEst + 0.25 * kPiD * sx * sz;
            }
            break;
        }
        case scene::PrimitiveType::Mesh:
            break;
        }

        const float invAreaOrScaleF = static_cast<float>(invAreaOrScaleD);
        const double flux = std::clamp(areaEstD * effectiveBaseLum, 0.0, kMaxWeightD);
        if (std::isfinite(invAreaOrScaleF) && invAreaOrScaleF > 0.0f && std::isfinite(flux) &&
            flux > 0.0) {
            table.objectOffsets[objIdx] = static_cast<int32_t>(table.emitters.size());
            table.emitters.push_back(
                EmissiveEmitter{static_cast<uint32_t>(objIdx), 0u, 0.0f, invAreaOrScaleF});
            weights.push_back(flux);
        }
    }

    const size_t count = table.emitters.size();
    if (count == 0u) {
        return table;
    }

    double totalSum = 0.0;
    for (const double w : weights) {
        totalSum += w;
    }
    if (!(totalSum > 0.0) || !std::isfinite(totalSum)) {
        table.emitters.clear();
        table.cdf.clear();
        table.objectOffsets.assign(objCount, -1);
        table.totalWeight = 0.0f;
        return table;
    }

    table.totalWeight = static_cast<float>(
        std::min<double>(totalSum, static_cast<double>(std::numeric_limits<float>::max())));
    table.cdf.assign(count + 1u, 0.0f);

    const double invTotal = 1.0 / totalSum;
    double running = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        running += weights[i];
        const float prev = table.cdf[i];
        const float c = static_cast<float>(running * invTotal);
        table.cdf[i + 1u] = std::clamp(c, prev, 1.0f);
    }
    table.cdf[count] = 1.0f;

    // Derive discrete emitter PMFs strictly from the quantized float32 CDF steps so MIS PDF
    // evaluation agrees 100% with binary search sampling on `table.cdf`.
    for (size_t i = 0u; i < count; ++i) {
        table.emitters[i].pmf = std::max(0.0f, table.cdf[i + 1u] - table.cdf[i]);
    }

    return table;
}

} // namespace

std::shared_ptr<const SceneSnapshot> SceneSnapshot::buildFromScene(const scene::Scene& scene) {
    auto snapshot = std::make_shared<SceneSnapshot>();
    snapshot->camera = scene.renderCamera();
    snapshot->camera.position =
        safeFiniteVec3(snapshot->camera.position, glm::vec3{0.0f, 0.0f, 5.0f});
    snapshot->camera.target = safeFiniteVec3(snapshot->camera.target, glm::vec3{0.0f});
    snapshot->camera.up = safeFiniteVec3(snapshot->camera.up, glm::vec3{0.0f, 1.0f, 0.0f});
    snapshot->camera.fovYDeg = safeClampFinite(snapshot->camera.fovYDeg, 1.0f, 179.0f, 45.0f);
    snapshot->camera.nearPlane = safeClampFinite(snapshot->camera.nearPlane, 1e-4f, 1e5f, 0.05f);
    snapshot->camera.farPlane = (std::isfinite(snapshot->camera.farPlane) &&
                                 snapshot->camera.farPlane > snapshot->camera.nearPlane + 1e-3f)
                                    ? snapshot->camera.farPlane
                                    : (snapshot->camera.nearPlane + 500.0f);
    snapshot->camera.orthoHalfHeight =
        safeClampFinite(snapshot->camera.orthoHalfHeight, core::kMinScale, 1e6f, 5.0f);
    snapshot->camera.orthoNear =
        std::isfinite(snapshot->camera.orthoNear) ? snapshot->camera.orthoNear : -500.0f;
    snapshot->camera.orthoFar =
        std::isfinite(snapshot->camera.orthoFar) ? snapshot->camera.orthoFar : 500.0f;
    if (snapshot->camera.orthoNear > snapshot->camera.orthoFar) {
        std::swap(snapshot->camera.orthoNear, snapshot->camera.orthoFar);
    }
    if (snapshot->camera.orthoFar - snapshot->camera.orthoNear < 1e-3f) {
        snapshot->camera.orthoFar = snapshot->camera.orthoNear + 1000.0f;
    }

    std::unordered_map<uint64_t, int32_t> meshIndexMap;
    std::unordered_map<uint64_t, int32_t> texIndexMap;

    auto registerTexture = [&](core::TextureId id) -> int32_t {
        if (!id.valid()) {
            return -1;
        }
        if (const auto it = texIndexMap.find(id.value); it != texIndexMap.end()) {
            return it->second;
        }
        const auto tex = scene.findTexture(id);
        if (!tex || !tex->valid()) {
            texIndexMap.emplace(id.value, -1);
            return -1;
        }
        const int32_t idx = static_cast<int32_t>(snapshot->textures.size());
        snapshot->textures.push_back(tex);
        texIndexMap.emplace(id.value, idx);
        return idx;
    };

    auto registerMesh = [&](core::MeshId id) -> int32_t {
        if (!id.valid()) {
            return -1;
        }
        if (const auto it = meshIndexMap.find(id.value); it != meshIndexMap.end()) {
            return it->second;
        }
        const auto mesh = scene.findMesh(id);
        if (!mesh || mesh->empty()) {
            meshIndexMap.emplace(id.value, -1);
            return -1;
        }
        const int32_t idx = static_cast<int32_t>(snapshot->meshes.size());
        snapshot->meshes.push_back(mesh);
        meshIndexMap.emplace(id.value, idx);
        return idx;
    };

    const auto& sceneObjects = scene.objects();
    snapshot->objects.reserve(sceneObjects.size());
    snapshot->objectIds.reserve(sceneObjects.size());
    snapshot->worldAabbs.reserve(sceneObjects.size());
    for (const scene::SceneObject& obj : sceneObjects) {
        if (!obj.visible) {
            continue;
        }

        int32_t meshIndex = -1;
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            meshIndex = registerMesh(obj.meshId);
            if (meshIndex < 0) {
                continue;
            }
        }

        CompiledObject compiled;
        compiled.sourceObjectId = obj.id;
        compiled.sourceObjectName = obj.name;
        compiled.primitive = obj.primitive;
        compiled.meshIndex = meshIndex;
        compiled.modelMatrix = obj.transform.modelMatrix();
        compiled.invModelMatrix = obj.transform.invModelMatrix();
        compiled.invLinear = glm::mat3{compiled.invModelMatrix};
        compiled.invTranslation = glm::vec3{compiled.invModelMatrix[3]};
        compiled.normalMatrix = obj.transform.normalMatrix();
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            compiled.worldAabb = computeWorldAabbFromLocal(
                snapshot->meshes[static_cast<size_t>(meshIndex)]->localBounds,
                compiled.modelMatrix);
        } else {
            compiled.worldAabb = computeWorldAabb(obj.primitive, compiled.modelMatrix);
        }

        scene::Material mat = scene.resolveMaterial(obj.materialId);
        mat.albedo = safeNonNegVec3(mat.albedo, glm::vec3{0.78f, 0.78f, 0.80f});
        mat.specular = safeNonNegVec3(mat.specular, glm::vec3{0.35f});
        mat.emission = safeNonNegVec3(mat.emission, glm::vec3{0.0f});
        mat.emissiveStrength = safeNonNegFinite(mat.emissiveStrength, 1.0f);
        mat.shininess = safeClampFinite(mat.shininess, 2.0f, 512.0f, 32.0f);
        mat.reflectivity = safeClampFinite(mat.reflectivity, 0.0f, 1.0f, 0.0f);
        mat.transmission = safeClampFinite(mat.transmission, 0.0f, 1.0f, 0.0f);
        mat.metallic = safeClampFinite(mat.metallic, 0.0f, 1.0f, 0.0f);
        mat.roughness = safeClampFinite(mat.roughness, 0.0f, 1.0f, 0.5f);
        mat.ior = safeClampFinite(mat.ior, 1.0001f, 5.0f, 1.5f);
        mat.anisotropy = safeClampFinite(mat.anisotropy, 0.0f, 1.0f, 0.0f);
        mat.anisotropyRotationDeg =
            std::isfinite(mat.anisotropyRotationDeg) ? mat.anisotropyRotationDeg : 0.0f;
        mat.clearcoat = safeClampFinite(mat.clearcoat, 0.0f, 1.0f, 0.0f);
        mat.clearcoatRoughness = safeClampFinite(mat.clearcoatRoughness, 0.01f, 1.0f, 0.05f);
        mat.volumeAttenuationColor = glm::vec3{
            safeClampFinite(mat.volumeAttenuationColor.r, 1e-4f, 1.0f, 1.0f),
            safeClampFinite(mat.volumeAttenuationColor.g, 1e-4f, 1.0f, 1.0f),
            safeClampFinite(mat.volumeAttenuationColor.b, 1e-4f, 1.0f, 1.0f),
        };
        mat.volumeAttenuationDistance = safeNonNegFinite(mat.volumeAttenuationDistance, 0.0f);
        mat.alphaCutoff = safeClampFinite(mat.alphaCutoff, 0.0f, 1.0f, 0.5f);
        mat.opacity = safeClampFinite(mat.opacity, 0.0f, 1.0f, 1.0f);
        if (mat.alphaMode != scene::AlphaMode::Opaque && mat.alphaMode != scene::AlphaMode::Mask &&
            mat.alphaMode != scene::AlphaMode::Blend) {
            mat.alphaMode = scene::AlphaMode::Opaque;
        }
        mat.sheenColor = glm::vec3{
            safeClampFinite(mat.sheenColor.r, 0.0f, 1.0f, 0.0f),
            safeClampFinite(mat.sheenColor.g, 0.0f, 1.0f, 0.0f),
            safeClampFinite(mat.sheenColor.b, 0.0f, 1.0f, 0.0f),
        };
        mat.sheenRoughness = safeClampFinite(mat.sheenRoughness, 0.01f, 1.0f, 0.5f);
        mat.iridescence = safeClampFinite(mat.iridescence, 0.0f, 1.0f, 0.0f);
        mat.iridescenceIor = safeClampFinite(mat.iridescenceIor, 1.0f, 3.0f, 1.3f);
        mat.iridescenceThicknessMin =
            safeClampFinite(mat.iridescenceThicknessMin, 0.0f, 2000.0f, 100.0f);
        mat.iridescenceThicknessMax =
            safeClampFinite(mat.iridescenceThicknessMax, 0.0f, 2000.0f, 400.0f);
        mat.dispersion = safeClampFinite(mat.dispersion, 0.0f, 5.0f, 0.0f);
        mat.mediumPriority = std::clamp(mat.mediumPriority, -100, 100);
        mat.subsurfaceWeight = safeClampFinite(mat.subsurfaceWeight, 0.0f, 1.0f, 0.0f);
        mat.subsurfaceRadius = glm::vec3{
            safeClampFinite(mat.subsurfaceRadius.r, 0.001f, 100.0f, 1.0f),
            safeClampFinite(mat.subsurfaceRadius.g, 0.001f, 100.0f, 0.2f),
            safeClampFinite(mat.subsurfaceRadius.b, 0.001f, 100.0f, 0.1f),
        };
        mat.subsurfaceAnisotropy = safeClampFinite(mat.subsurfaceAnisotropy, -0.9f, 0.9f, 0.0f);
        mat.normalStrength = safeClampFinite(mat.normalStrength, 0.0f, 4.0f, 1.0f);
        const float roundedShininess = std::round(mat.shininess);
        compiled.intShininess = (std::abs(mat.shininess - roundedShininess) < 1e-5f)
                                    ? static_cast<uint16_t>(roundedShininess)
                                    : 0u;
        compiled.albedoTexIndex = registerTexture(mat.albedoTextureId);
        compiled.normalTexIndex = registerTexture(mat.normalTextureId);
        compiled.metallicRoughnessTexIndex = registerTexture(mat.metallicRoughnessTextureId);
        compiled.emissiveTexIndex = registerTexture(mat.emissiveTextureId);
        compiled.sheenColorTexIndex = registerTexture(mat.sheenColorTextureId);
        compiled.sheenRoughnessTexIndex = registerTexture(mat.sheenRoughnessTextureId);
        compiled.iridescenceTexIndex = registerTexture(mat.iridescenceTextureId);
        compiled.iridescenceThicknessTexIndex = registerTexture(mat.iridescenceThicknessTextureId);
        compiled.material = std::move(mat);

        if (compiled.material.transmission > 1e-4f) {
            snapshot->hasTransmissiveObjects = true;
        }
        if (compiled.material.alphaMode != scene::AlphaMode::Opaque) {
            snapshot->hasAlphaObjects = true;
        }
        snapshot->worldAabbs.push_back(compiled.worldAabb);
        snapshot->objectIds.push_back(obj.id);
        snapshot->objects.push_back(std::move(compiled));
    }

    snapshot->environmentTexIndex = registerTexture(scene.renderSettings().environmentTextureId);
    if (snapshot->environmentTexIndex >= 0 &&
        static_cast<size_t>(snapshot->environmentTexIndex) < snapshot->textures.size()) {
        const auto& envTex = snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)];
        if (envTex && envTex->valid()) {
            snapshot->hdriImportance = buildHdriImportanceTable(*envTex);
        }
    }

    snapshot->emissiveTable = buildEmissiveTable(*snapshot);

    // Pack world AABBs into 4-wide SoA blocks (empty trailing lanes stay finite 0.0f and are
    // masked out by `validMask`) so small scenes (< kMinObjectsForBvh) test 4 boxes/SIMD pass.
    const size_t objCount = snapshot->worldAabbs.size();
    const size_t blockCount = (objCount + 3u) / 4u;
    snapshot->aabb4s.resize(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        core::simd::Aabb4Block& blk = snapshot->aabb4s[b];
        blk.validMask = 0u;
        for (size_t lane = 0; lane < 4u; ++lane) {
            const size_t idx = b * 4u + lane;
            if (idx < objCount) {
                const core::Aabb& box = snapshot->worldAabbs[idx];
                blk.minX[lane] = box.min.x;
                blk.maxX[lane] = box.max.x;
                blk.minY[lane] = box.min.y;
                blk.maxY[lane] = box.max.y;
                blk.minZ[lane] = box.min.z;
                blk.maxZ[lane] = box.max.z;
                blk.validMask |= (1u << lane);
            } else {
                blk.minX[lane] = 0.0f;
                blk.maxX[lane] = 0.0f;
                blk.minY[lane] = 0.0f;
                blk.maxY[lane] = 0.0f;
                blk.minZ[lane] = 0.0f;
                blk.maxZ[lane] = 0.0f;
            }
        }
    }

    // Object-level analytic primitives are much heavier than ray-box tests: single-object leaves
    // ensure every BVH leaf box IS that exact object's tight AABB (zero wasted sibling transforms).
    // Collapse the SAH BVH2 into a 4-wide SIMD BVH4 to halve tree depth and test 4 children/step.
    scene::BvhBuildOptions bvhOpts{};
    bvhOpts.maxLeafPrimitives = 1;
    bvhOpts.intersectionCost = 6.0f;
    snapshot->bvh.build(snapshot->worldAabbs, bvhOpts);
    snapshot->bvh4.buildFromBvh2(snapshot->bvh);

    const auto& sceneLights = scene.lights();
    snapshot->lights.reserve(sceneLights.size());
    snapshot->compiledLights.reserve(sceneLights.size());
    for (const scene::Light& light : sceneLights) {
        if (!light.enabled) {
            continue;
        }
        snapshot->lights.push_back(light);
        if (std::isfinite(light.intensity) && light.intensity > 0.0f) {
            CompiledLight cl{};
            cl.type = light.type;
            cl.position = safeFiniteVec3(light.transform.position, glm::vec3{0.0f});
            cl.emitNormal = safeFiniteVec3(light.worldDirection(), glm::vec3{0.0f, -1.0f, 0.0f});
            cl.dirToLight = (light.type == scene::LightType::Directional)
                                ? -cl.emitNormal
                                : glm::vec3{0.0f, 1.0f, 0.0f};
            cl.axisU = safeFiniteVec3(light.worldRight(), glm::vec3{1.0f, 0.0f, 0.0f});
            cl.axisV = safeFiniteVec3(light.worldUp(), glm::vec3{0.0f, 0.0f, 1.0f});
            cl.width = safeClampFinite(light.width, 0.01f, 1e5f, 2.0f);
            cl.height = safeClampFinite(light.height, 0.01f, 1e5f, 2.0f);
            cl.area = cl.width * cl.height;
            cl.radius = safeNonNegFinite(light.radius, 0.0f);
            const float safeAngDeg = safeClampFinite(light.angularRadiusDeg, 0.0f, 45.0f, 0.0f);
            cl.angularRadiusRad = safeAngDeg * core::kDegToRad;
            cl.doubleSided = light.doubleSided;
            cl.radiance = safeNonNegVec3(light.color) * safeNonNegFinite(light.intensity, 0.0f);
            if (light.type == scene::LightType::Area) {
                snapshot->hasAreaLights = true;
            }
            snapshot->compiledLights.push_back(cl);
        }
    }

    return snapshot;
}

} // namespace rs::render
