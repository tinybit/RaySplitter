#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rs::scene {

namespace {

constexpr float kMinAbsDet = 1e-30f;
constexpr float kBaryEps = 1e-6f;
constexpr float kBoundsCollapseEps = 1e-4f;
constexpr float kTriBoundsPad = 1e-5f;
constexpr float kZeroLenSqEps = 1e-30f;
constexpr float kTangentDetEps = 1e-8f;

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] inline glm::vec3 safeNormalize(const glm::vec3& v,
                                             const glm::vec3& fallback) noexcept {
    if (!isFiniteVec3(v)) {
        return fallback;
    }
    const float lenSq = glm::dot(v, v);
    if (lenSq > kZeroLenSqEps && std::isfinite(lenSq)) {
        return v / std::sqrt(lenSq);
    }
    // Scale-invariant fallback for tiny (< 1e-15) or huge (> 1e19) vectors.
    const float maxC = maxAbsComponent(v);
    if (maxC > 0.0f && std::isfinite(maxC)) {
        const glm::vec3 scaled = v / maxC;
        const float sLenSq = glm::dot(scaled, scaled);
        if (sLenSq > 0.0f && std::isfinite(sLenSq)) {
            return scaled / std::sqrt(sLenSq);
        }
    }
    return fallback;
}

[[nodiscard]] inline glm::vec3 safeNormalizeCross(const glm::vec3& a, const glm::vec3& b,
                                                  const glm::vec3& fallback) noexcept {
    const glm::vec3 c = glm::cross(a, b);
    const float lenSq = glm::dot(c, c);
    if (lenSq > kZeroLenSqEps && std::isfinite(lenSq)) {
        return c / std::sqrt(lenSq);
    }
    const float sa = maxAbsComponent(a);
    const float sb = maxAbsComponent(b);
    if (sa > 0.0f && sb > 0.0f && std::isfinite(sa) && std::isfinite(sb)) {
        const glm::vec3 sc = glm::cross(a / sa, b / sb);
        return safeNormalize(sc, fallback);
    }
    return fallback;
}

/// Rebases a far local ray origin onto the mesh AABB entry boundary so Möller-Trumbore stays
/// watertight across shared triangle edges even for orthographic rays starting at z = +/-5000.
struct RebasedLocalRay {
    bool hitBounds = false;
    core::Ray ray{};
    float tShift = 0.0f;
    float tMinLocal = 0.0f;
    float tMaxLocal = 0.0f;
};

[[nodiscard]] inline RebasedLocalRay rebaseLocalRayToBounds(const core::Ray& localRay,
                                                            const core::Aabb& bounds, float tMin,
                                                            float tMax) noexcept {
    RebasedLocalRay out{};
    if (!isFiniteVec3(localRay.origin) || !isFiniteVec3(localRay.dir) || !std::isfinite(tMin) ||
        std::isnan(tMax) || tMin > tMax || !bounds.valid()) {
        return out;
    }

    const Bvh::RaySlabData slab = Bvh::makeRaySlabData(localRay);
    float tEnter = 0.0f;
    if (!Bvh::intersectAabb(slab, bounds.min, bounds.max, tMin, tMax, tEnter)) {
        return out;
    }

    // Back off slightly from tEnter so triangles lying directly on the AABB boundary stay strictly
    // in front of the rebased origin despite float32 rounding.
    float tShift = 0.0f;
    if (tEnter > 0.0f && std::isfinite(tEnter)) {
        const float backoff = std::max(1e-3f, tEnter * 1e-3f);
        if (tEnter > backoff) {
            tShift = tEnter - backoff;
        }
    }

    out.hitBounds = true;
    out.tShift = tShift;
    out.ray = core::Ray{localRay.at(tShift), localRay.dir};
    out.tMinLocal = std::max(0.0f, tMin - tShift);
    out.tMaxLocal = std::isinf(tMax) ? tMax : std::max(0.0f, tMax - tShift);
    return out;
}

[[nodiscard]] inline glm::vec3 makeFallbackTangent(const glm::vec3& n) noexcept {
    const glm::vec3 ref =
        (std::abs(n.y) < 0.999f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
    return safeNormalize(glm::cross(ref, n), glm::vec3{1.0f, 0.0f, 0.0f});
}

[[nodiscard]] inline uint64_t makeEdgeKey(uint32_t a, uint32_t b) noexcept {
    const uint64_t lo = static_cast<uint64_t>(std::min(a, b));
    const uint64_t hi = static_cast<uint64_t>(std::max(a, b));
    return (lo << 32u) | hi;
}

} // namespace

void TriangleMesh::finalize() {
    const size_t vertCount = positions.size();
    if (vertCount == 0u) {
        localBounds = core::Aabb{};
        blas.clear();
        blas4.clear();
        tri4Blocks.clear();
        blas4LeafBlockStart.clear();
        blas4LeafBlockCount.clear();
        normals.clear();
        texCoords.clear();
        tangents.clear();
        indices.clear();
        hasTexCoords = false;
        hasTangents = false;
        generatedDefaultTexCoords = false;
        generatedDefaultTangents = false;
        return;
    }

    // 1. Strip incomplete trailing indices, out-of-range indices, and triangles with non-finite
    // vertices.
    std::vector<uint32_t> cleanIndices;
    cleanIndices.reserve(indices.size());
    const size_t rawTriCount = indices.size() / 3u;
    for (size_t t = 0; t < rawTriCount; ++t) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        if (i0 < vertCount && i1 < vertCount && i2 < vertCount && isFiniteVec3(positions[i0]) &&
            isFiniteVec3(positions[i1]) && isFiniteVec3(positions[i2])) {
            cleanIndices.push_back(i0);
            cleanIndices.push_back(i1);
            cleanIndices.push_back(i2);
        }
    }

    const size_t triCount = cleanIndices.size() / 3u;

    // 2. Compute tight localBounds over all referenced vertices (pad flat/collapsed axes).
    core::Aabb newBounds{};
    for (const uint32_t idx : cleanIndices) {
        newBounds.expand(positions[idx]);
    }
    if (newBounds.valid()) {
        for (int axis = 0; axis < 3; ++axis) {
            if (newBounds.max[axis] - newBounds.min[axis] < kBoundsCollapseEps) {
                newBounds.min[axis] -= kBoundsCollapseEps;
                newBounds.max[axis] += kBoundsCollapseEps;
            }
        }
    }

    // 3. Ensure smooth area-weighted vertex normals (or safely normalize supplied normals).
    std::vector<glm::vec3> newNormals;
    if (normals.size() != vertCount || normals.empty()) {
        newNormals.assign(vertCount, glm::vec3{0.0f});
        for (size_t t = 0u; t < triCount; ++t) {
            const uint32_t i0 = cleanIndices[t * 3u + 0u];
            const uint32_t i1 = cleanIndices[t * 3u + 1u];
            const uint32_t i2 = cleanIndices[t * 3u + 2u];
            const glm::vec3 faceCross =
                glm::cross(positions[i1] - positions[i0], positions[i2] - positions[i0]);
            if (isFiniteVec3(faceCross)) {
                newNormals[i0] += faceCross;
                newNormals[i1] += faceCross;
                newNormals[i2] += faceCross;
            }
        }
        for (glm::vec3& n : newNormals) {
            n = safeNormalize(n, glm::vec3{0.0f, 1.0f, 0.0f});
        }
    } else {
        newNormals = normals;
        for (glm::vec3& n : newNormals) {
            n = safeNormalize(n, glm::vec3{0.0f, 1.0f, 0.0f});
        }
    }

    // 4. Record UV presence idempotently before padding texCoords to match vertex count.
    const bool suppliedTexCoords =
        (texCoords.size() == vertCount && !texCoords.empty() && !generatedDefaultTexCoords);
    std::vector<glm::vec2> newTexCoords;
    bool newHasTexCoords = suppliedTexCoords;
    bool newGenDefaultTexCoords = !suppliedTexCoords;
    if (suppliedTexCoords) {
        newTexCoords = texCoords;
        for (glm::vec2& uv : newTexCoords) {
            if (!std::isfinite(uv.x)) {
                uv.x = 0.0f;
            }
            if (!std::isfinite(uv.y)) {
                uv.y = 0.0f;
            }
        }
    } else {
        newTexCoords.assign(vertCount, glm::vec2{0.0f, 0.0f});
    }

    // 5. Ensure Gram-Schmidt orthogonalized vertex tangents with bitangent handedness w.
    const bool suppliedTangents =
        (tangents.size() == vertCount && !tangents.empty() && !generatedDefaultTangents);
    std::vector<glm::vec4> newTangents;
    bool newHasTangents = false;
    bool newGenDefaultTangents = false;
    if (suppliedTangents) {
        newHasTangents = true;
        newTangents = tangents;
        for (size_t i = 0; i < vertCount; ++i) {
            const glm::vec3& n = newNormals[i];
            const glm::vec3 t = isFiniteVec3(glm::vec3{newTangents[i]}) ? glm::vec3{newTangents[i]}
                                                                        : glm::vec3{0.0f};
            const glm::vec3 orthoT = t - n * glm::dot(n, t);
            const float orthoLenSq = glm::dot(orthoT, orthoT);
            const float handedness =
                (std::isfinite(newTangents[i].w) && newTangents[i].w < 0.0f) ? -1.0f : 1.0f;
            if (orthoLenSq > 1e-16f && std::isfinite(orthoLenSq)) {
                newTangents[i] = glm::vec4{orthoT / std::sqrt(orthoLenSq), handedness};
            } else {
                newTangents[i] = glm::vec4{makeFallbackTangent(n), handedness};
            }
        }
    } else if (newHasTexCoords) {
        std::vector<glm::vec3> tanAccum(vertCount, glm::vec3{0.0f});
        std::vector<glm::vec3> bitanAccum(vertCount, glm::vec3{0.0f});

        for (size_t t = 0u; t < triCount; ++t) {
            const uint32_t i0 = cleanIndices[t * 3u + 0u];
            const uint32_t i1 = cleanIndices[t * 3u + 1u];
            const uint32_t i2 = cleanIndices[t * 3u + 2u];

            const glm::vec3 e1 = positions[i1] - positions[i0];
            const glm::vec3 e2 = positions[i2] - positions[i0];
            const glm::vec2 dUv1 = newTexCoords[i1] - newTexCoords[i0];
            const glm::vec2 dUv2 = newTexCoords[i2] - newTexCoords[i0];

            const float det = dUv1.x * dUv2.y - dUv2.x * dUv1.y;
            if (std::abs(det) <= kTangentDetEps || !std::isfinite(det)) {
                continue;
            }
            const float invDet = 1.0f / det;
            const glm::vec3 triT = (e1 * dUv2.y - e2 * dUv1.y) * invDet;
            const glm::vec3 triB = (e2 * dUv1.x - e1 * dUv2.x) * invDet;
            if (!isFiniteVec3(triT) || !isFiniteVec3(triB)) {
                continue;
            }

            tanAccum[i0] += triT;
            tanAccum[i1] += triT;
            tanAccum[i2] += triT;
            bitanAccum[i0] += triB;
            bitanAccum[i1] += triB;
            bitanAccum[i2] += triB;
        }

        newTangents.resize(vertCount);
        for (size_t i = 0; i < vertCount; ++i) {
            const glm::vec3& n = newNormals[i];
            const glm::vec3& t = tanAccum[i];
            const glm::vec3& b = bitanAccum[i];
            const glm::vec3 orthoT = t - n * glm::dot(n, t);
            const float orthoLenSq = glm::dot(orthoT, orthoT);
            if (orthoLenSq > 1e-16f && std::isfinite(orthoLenSq)) {
                const glm::vec3 unitT = orthoT / std::sqrt(orthoLenSq);
                const float handedness = (glm::dot(glm::cross(n, unitT), b) < 0.0f) ? -1.0f : 1.0f;
                newTangents[i] = glm::vec4{unitT, handedness};
            } else {
                newTangents[i] = glm::vec4{makeFallbackTangent(n), 1.0f};
            }
        }
        newHasTangents = true;
    } else {
        newTangents.assign(vertCount, glm::vec4{1.0f, 0.0f, 0.0f, 1.0f});
        newHasTangents = false;
        newGenDefaultTangents = true;
    }

    // 6. Build all acceleration structures into locals before committing (strong exception safety).
    Bvh newBlas{};
    Bvh4 newBlas4{};
    std::vector<core::simd::Tri4Block> newTri4Blocks;
    std::vector<uint32_t> newLeafStart;
    std::vector<uint32_t> newLeafCount;

    if (triCount > 0u) {
        std::vector<core::Aabb> triBounds(triCount);
        for (size_t t = 0u; t < triCount; ++t) {
            const glm::vec3& v0 = positions[cleanIndices[t * 3u + 0u]];
            const glm::vec3& v1 = positions[cleanIndices[t * 3u + 1u]];
            const glm::vec3& v2 = positions[cleanIndices[t * 3u + 2u]];
            core::Aabb box{};
            box.expand(v0);
            box.expand(v1);
            box.expand(v2);
            for (int axis = 0; axis < 3; ++axis) {
                if (box.max[axis] - box.min[axis] < kTriBoundsPad) {
                    box.min[axis] -= kTriBoundsPad;
                    box.max[axis] += kTriBoundsPad;
                }
            }
            triBounds[t] = box;
        }

        const BvhBuildOptions buildOpts{
            .maxLeafPrimitives = 4u,
            .numBins = 12u,
            .traversalCost = 1.0f,
            .intersectionCost = 1.5f,
        };
        newBlas.build(triBounds, buildOpts);
        newBlas4.buildFromBvh2(newBlas);

        const auto primIndices = newBlas4.primitiveIndices();
        newLeafStart.assign(primIndices.size(), 0u);
        newLeafCount.assign(primIndices.size(), 0u);
        newTri4Blocks.reserve((primIndices.size() + 3u) / 4u + newBlas4.stats().leafCount);

        for (const Bvh4Node& node : newBlas4.nodes()) {
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                if ((node.validMask & (1u << lane)) == 0u) {
                    continue;
                }
                const uint32_t childRef = node.child[lane];
                if (childRef == Bvh4Node::kEmptySlot || (childRef & Bvh4Node::kLeafFlag) == 0u) {
                    continue;
                }

                const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                const uint32_t rawCount = static_cast<uint32_t>(node.leafCount[lane]);
                if (rawCount == 0u || begin >= primIndices.size()) {
                    continue;
                }
                const uint32_t count =
                    std::min<uint32_t>(rawCount, static_cast<uint32_t>(primIndices.size() - begin));

                const uint32_t blockStart = static_cast<uint32_t>(newTri4Blocks.size());
                const uint32_t blockCount = (count + 3u) / 4u;
                newLeafStart[begin] = blockStart;
                newLeafCount[begin] = blockCount;

                for (uint32_t offset = 0u; offset < count; offset += 4u) {
                    core::simd::Tri4Block blk{};
                    const uint32_t lanes = std::min<uint32_t>(4u, count - offset);
                    blk.validMask = (1u << lanes) - 1u;
                    for (uint32_t k = 0u; k < lanes; ++k) {
                        const uint32_t triIdx = primIndices[begin + offset + k];
                        const size_t baseIdx = static_cast<size_t>(triIdx) * 3u;
                        const glm::vec3& v0 = positions[cleanIndices[baseIdx + 0u]];
                        const glm::vec3& v1 = positions[cleanIndices[baseIdx + 1u]];
                        const glm::vec3& v2 = positions[cleanIndices[baseIdx + 2u]];
                        const glm::vec3 e1 = v1 - v0;
                        const glm::vec3 e2 = v2 - v0;

                        blk.v0x[k] = v0.x;
                        blk.v0y[k] = v0.y;
                        blk.v0z[k] = v0.z;
                        blk.e1x[k] = e1.x;
                        blk.e1y[k] = e1.y;
                        blk.e1z[k] = e1.z;
                        blk.e2x[k] = e2.x;
                        blk.e2y[k] = e2.y;
                        blk.e2z[k] = e2.z;
                        blk.triIndex[k] = triIdx;
                    }
                    newTri4Blocks.push_back(blk);
                }
            }
        }
    }

    // Commit all finalized fields together noexcept.
    indices = std::move(cleanIndices);
    normals = std::move(newNormals);
    texCoords = std::move(newTexCoords);
    tangents = std::move(newTangents);
    hasTexCoords = newHasTexCoords;
    hasTangents = newHasTangents;
    generatedDefaultTexCoords = newGenDefaultTexCoords;
    generatedDefaultTangents = newGenDefaultTangents;
    localBounds = newBounds;
    blas = std::move(newBlas);
    blas4 = std::move(newBlas4);
    tri4Blocks = std::move(newTri4Blocks);
    blas4LeafBlockStart = std::move(newLeafStart);
    blas4LeafBlockCount = std::move(newLeafCount);
}

bool TriangleMesh::intersectTriangle(const core::Ray& ray, const glm::vec3& v0, const glm::vec3& v1,
                                     const glm::vec3& v2, float tMin, float tMax, float& outT,
                                     float& outU, float& outV) noexcept {
    if (!isFiniteVec3(ray.origin) || !isFiniteVec3(ray.dir) || !std::isfinite(tMin) ||
        std::isnan(tMax) || tMin > tMax) {
        return false;
    }

    const glm::vec3 e1 = v1 - v0;
    const glm::vec3 e2 = v2 - v0;
    const float detEps =
        std::max(kMinAbsDet, (maxAbsComponent(e1) * 1e-3f) * (maxAbsComponent(e2) * 5e-4f) *
                                 maxAbsComponent(ray.dir));
    const glm::vec3 pvec = glm::cross(ray.dir, e2);
    const float det = glm::dot(e1, pvec);
    if (!std::isfinite(det) || std::abs(det) <= detEps) {
        return false;
    }

    const float invDet = 1.0f / det;
    const glm::vec3 tvec = ray.origin - v0;
    const float u = glm::dot(tvec, pvec) * invDet;
    if (!(u >= -kBaryEps && u <= 1.0f + kBaryEps)) {
        return false;
    }

    const glm::vec3 qvec = glm::cross(tvec, e1);
    const float v = glm::dot(ray.dir, qvec) * invDet;
    if (!(v >= -kBaryEps && u + v <= 1.0f + kBaryEps)) {
        return false;
    }

    const float t = glm::dot(e2, qvec) * invDet;
    if (!std::isfinite(t) || t < tMin || t > tMax) {
        return false;
    }

    outT = t;
    outU = u;
    outV = v;
    return true;
}

MeshHit TriangleMesh::intersectLocalClosest(const core::Ray& localRay, float tMin,
                                            float tMax) const noexcept {
    if (empty() || blas4.empty() || tMin > tMax) {
        return {};
    }

    const RebasedLocalRay rebased = rebaseLocalRayToBounds(localRay, localBounds, tMin, tMax);
    if (!rebased.hitBounds) {
        return {};
    }

    bool found = false;
    float bestTLocal = rebased.tMaxLocal;
    uint32_t bestTri = 0u;
    float bestU = 0.0f;
    float bestV = 0.0f;

    blas4.traverseClosestLeafRange(
        rebased.ray, rebased.tMinLocal, bestTLocal,
        [&](uint32_t begin, uint32_t /*count*/, float& currentBestT) noexcept {
            if (begin >= blas4LeafBlockStart.size()) {
                return;
            }
            const uint32_t blkStart = blas4LeafBlockStart[begin];
            const uint32_t blkEnd = blkStart + blas4LeafBlockCount[begin];
            alignas(16) float hitT[4]{};
            alignas(16) float hitU[4]{};
            alignas(16) float hitV[4]{};

            for (uint32_t b = blkStart; b < blkEnd; ++b) {
                const core::simd::Tri4Block& blk = tri4Blocks[b];
                uint32_t mask = core::simd::intersect4Triangles(rebased.ray.origin, rebased.ray.dir,
                                                                blk, rebased.tMinLocal,
                                                                currentBestT, hitT, hitU, hitV);
                while (mask != 0u) {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(mask));
                    mask &= (mask - 1u);
                    const float t = hitT[lane];
                    if (found ? (t < currentBestT) : (t <= currentBestT)) {
                        found = true;
                        currentBestT = t;
                        bestTri = blk.triIndex[lane];
                        bestU = hitU[lane];
                        bestV = hitV[lane];
                    }
                }
            }
        });

    if (!found) {
        return {};
    }

    const float bestT = rebased.tShift + bestTLocal;
    if (!std::isfinite(bestT) || bestT < tMin || bestT > tMax) {
        return {};
    }

    const size_t baseIdx = static_cast<size_t>(bestTri) * 3u;
    const uint32_t i0 = indices[baseIdx + 0u];
    const uint32_t i1 = indices[baseIdx + 1u];
    const uint32_t i2 = indices[baseIdx + 2u];

    const float u = std::clamp(bestU, 0.0f, 1.0f);
    const float v = std::clamp(bestV, 0.0f, 1.0f - u);
    const float w = 1.0f - u - v;

    const glm::vec3& p0 = positions[i0];
    const glm::vec3& p1 = positions[i1];
    const glm::vec3& p2 = positions[i2];

    glm::vec3 geomN = safeNormalizeCross(p1 - p0, p2 - p0, glm::vec3{0.0f, 1.0f, 0.0f});
    const bool frontFace = glm::dot(localRay.dir, geomN) < 0.0f;
    if (!frontFace) {
        geomN = -geomN;
    }

    glm::vec3 shadeN = geomN;
    if (normals.size() == positions.size()) {
        const glm::vec3 interpN = normals[i0] * w + normals[i1] * u + normals[i2] * v;
        shadeN = safeNormalize(interpN, geomN);
        if (!frontFace) {
            shadeN = -shadeN;
        }
        // Keep shading normal in the same hemisphere as geomN first, then bend (never negate!)
        // toward the incoming view vector at grazing silhouettes to prevent inverted rim speckles.
        if (glm::dot(shadeN, geomN) < 0.0f) {
            shadeN = geomN;
        }
        const glm::vec3 viewDir = safeNormalize(-localRay.dir, geomN);
        const float nDotV = glm::dot(shadeN, viewDir);
        if (nDotV < 1e-4f) {
            const glm::vec3 bent = safeNormalize(shadeN + (1e-3f - nDotV) * viewDir, geomN);
            shadeN = (glm::dot(bent, geomN) > 0.0f) ? bent : geomN;
        }
    }

    glm::vec2 texCoord{0.0f, 0.0f};
    if (texCoords.size() == positions.size()) {
        texCoord = texCoords[i0] * w + texCoords[i1] * u + texCoords[i2] * v;
    }

    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    if (tangents.size() == positions.size()) {
        const glm::vec3 interpT =
            glm::vec3{tangents[i0]} * w + glm::vec3{tangents[i1]} * u + glm::vec3{tangents[i2]} * v;
        const glm::vec3 orthoT = interpT - shadeN * glm::dot(shadeN, interpT);
        const float orthoLenSq = glm::dot(orthoT, orthoT);
        const float handedness =
            ((tangents[i0].w * w + tangents[i1].w * u + tangents[i2].w * v) < 0.0f) ? -1.0f : 1.0f;
        if (orthoLenSq > 1e-16f && std::isfinite(orthoLenSq)) {
            tangent = glm::vec4{orthoT / std::sqrt(orthoLenSq), handedness};
        } else {
            tangent = glm::vec4{makeFallbackTangent(shadeN), handedness};
        }
    }

    MeshHit hit{};
    hit.hit = true;
    hit.t = bestT;
    hit.triangleIndex = bestTri;
    hit.u = u;
    hit.v = v;
    hit.shadingNormal = shadeN;
    hit.geometricNormal = geomN;
    hit.texCoord = texCoord;
    hit.tangent = tangent;
    hit.frontFace = frontFace;
    return hit;
}

bool TriangleMesh::intersectLocalAnyHit(const core::Ray& localRay, float tMin,
                                        float tMax) const noexcept {
    if (empty() || blas4.empty() || tMin > tMax) {
        return false;
    }

    const RebasedLocalRay rebased = rebaseLocalRayToBounds(localRay, localBounds, tMin, tMax);
    if (!rebased.hitBounds) {
        return false;
    }

    return blas4.traverseAnyHitLeafRange(
        rebased.ray, rebased.tMinLocal, rebased.tMaxLocal,
        [&](uint32_t begin, uint32_t /*count*/) noexcept -> bool {
            if (begin >= blas4LeafBlockStart.size()) {
                return false;
            }
            const uint32_t blkStart = blas4LeafBlockStart[begin];
            const uint32_t blkEnd = blkStart + blas4LeafBlockCount[begin];
            alignas(16) float hitT[4]{};
            alignas(16) float hitU[4]{};
            alignas(16) float hitV[4]{};

            for (uint32_t b = blkStart; b < blkEnd; ++b) {
                const uint32_t mask = core::simd::intersect4Triangles(
                    rebased.ray.origin, rebased.ray.dir, tri4Blocks[b], rebased.tMinLocal,
                    rebased.tMaxLocal, hitT, hitU, hitV);
                if (mask != 0u) {
                    return true;
                }
            }
            return false;
        });
}

bool TriangleMesh::intersectLocalShadow(const core::Ray& localRay, float tMin, float tMax,
                                        float& outT, bool& outFrontFace) const noexcept {
    if (empty() || blas4.empty() || tMin > tMax) {
        return false;
    }

    const RebasedLocalRay rebased = rebaseLocalRayToBounds(localRay, localBounds, tMin, tMax);
    if (!rebased.hitBounds) {
        return false;
    }

    bool found = false;
    float bestTLocal = rebased.tMaxLocal;
    uint32_t bestTri = 0u;

    blas4.traverseClosestLeafRange(
        rebased.ray, rebased.tMinLocal, bestTLocal,
        [&](uint32_t begin, uint32_t /*count*/, float& currentBestT) noexcept {
            if (begin >= blas4LeafBlockStart.size()) {
                return;
            }
            const uint32_t blkStart = blas4LeafBlockStart[begin];
            const uint32_t blkEnd = blkStart + blas4LeafBlockCount[begin];
            alignas(16) float hitT[4]{};
            alignas(16) float hitU[4]{};
            alignas(16) float hitV[4]{};

            for (uint32_t b = blkStart; b < blkEnd; ++b) {
                const core::simd::Tri4Block& blk = tri4Blocks[b];
                uint32_t mask = core::simd::intersect4Triangles(rebased.ray.origin, rebased.ray.dir,
                                                                blk, rebased.tMinLocal,
                                                                currentBestT, hitT, hitU, hitV);
                while (mask != 0u) {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(mask));
                    mask &= (mask - 1u);
                    const float t = hitT[lane];
                    if (found ? (t < currentBestT) : (t <= currentBestT)) {
                        found = true;
                        currentBestT = t;
                        bestTri = blk.triIndex[lane];
                    }
                }
            }
        });

    if (!found) {
        return false;
    }

    const float bestT = rebased.tShift + bestTLocal;
    if (!std::isfinite(bestT) || bestT < tMin || bestT > tMax) {
        return false;
    }

    const size_t baseIdx = static_cast<size_t>(bestTri) * 3u;
    const uint32_t i0 = indices[baseIdx + 0u];
    const uint32_t i1 = indices[baseIdx + 1u];
    const uint32_t i2 = indices[baseIdx + 2u];
    const glm::vec3 geomN = safeNormalizeCross(
        positions[i1] - positions[i0], positions[i2] - positions[i0], glm::vec3{0.0f, 1.0f, 0.0f});

    outT = bestT;
    outFrontFace = glm::dot(localRay.dir, geomN) < 0.0f;
    return true;
}

TriangleMesh TriangleMesh::makeUnitCube() {
    TriangleMesh mesh;
    mesh.name = "Unit Cube";

    constexpr float kH = 0.5f;
    struct FaceSpec {
        glm::vec3 normal;
        std::array<glm::vec3, 4> corners;
    };

    // 6 faces in outward CCW winding, spanning [-0.5, +0.5]^3.
    const std::array<FaceSpec, 6> faces = {{
        // +Z
        {glm::vec3{0.0f, 0.0f, 1.0f},
         {{{-kH, -kH, kH}, {kH, -kH, kH}, {kH, kH, kH}, {-kH, kH, kH}}}},
        // -Z
        {glm::vec3{0.0f, 0.0f, -1.0f},
         {{{kH, -kH, -kH}, {-kH, -kH, -kH}, {-kH, kH, -kH}, {kH, kH, -kH}}}},
        // +X
        {glm::vec3{1.0f, 0.0f, 0.0f},
         {{{kH, -kH, kH}, {kH, -kH, -kH}, {kH, kH, -kH}, {kH, kH, kH}}}},
        // -X
        {glm::vec3{-1.0f, 0.0f, 0.0f},
         {{{-kH, -kH, -kH}, {-kH, -kH, kH}, {-kH, kH, kH}, {-kH, kH, -kH}}}},
        // +Y
        {glm::vec3{0.0f, 1.0f, 0.0f},
         {{{-kH, kH, kH}, {kH, kH, kH}, {kH, kH, -kH}, {-kH, kH, -kH}}}},
        // -Y
        {glm::vec3{0.0f, -1.0f, 0.0f},
         {{{-kH, -kH, -kH}, {kH, -kH, -kH}, {kH, -kH, kH}, {-kH, -kH, kH}}}},
    }};

    constexpr std::array<glm::vec2, 4> kQuadUvs = {{
        {0.0f, 1.0f},
        {1.0f, 1.0f},
        {1.0f, 0.0f},
        {0.0f, 0.0f},
    }};

    mesh.positions.reserve(24u);
    mesh.normals.reserve(24u);
    mesh.texCoords.reserve(24u);
    mesh.indices.reserve(36u);

    for (const FaceSpec& face : faces) {
        const uint32_t base = static_cast<uint32_t>(mesh.positions.size());
        for (size_t i = 0; i < 4u; ++i) {
            mesh.positions.push_back(face.corners[i]);
            mesh.normals.push_back(face.normal);
            mesh.texCoords.push_back(kQuadUvs[i]);
        }
        mesh.indices.push_back(base + 0u);
        mesh.indices.push_back(base + 1u);
        mesh.indices.push_back(base + 2u);
        mesh.indices.push_back(base + 0u);
        mesh.indices.push_back(base + 2u);
        mesh.indices.push_back(base + 3u);
    }

    mesh.finalize();
    return mesh;
}

TriangleMesh TriangleMesh::makeIcosphere(uint32_t subdivisions) {
    const uint32_t clampedSubdiv = std::clamp(subdivisions, 0u, 5u);

    const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<glm::vec3> unitVerts = {
        glm::normalize(glm::vec3{-1.0f, phi, 0.0f}),  glm::normalize(glm::vec3{1.0f, phi, 0.0f}),
        glm::normalize(glm::vec3{-1.0f, -phi, 0.0f}), glm::normalize(glm::vec3{1.0f, -phi, 0.0f}),

        glm::normalize(glm::vec3{0.0f, -1.0f, phi}),  glm::normalize(glm::vec3{0.0f, 1.0f, phi}),
        glm::normalize(glm::vec3{0.0f, -1.0f, -phi}), glm::normalize(glm::vec3{0.0f, 1.0f, -phi}),

        glm::normalize(glm::vec3{phi, 0.0f, -1.0f}),  glm::normalize(glm::vec3{phi, 0.0f, 1.0f}),
        glm::normalize(glm::vec3{-phi, 0.0f, -1.0f}), glm::normalize(glm::vec3{-phi, 0.0f, 1.0f}),
    };

    std::vector<uint32_t> tris = {
        0u, 11u, 5u,  0u, 5u,  1u, 0u, 1u, 7u, 0u, 7u,  10u, 0u, 10u, 11u, 1u, 5u, 9u, 5u, 11u,
        4u, 11u, 10u, 2u, 10u, 7u, 6u, 7u, 1u, 8u, 3u,  9u,  4u, 3u,  4u,  2u, 3u, 2u, 6u, 3u,
        6u, 8u,  3u,  8u, 9u,  4u, 9u, 5u, 2u, 4u, 11u, 6u,  2u, 10u, 8u,  6u, 7u, 9u, 8u, 1u,
    };

    for (uint32_t s = 0u; s < clampedSubdiv; ++s) {
        std::unordered_map<uint64_t, uint32_t> midpointCache;
        midpointCache.reserve(tris.size());

        auto getMidpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint64_t key = makeEdgeKey(a, b);
            const auto it = midpointCache.find(key);
            if (it != midpointCache.end()) {
                return it->second;
            }
            const uint32_t idx = static_cast<uint32_t>(unitVerts.size());
            unitVerts.push_back(glm::normalize((unitVerts[a] + unitVerts[b]) * 0.5f));
            midpointCache.emplace(key, idx);
            return idx;
        };

        std::vector<uint32_t> nextTris;
        nextTris.reserve(tris.size() * 4u);
        for (size_t i = 0; i < tris.size(); i += 3u) {
            const uint32_t i0 = tris[i + 0u];
            const uint32_t i1 = tris[i + 1u];
            const uint32_t i2 = tris[i + 2u];

            const uint32_t m01 = getMidpoint(i0, i1);
            const uint32_t m12 = getMidpoint(i1, i2);
            const uint32_t m20 = getMidpoint(i2, i0);

            nextTris.push_back(i0);
            nextTris.push_back(m01);
            nextTris.push_back(m20);

            nextTris.push_back(i1);
            nextTris.push_back(m12);
            nextTris.push_back(m01);

            nextTris.push_back(i2);
            nextTris.push_back(m20);
            nextTris.push_back(m12);

            nextTris.push_back(m01);
            nextTris.push_back(m12);
            nextTris.push_back(m20);
        }
        tris = std::move(nextTris);
    }

    TriangleMesh mesh;
    mesh.name = "Icosphere";
    mesh.positions.reserve(unitVerts.size());
    mesh.normals.reserve(unitVerts.size());
    mesh.texCoords.reserve(unitVerts.size());

    constexpr float kRadius = 0.5f;
    constexpr float kInvTwoPi = 1.0f / core::kTwoPi;
    constexpr float kInvPi = 1.0f / core::kPi;

    for (const glm::vec3& n : unitVerts) {
        mesh.positions.push_back(n * kRadius);
        mesh.normals.push_back(n);
        const float u = std::atan2(n.z, n.x) * kInvTwoPi + 0.5f;
        const float v = std::acos(std::clamp(n.y, -1.0f, 1.0f)) * kInvPi;
        mesh.texCoords.emplace_back(u, v);
    }

    // Split triangles crossing the -X longitude UV seam (delta u > 0.5) by duplicating vertices
    // with u + 1.0 (and centering any exact-pole vertex UV between its two edge neighbors) so
    // equirectangular/2D textures never smear backwards across the meridian or poles.
    std::unordered_map<uint32_t, uint32_t> seamDupMap;
    auto duplicateSeamVertex = [&](uint32_t origIdx) -> uint32_t {
        const auto it = seamDupMap.find(origIdx);
        if (it != seamDupMap.end()) {
            return it->second;
        }
        const uint32_t dupIdx = static_cast<uint32_t>(mesh.positions.size());
        mesh.positions.push_back(mesh.positions[origIdx]);
        mesh.normals.push_back(mesh.normals[origIdx]);
        glm::vec2 uv = mesh.texCoords[origIdx];
        uv.x += 1.0f;
        mesh.texCoords.push_back(uv);
        seamDupMap.emplace(origIdx, dupIdx);
        return dupIdx;
    };

    auto duplicateWithCustomU = [&](uint32_t origIdx, float customU) -> uint32_t {
        const uint32_t dupIdx = static_cast<uint32_t>(mesh.positions.size());
        mesh.positions.push_back(mesh.positions[origIdx]);
        mesh.normals.push_back(mesh.normals[origIdx]);
        mesh.texCoords.emplace_back(customU, mesh.texCoords[origIdx].y);
        return dupIdx;
    };

    for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
        std::array<uint32_t*, 3> idxPtrs = {&tris[i + 0u], &tris[i + 1u], &tris[i + 2u]};
        // Check if any vertex sits on an exact pole (|n.y| ~ 1) or if vertices cross the U seam.
        int poleCorner = -1;
        for (int c = 0; c < 3; ++c) {
            if (std::abs(mesh.normals[*idxPtrs[static_cast<size_t>(c)]].y) > 0.9999f) {
                poleCorner = c;
            }
        }
        if (poleCorner >= 0) {
            const size_t a = static_cast<size_t>((poleCorner + 1) % 3);
            const size_t b = static_cast<size_t>((poleCorner + 2) % 3);
            float ua = mesh.texCoords[*idxPtrs[a]].x;
            float ub = mesh.texCoords[*idxPtrs[b]].x;
            if (std::abs(ua - ub) > 0.5f) {
                if (ua < ub) {
                    *idxPtrs[a] = duplicateSeamVertex(*idxPtrs[a]);
                    ua += 1.0f;
                } else {
                    *idxPtrs[b] = duplicateSeamVertex(*idxPtrs[b]);
                    ub += 1.0f;
                }
            }
            *idxPtrs[static_cast<size_t>(poleCorner)] =
                duplicateWithCustomU(*idxPtrs[static_cast<size_t>(poleCorner)], 0.5f * (ua + ub));
            continue;
        }

        const float u0 = mesh.texCoords[*idxPtrs[0]].x;
        const float u1 = mesh.texCoords[*idxPtrs[1]].x;
        const float u2 = mesh.texCoords[*idxPtrs[2]].x;
        if (std::max({u0, u1, u2}) - std::min({u0, u1, u2}) > 0.5f) {
            // Shift low-U vertices only when wrapping actually reduces U span (true meridian
            // cross).
            const auto spanOf = [](float a, float b, float c) noexcept {
                return std::max({a, b, c}) - std::min({a, b, c});
            };
            const float origSpan = spanOf(u0, u1, u2);
            // Try wrapping the smallest 1 or 2 vertices by +1.0 and choose the smallest U span.
            const float w0 = (u0 < 0.5f) ? (u0 + 1.0f) : u0;
            const float w1 = (u1 < 0.5f) ? (u1 + 1.0f) : u1;
            const float w2 = (u2 < 0.5f) ? (u2 + 1.0f) : u2;
            const float wrapHalfSpan = spanOf(w0, w1, w2);

            // Also consider wrapping only vertices < 0.35 (near-pole triangles spanning > 180 deg).
            const float q0 = (u0 < 0.35f) ? (u0 + 1.0f) : u0;
            const float q1 = (u1 < 0.35f) ? (u1 + 1.0f) : u1;
            const float q2 = (u2 < 0.35f) ? (u2 + 1.0f) : u2;
            const float wrapLowSpan = spanOf(q0, q1, q2);

            if (wrapLowSpan < wrapHalfSpan && wrapLowSpan < origSpan) {
                if (u0 < 0.35f) {
                    *idxPtrs[0] = duplicateSeamVertex(*idxPtrs[0]);
                }
                if (u1 < 0.35f) {
                    *idxPtrs[1] = duplicateSeamVertex(*idxPtrs[1]);
                }
                if (u2 < 0.35f) {
                    *idxPtrs[2] = duplicateSeamVertex(*idxPtrs[2]);
                }
            } else if (wrapHalfSpan < origSpan) {
                if (u0 < 0.5f) {
                    *idxPtrs[0] = duplicateSeamVertex(*idxPtrs[0]);
                }
                if (u1 < 0.5f) {
                    *idxPtrs[1] = duplicateSeamVertex(*idxPtrs[1]);
                }
                if (u2 < 0.5f) {
                    *idxPtrs[2] = duplicateSeamVertex(*idxPtrs[2]);
                }
            }
        }
    }

    mesh.indices = std::move(tris);
    mesh.finalize();
    return mesh;
}

} // namespace rs::scene
