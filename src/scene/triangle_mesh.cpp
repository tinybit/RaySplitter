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

constexpr float kDetEps = 1e-10f;
constexpr float kBaryEps = 1e-6f;
constexpr float kBoundsCollapseEps = 1e-4f;
constexpr float kTriBoundsPad = 1e-5f;
constexpr float kZeroLenSqEps = 1e-20f;
constexpr float kTangentDetEps = 1e-8f;

[[nodiscard]] inline glm::vec3 safeNormalize(const glm::vec3& v,
                                             const glm::vec3& fallback) noexcept {
    const float lenSq = glm::dot(v, v);
    if (lenSq > kZeroLenSqEps && std::isfinite(lenSq)) {
        return v / std::sqrt(lenSq);
    }
    return fallback;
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
    localBounds = core::Aabb{};
    blas.clear();
    blas4.clear();
    tri4Blocks.clear();
    blas4LeafBlockStart.clear();
    blas4LeafBlockCount.clear();

    const size_t vertCount = positions.size();
    if (vertCount == 0u) {
        normals.clear();
        texCoords.clear();
        tangents.clear();
        indices.clear();
        hasTexCoords = false;
        hasTangents = false;
        return;
    }

    // 1. Strip incomplete trailing indices and any triangle with out-of-range vertex indices.
    {
        std::vector<uint32_t> cleanIndices;
        cleanIndices.reserve(indices.size());
        const size_t rawTriCount = indices.size() / 3u;
        for (size_t t = 0; t < rawTriCount; ++t) {
            const uint32_t i0 = indices[t * 3u + 0u];
            const uint32_t i1 = indices[t * 3u + 1u];
            const uint32_t i2 = indices[t * 3u + 2u];
            if (i0 < vertCount && i1 < vertCount && i2 < vertCount) {
                cleanIndices.push_back(i0);
                cleanIndices.push_back(i1);
                cleanIndices.push_back(i2);
            }
        }
        indices = std::move(cleanIndices);
    }

    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);

    // 2. Compute tight localBounds over all referenced vertices (pad flat/collapsed axes).
    for (const uint32_t idx : indices) {
        localBounds.expand(positions[idx]);
    }
    if (localBounds.valid()) {
        for (int axis = 0; axis < 3; ++axis) {
            if (localBounds.max[axis] - localBounds.min[axis] < kBoundsCollapseEps) {
                localBounds.min[axis] -= kBoundsCollapseEps;
                localBounds.max[axis] += kBoundsCollapseEps;
            }
        }
    }

    // 3. Ensure smooth area-weighted vertex normals (or safely normalize supplied normals).
    if (normals.size() != vertCount || normals.empty()) {
        normals.assign(vertCount, glm::vec3{0.0f});
        for (uint32_t t = 0u; t < triCount; ++t) {
            const uint32_t i0 = indices[t * 3u + 0u];
            const uint32_t i1 = indices[t * 3u + 1u];
            const uint32_t i2 = indices[t * 3u + 2u];
            const glm::vec3 faceCross =
                glm::cross(positions[i1] - positions[i0], positions[i2] - positions[i0]);
            normals[i0] += faceCross;
            normals[i1] += faceCross;
            normals[i2] += faceCross;
        }
        for (glm::vec3& n : normals) {
            n = safeNormalize(n, glm::vec3{0.0f, 1.0f, 0.0f});
        }
    } else {
        for (glm::vec3& n : normals) {
            n = safeNormalize(n, glm::vec3{0.0f, 1.0f, 0.0f});
        }
    }

    // 4. Record UV presence before padding texCoords to match vertex count.
    hasTexCoords = (texCoords.size() == vertCount && !texCoords.empty());
    if (!hasTexCoords) {
        texCoords.assign(vertCount, glm::vec2{0.0f, 0.0f});
    }

    // 5. Ensure Gram-Schmidt orthogonalized vertex tangents with bitangent handedness w.
    if (tangents.size() == vertCount && !tangents.empty()) {
        hasTangents = true;
        for (size_t i = 0; i < vertCount; ++i) {
            const glm::vec3& n = normals[i];
            const glm::vec3 t = glm::vec3{tangents[i]};
            const glm::vec3 orthoT = t - n * glm::dot(n, t);
            const float orthoLenSq = glm::dot(orthoT, orthoT);
            const float handedness = (tangents[i].w < 0.0f) ? -1.0f : 1.0f;
            if (orthoLenSq > 1e-16f && std::isfinite(orthoLenSq)) {
                tangents[i] = glm::vec4{orthoT / std::sqrt(orthoLenSq), handedness};
            } else {
                tangents[i] = glm::vec4{makeFallbackTangent(n), handedness};
            }
        }
    } else if (hasTexCoords) {
        std::vector<glm::vec3> tanAccum(vertCount, glm::vec3{0.0f});
        std::vector<glm::vec3> bitanAccum(vertCount, glm::vec3{0.0f});

        for (uint32_t t = 0u; t < triCount; ++t) {
            const uint32_t i0 = indices[t * 3u + 0u];
            const uint32_t i1 = indices[t * 3u + 1u];
            const uint32_t i2 = indices[t * 3u + 2u];

            const glm::vec3 e1 = positions[i1] - positions[i0];
            const glm::vec3 e2 = positions[i2] - positions[i0];
            const glm::vec2 dUv1 = texCoords[i1] - texCoords[i0];
            const glm::vec2 dUv2 = texCoords[i2] - texCoords[i0];

            const float det = dUv1.x * dUv2.y - dUv2.x * dUv1.y;
            if (std::abs(det) <= kTangentDetEps || !std::isfinite(det)) {
                continue;
            }
            const float invDet = 1.0f / det;
            const glm::vec3 triT = (e1 * dUv2.y - e2 * dUv1.y) * invDet;
            const glm::vec3 triB = (e2 * dUv1.x - e1 * dUv2.x) * invDet;

            tanAccum[i0] += triT;
            tanAccum[i1] += triT;
            tanAccum[i2] += triT;
            bitanAccum[i0] += triB;
            bitanAccum[i1] += triB;
            bitanAccum[i2] += triB;
        }

        tangents.resize(vertCount);
        for (size_t i = 0; i < vertCount; ++i) {
            const glm::vec3& n = normals[i];
            const glm::vec3& t = tanAccum[i];
            const glm::vec3& b = bitanAccum[i];
            const glm::vec3 orthoT = t - n * glm::dot(n, t);
            const float orthoLenSq = glm::dot(orthoT, orthoT);
            if (orthoLenSq > 1e-16f && std::isfinite(orthoLenSq)) {
                const glm::vec3 unitT = orthoT / std::sqrt(orthoLenSq);
                const float handedness = (glm::dot(glm::cross(n, unitT), b) < 0.0f) ? -1.0f : 1.0f;
                tangents[i] = glm::vec4{unitT, handedness};
            } else {
                tangents[i] = glm::vec4{makeFallbackTangent(n), 1.0f};
            }
        }
        hasTangents = true;
    } else {
        tangents.assign(vertCount, glm::vec4{1.0f, 0.0f, 0.0f, 1.0f});
        hasTangents = false;
    }

    if (triCount == 0u) {
        return;
    }

    // 6. Compute tight per-triangle AABBs (padded on collapsed axes) and build SAH BLAS + BLAS4.
    std::vector<core::Aabb> triBounds(triCount);
    for (uint32_t t = 0u; t < triCount; ++t) {
        const glm::vec3& v0 = positions[indices[t * 3u + 0u]];
        const glm::vec3& v1 = positions[indices[t * 3u + 1u]];
        const glm::vec3& v2 = positions[indices[t * 3u + 2u]];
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
    blas.build(triBounds, buildOpts);
    blas4.buildFromBvh2(blas);

    // 7. Pack leaf-contiguous 4-wide SIMD Tri4Block packets aligned to BLAS4 leaves.
    const auto primIndices = blas4.primitiveIndices();
    blas4LeafBlockStart.assign(primIndices.size(), 0u);
    blas4LeafBlockCount.assign(primIndices.size(), 0u);
    tri4Blocks.reserve((primIndices.size() + 3u) / 4u + blas4.stats().leafCount);

    for (const Bvh4Node& node : blas4.nodes()) {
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

            const uint32_t blockStart = static_cast<uint32_t>(tri4Blocks.size());
            const uint32_t blockCount = (count + 3u) / 4u;
            blas4LeafBlockStart[begin] = blockStart;
            blas4LeafBlockCount[begin] = blockCount;

            for (uint32_t offset = 0u; offset < count; offset += 4u) {
                core::simd::Tri4Block blk{};
                const uint32_t lanes = std::min<uint32_t>(4u, count - offset);
                blk.validMask = (1u << lanes) - 1u;
                for (uint32_t k = 0u; k < lanes; ++k) {
                    const uint32_t triIdx = primIndices[begin + offset + k];
                    const glm::vec3& v0 = positions[indices[triIdx * 3u + 0u]];
                    const glm::vec3& v1 = positions[indices[triIdx * 3u + 1u]];
                    const glm::vec3& v2 = positions[indices[triIdx * 3u + 2u]];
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
                tri4Blocks.push_back(blk);
            }
        }
    }
}

bool TriangleMesh::intersectTriangle(const core::Ray& ray, const glm::vec3& v0, const glm::vec3& v1,
                                     const glm::vec3& v2, float tMin, float tMax, float& outT,
                                     float& outU, float& outV) noexcept {
    const glm::vec3 e1 = v1 - v0;
    const glm::vec3 e2 = v2 - v0;
    const glm::vec3 pvec = glm::cross(ray.dir, e2);
    const float det = glm::dot(e1, pvec);
    if (std::abs(det) <= kDetEps || !std::isfinite(det)) {
        return false;
    }

    const float invDet = 1.0f / det;
    const glm::vec3 tvec = ray.origin - v0;
    const float u = glm::dot(tvec, pvec) * invDet;
    if (u < -kBaryEps || u > 1.0f + kBaryEps) {
        return false;
    }

    const glm::vec3 qvec = glm::cross(tvec, e1);
    const float v = glm::dot(ray.dir, qvec) * invDet;
    if (v < -kBaryEps || u + v > 1.0f + kBaryEps) {
        return false;
    }

    const float t = glm::dot(e2, qvec) * invDet;
    if (t < tMin || t > tMax) {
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

    bool found = false;
    float bestT = tMax;
    uint32_t bestTri = 0u;
    float bestU = 0.0f;
    float bestV = 0.0f;

    blas4.traverseClosestLeafRange(
        localRay, tMin, bestT,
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
                uint32_t mask = core::simd::intersect4Triangles(
                    localRay.origin, localRay.dir, blk, tMin, currentBestT, hitT, hitU, hitV);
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

    const uint32_t i0 = indices[bestTri * 3u + 0u];
    const uint32_t i1 = indices[bestTri * 3u + 1u];
    const uint32_t i2 = indices[bestTri * 3u + 2u];

    const float u = std::clamp(bestU, 0.0f, 1.0f);
    const float v = std::clamp(bestV, 0.0f, 1.0f - u);
    const float w = 1.0f - u - v;

    const glm::vec3& p0 = positions[i0];
    const glm::vec3& p1 = positions[i1];
    const glm::vec3& p2 = positions[i2];

    glm::vec3 geomN = safeNormalize(glm::cross(p1 - p0, p2 - p0), glm::vec3{0.0f, 1.0f, 0.0f});
    const bool frontFace = glm::dot(localRay.dir, geomN) < 0.0f;
    if (!frontFace) {
        geomN = -geomN;
    }

    glm::vec3 shadeN = geomN;
    if (normals.size() == positions.size()) {
        const glm::vec3 interpN = normals[i0] * w + normals[i1] * u + normals[i2] * v;
        const float shadeLenSq = glm::dot(interpN, interpN);
        if (shadeLenSq > kZeroLenSqEps && std::isfinite(shadeLenSq)) {
            shadeN = interpN / std::sqrt(shadeLenSq);
            if (!frontFace) {
                shadeN = -shadeN;
            }
            if (glm::dot(shadeN, localRay.dir) > 0.0f) {
                shadeN = -shadeN;
            }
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

    return blas4.traverseAnyHitLeafRange(
        localRay, tMin, tMax, [&](uint32_t begin, uint32_t /*count*/) noexcept -> bool {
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
                    localRay.origin, localRay.dir, tri4Blocks[b], tMin, tMax, hitT, hitU, hitV);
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

    bool found = false;
    float bestT = tMax;
    uint32_t bestTri = 0u;

    blas4.traverseClosestLeafRange(
        localRay, tMin, bestT,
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
                uint32_t mask = core::simd::intersect4Triangles(
                    localRay.origin, localRay.dir, blk, tMin, currentBestT, hitT, hitU, hitV);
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

    const uint32_t i0 = indices[bestTri * 3u + 0u];
    const uint32_t i1 = indices[bestTri * 3u + 1u];
    const uint32_t i2 = indices[bestTri * 3u + 2u];
    const glm::vec3 geomCross =
        glm::cross(positions[i1] - positions[i0], positions[i2] - positions[i0]);

    outT = bestT;
    outFrontFace = glm::dot(localRay.dir, geomCross) < 0.0f;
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
    mesh.indices = std::move(tris);
    mesh.finalize();
    return mesh;
}

} // namespace rs::scene
