#include "scene/bvh4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>

namespace rs::scene {

namespace {

[[nodiscard]] double boxSurfaceArea(const glm::vec3& bMin, const glm::vec3& bMax) noexcept {
    const double dx = static_cast<double>(bMax.x) - static_cast<double>(bMin.x);
    const double dy = static_cast<double>(bMax.y) - static_cast<double>(bMin.y);
    const double dz = static_cast<double>(bMax.z) - static_cast<double>(bMin.z);
    return 2.0 * (dx * dy + dy * dz + dz * dx);
}

[[nodiscard]] Bvh4Node makeEmptyNode() noexcept {
    Bvh4Node n{};
    for (int i = 0; i < 4; ++i) {
        n.minX[i] = 0.0f;
        n.maxX[i] = 0.0f;
        n.minY[i] = 0.0f;
        n.maxY[i] = 0.0f;
        n.minZ[i] = 0.0f;
        n.maxZ[i] = 0.0f;
        n.child[i] = Bvh4Node::kEmptySlot;
        n.leafCount[i] = 0u;
    }
    n.validMask = 0u;
    n.reserved = 0u;
    return n;
}

struct CollapseContext {
    std::span<const BvhNode> srcNodes;
    std::vector<Bvh4Node> dstNodes;
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
};

uint32_t collapseRecursive(CollapseContext& ctx, uint32_t bvh2NodeIdx, uint32_t depth) {
    ctx.maxDepth = std::max(ctx.maxDepth, depth + 1u);

    const uint32_t dstIdx = static_cast<uint32_t>(ctx.dstNodes.size());
    ctx.dstNodes.push_back(makeEmptyNode());

    const BvhNode& root = ctx.srcNodes[bvh2NodeIdx];

    // Special case: root itself is a single leaf (e.g., tiny scene with <= maxLeafPrimitives).
    std::array<uint32_t, 4> children{};
    uint32_t childCount = 0;
    if (root.isLeaf()) {
        children[childCount++] = bvh2NodeIdx;
    } else {
        children[childCount++] = bvh2NodeIdx + 1u;
        children[childCount++] = root.firstOrRightChild;

        // Greedily expand the largest-area internal child until we reach 4 children (or only
        // leaves remain), matching Intel Embree's classic BVH2 -> BVH4 collapse heuristic.
        while (childCount < 4u) {
            int bestSlot = -1;
            double bestArea = -1.0;
            for (uint32_t i = 0u; i < childCount; ++i) {
                const BvhNode& c = ctx.srcNodes[children[i]];
                if (!c.isLeaf()) {
                    const double area = boxSurfaceArea(c.boundsMin, c.boundsMax);
                    if (area > bestArea) {
                        bestArea = area;
                        bestSlot = static_cast<int>(i);
                    }
                }
            }
            if (bestSlot < 0) {
                break;
            }
            const uint32_t expandedIdx = children[static_cast<size_t>(bestSlot)];
            const BvhNode& expanded = ctx.srcNodes[expandedIdx];
            children[static_cast<size_t>(bestSlot)] = expandedIdx + 1u;
            children[childCount++] = expanded.firstOrRightChild;
        }
    }

    // Populate child bounds & recurse into remaining internal children.
    std::array<uint32_t, 4> resolvedChild = {Bvh4Node::kEmptySlot, Bvh4Node::kEmptySlot,
                                             Bvh4Node::kEmptySlot, Bvh4Node::kEmptySlot};
    std::array<uint16_t, 4> resolvedLeafCount = {0u, 0u, 0u, 0u};

    for (uint32_t i = 0u; i < childCount; ++i) {
        const BvhNode& c = ctx.srcNodes[children[i]];
        if (c.isLeaf()) {
            resolvedChild[i] = Bvh4Node::kLeafFlag | c.firstOrRightChild;
            resolvedLeafCount[i] =
                static_cast<uint16_t>(std::min<uint32_t>(c.primitiveCount, 65535u));
            ++ctx.leafCount;
        } else {
            resolvedChild[i] = collapseRecursive(ctx, children[i], depth + 1u);
            resolvedLeafCount[i] = 0u;
        }
    }

    Bvh4Node& outNode = ctx.dstNodes[dstIdx];
    outNode.validMask = (1u << childCount) - 1u;
    for (uint32_t i = 0u; i < childCount; ++i) {
        const BvhNode& c = ctx.srcNodes[children[i]];
        outNode.minX[i] = c.boundsMin.x;
        outNode.maxX[i] = c.boundsMax.x;
        outNode.minY[i] = c.boundsMin.y;
        outNode.maxY[i] = c.boundsMax.y;
        outNode.minZ[i] = c.boundsMin.z;
        outNode.maxZ[i] = c.boundsMax.z;
        outNode.child[i] = resolvedChild[i];
        outNode.leafCount[i] = resolvedLeafCount[i];
    }

    return dstIdx;
}

} // namespace

void Bvh4::buildFromBvh2(const Bvh& bvh2) {
    if (bvh2.empty()) {
        clear();
        return;
    }

    const auto srcPrims = bvh2.primitiveIndices();
    if (srcPrims.size() >= static_cast<size_t>(Bvh4Node::kLeafFlag)) {
        clear();
        return;
    }

    const auto startTime = std::chrono::steady_clock::now();

    // Build all output buffers before touching member state for strong exception safety on OOM.
    CollapseContext ctx{};
    ctx.srcNodes = bvh2.nodes();
    ctx.dstNodes.reserve(std::max<size_t>(1u, ctx.srcNodes.size() / 2u));

    collapseRecursive(ctx, 0u, 0u);
    std::vector<uint32_t> copiedIndices(srcPrims.begin(), srcPrims.end());

    const auto endTime = std::chrono::steady_clock::now();

    m_nodes = std::move(ctx.dstNodes);
    m_primitiveIndices = std::move(copiedIndices);
    m_stats.primitiveCount = static_cast<uint32_t>(m_primitiveIndices.size());
    m_stats.nodeCount = static_cast<uint32_t>(m_nodes.size());
    m_stats.leafCount = ctx.leafCount;
    m_stats.maxDepth = ctx.maxDepth;
    m_stats.buildTimeMs = bvh2.stats().buildTimeMs +
                          std::chrono::duration<double, std::milli>(endTime - startTime).count();
}

void Bvh4::clear() noexcept {
    m_nodes.clear();
    m_primitiveIndices.clear();
    m_stats = {};
}

} // namespace rs::scene
