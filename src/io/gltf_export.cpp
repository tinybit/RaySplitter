#include "io/gltf_export.hpp"

#include "core/math.hpp"
#include "io/io_utils.hpp"
#include "scene/camera.hpp"
#include "scene/material.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef STBI_NO_STDIO
#define STBI_NO_STDIO
#endif
#ifndef STBI_WRITE_NO_STDIO
#define STBI_WRITE_NO_STDIO
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wpedantic"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#include <stb_image.h>
#include <stb_image_write.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace rs::io {
namespace {

using Json = nlohmann::json;

static_assert(sizeof(float) == sizeof(uint32_t), "IEEE-754 32-bit float required for glTF BIN");

constexpr uint32_t kGlbMagic = 0x46546C67u; // "glTF"
constexpr uint32_t kGlbVersion = 2u;
constexpr uint32_t kGlbChunkJson = 0x4E4F534Au; // "JSON"
constexpr uint32_t kGlbChunkBin = 0x004E4942u;  // "BIN\0"
constexpr uint32_t kGlbHeaderBytes = 12u;
constexpr uint32_t kGlbChunkHeaderBytes = 8u;

constexpr uint32_t kTargetArrayBuffer = 34962u;
constexpr uint32_t kTargetElementArrayBuffer = 34963u;
constexpr uint32_t kComponentUnsignedInt = 5125u;
constexpr uint32_t kComponentFloat = 5126u;
constexpr uint32_t kMagFilterLinear = 9729u;
constexpr uint32_t kMinFilterLinearMipmapLinear = 9987u;
constexpr uint32_t kWrapRepeat = 10497u;
constexpr uint32_t kPrimitiveModeTriangles = 4u;

constexpr uint32_t kRgbaChannels = 4u;
constexpr float kExtThreshold = 1e-4f;
constexpr float kZeroLenSqEps = 1e-20f;

[[nodiscard]] float finiteOr(float value, float fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

[[nodiscard]] float clampFinite(float value, float minVal, float maxVal, float fallback) noexcept {
    if (!std::isfinite(value)) {
        return fallback;
    }
    return std::clamp(value, minVal, maxVal);
}

[[nodiscard]] float clampFiniteDouble(double value, float minVal, float maxVal,
                                      float fallback) noexcept {
    if (!std::isfinite(value)) {
        return fallback;
    }
    const double clamped =
        std::clamp(value, static_cast<double>(minVal), static_cast<double>(maxVal));
    const float out = static_cast<float>(clamped);
    return std::isfinite(out) ? out : fallback;
}

[[nodiscard]] float finiteMulNonNeg(float a, float b, float fallback) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return fallback;
    }
    const double prod = static_cast<double>(a) * static_cast<double>(b);
    if (!std::isfinite(prod) || prod < 0.0) {
        return fallback;
    }
    if (prod >= static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<float>::max();
    }
    const float out = static_cast<float>(prod);
    return std::isfinite(out) ? out : std::numeric_limits<float>::max();
}

/// Validates `tex.encodedBytes` strictly from magic bytes and image header dimensions matching
/// `tex.width x tex.height` and `tex.isHdr()`, ignoring caller MIME hints when inconsistent.
[[nodiscard]] std::string_view validateConsistentEncodedBytes(const scene::Texture& tex) noexcept {
    if (tex.encodedBytes.empty() ||
        tex.encodedBytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return {};
    }
    const std::string_view magicMime = detectImageMimeFromMagic(tex.encodedBytes);
    if (magicMime.empty()) {
        return {};
    }
    const bool isRadiance = (magicMime == "image/vnd.radiance");
    if (tex.isHdr() != isRadiance) {
        return {};
    }
    int probeW = 0;
    int probeH = 0;
    int probeComp = 0;
    if (stbi_info_from_memory(tex.encodedBytes.data(), static_cast<int>(tex.encodedBytes.size()),
                              &probeW, &probeH, &probeComp) == 0) {
        return {};
    }
    if (probeW <= 0 || probeH <= 0 || static_cast<uint32_t>(probeW) != tex.width ||
        static_cast<uint32_t>(probeH) != tex.height) {
        return {};
    }
    return magicMime;
}

[[nodiscard]] std::vector<glm::vec2>
generateCanonicalPlanarUvs(std::span<const glm::vec3> positions) {
    std::vector<glm::vec2> uvs;
    uvs.reserve(positions.size());
    if (positions.empty()) {
        return uvs;
    }

    glm::vec3 minP{std::numeric_limits<float>::max()};
    glm::vec3 maxP{std::numeric_limits<float>::lowest()};
    for (const glm::vec3& p : positions) {
        const glm::vec3 clean{
            finiteOr(p.x, 0.0f),
            finiteOr(p.y, 0.0f),
            finiteOr(p.z, 0.0f),
        };
        minP = glm::min(minP, clean);
        maxP = glm::max(maxP, clean);
    }

    const double extX = static_cast<double>(maxP.x) - static_cast<double>(minP.x);
    const double extY = static_cast<double>(maxP.y) - static_cast<double>(minP.y);
    const double extZ = static_cast<double>(maxP.z) - static_cast<double>(minP.z);

    glm::length_t uAxis = 0;
    glm::length_t vAxis = 2;
    if (extY >= extX && extZ >= extX) {
        uAxis = 1;
        vAxis = 2;
    } else if (extX >= extZ && extY >= extZ) {
        uAxis = 0;
        vAxis = 1;
    }

    const double extU = static_cast<double>(maxP[uAxis]) - static_cast<double>(minP[uAxis]);
    const double extV = static_cast<double>(maxP[vAxis]) - static_cast<double>(minP[vAxis]);
    const double invU =
        (std::isfinite(extU) && extU > static_cast<double>(core::kEpsilon)) ? (1.0 / extU) : 0.0;
    const double invV =
        (std::isfinite(extV) && extV > static_cast<double>(core::kEpsilon)) ? (1.0 / extV) : 0.0;

    for (const glm::vec3& p : positions) {
        const glm::vec3 clean{
            finiteOr(p.x, 0.0f),
            finiteOr(p.y, 0.0f),
            finiteOr(p.z, 0.0f),
        };
        const double u =
            (invU > 0.0)
                ? ((static_cast<double>(clean[uAxis]) - static_cast<double>(minP[uAxis])) * invU)
                : 0.0;
        const double v =
            (invV > 0.0)
                ? ((static_cast<double>(clean[vAxis]) - static_cast<double>(minP[vAxis])) * invV)
                : 0.0;
        uvs.emplace_back(clampFiniteDouble(u, 0.0f, 1.0f, 0.0f),
                         clampFiniteDouble(v, 0.0f, 1.0f, 0.0f));
    }
    return uvs;
}

[[nodiscard]] glm::vec3 sanitizeVec3(const glm::vec3& v, const glm::vec3& fallback) noexcept {
    return glm::vec3{
        finiteOr(v.x, fallback.x),
        finiteOr(v.y, fallback.y),
        finiteOr(v.z, fallback.z),
    };
}

[[nodiscard]] glm::vec3 safeNormalize(const glm::vec3& v, const glm::vec3& fallback) noexcept {
    const glm::vec3 clean = sanitizeVec3(v, glm::vec3{0.0f});
    const float lenSq = glm::dot(clean, clean);
    if (lenSq > kZeroLenSqEps && std::isfinite(lenSq)) {
        return clean / std::sqrt(lenSq);
    }
    return fallback;
}

[[nodiscard]] glm::vec3 makeFallbackTangent(const glm::vec3& n) noexcept {
    const glm::vec3 ref =
        (std::abs(n.y) < 0.999f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
    return safeNormalize(glm::cross(ref, n), glm::vec3{1.0f, 0.0f, 0.0f});
}

[[nodiscard]] glm::quat safeRotationQuat(const core::Transform& transform) noexcept {
    core::Transform clean = transform;
    clean.rotationDeg = sanitizeVec3(transform.rotationDeg, glm::vec3{0.0f});
    return clean.rotationQuat();
}

/// Serializes a GLM quaternion into a glTF 2.0 unit quaternion `[x, y, z, w]` normalized in
/// double precision so `|q| == 1` satisfies strict glTF validators.
[[nodiscard]] Json quatToGltfJson(const glm::quat& q) {
    const double x = std::isfinite(q.x) ? static_cast<double>(q.x) : 0.0;
    const double y = std::isfinite(q.y) ? static_cast<double>(q.y) : 0.0;
    const double z = std::isfinite(q.z) ? static_cast<double>(q.z) : 0.0;
    const double w = std::isfinite(q.w) ? static_cast<double>(q.w) : 1.0;
    const double lenSq = x * x + y * y + z * z + w * w;
    if (!(lenSq > 1e-24) || !std::isfinite(lenSq)) {
        return Json::array({0.0, 0.0, 0.0, 1.0});
    }
    const double invLen = 1.0 / std::sqrt(lenSq);
    return Json::array({x * invLen, y * invLen, z * invLen, w * invLen});
}

void appendU32Le(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24u) & 0xFFu));
}

void appendFloatLe(std::vector<uint8_t>& out, float value) {
    appendU32Le(out, std::bit_cast<uint32_t>(value));
}

void padTo4Bytes(std::vector<uint8_t>& out, uint8_t padByte) {
    const size_t remainder = out.size() % 4u;
    if (remainder != 0u) {
        out.insert(out.end(), 4u - remainder, padByte);
    }
}

struct VectorPngWriteContext {
    std::vector<uint8_t>* out = nullptr;
    bool failed = false;
};

void writePngToVectorCallback(void* context, void* data, int size) {
    auto* ctx = static_cast<VectorPngWriteContext*>(context);
    if (ctx == nullptr || ctx->out == nullptr || ctx->failed) {
        return;
    }
    if (size < 0 || (size > 0 && data == nullptr)) {
        ctx->failed = true;
        return;
    }
    if (size == 0) {
        return;
    }
    try {
        const auto* bytes = static_cast<const uint8_t*>(data);
        ctx->out->insert(ctx->out->end(), bytes, bytes + static_cast<size_t>(size));
    } catch (...) {
        ctx->failed = true;
    }
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeRgba8ToPngBytes(uint32_t width, uint32_t height, std::span<const uint8_t> rgba8,
                      std::string_view textureName) {
    const std::string safeName = sanitizeUtf8(textureName);
    if (width == 0u || height == 0u) {
        return core::Result<std::vector<uint8_t>>::err("Cannot encode empty PNG texture '" +
                                                       safeName + "'");
    }

    const uint64_t stride64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(kRgbaChannels);
    const uint64_t filteredBytes = (stride64 + 1u) * static_cast<uint64_t>(height);
    if (width > kMaxImageDimension || height > kMaxImageDimension ||
        filteredBytes > kMaxPngFilteredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            "Texture '" + safeName + "' dimensions (" + std::to_string(width) + "x" +
            std::to_string(height) + ") exceed PNG encoder limits");
    }

    const uint64_t requiredBytes =
        static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * kRgbaChannels;
    if (requiredBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        rgba8.size() < static_cast<size_t>(requiredBytes)) {
        return core::Result<std::vector<uint8_t>>::err("Texture '" + safeName +
                                                       "' RGBA8 buffer is truncated");
    }

    std::vector<uint8_t> pngBytes;
    const uint64_t reserveHint =
        std::min<uint64_t>(requiredBytes / 2u + 1024u, 64ull * 1024ull * 1024ull);
    pngBytes.reserve(static_cast<size_t>(reserveHint));
    VectorPngWriteContext ctx{&pngBytes, false};

    const int encodedOk = stbi_write_png_to_func(
        &writePngToVectorCallback, &ctx, static_cast<int>(width), static_cast<int>(height),
        static_cast<int>(kRgbaChannels), rgba8.data(), static_cast<int>(stride64));
    if (encodedOk == 0 || ctx.failed || pngBytes.empty()) {
        return core::Result<std::vector<uint8_t>>::err("Failed to encode texture '" + safeName +
                                                       "' to PNG for GLB export");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(pngBytes));
}

// =============================================================================
// Canonical Unit Proxy Meshes for Analytic Primitives
// =============================================================================

struct ProxyMeshData {
    std::string name;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> texCoords;
    std::vector<uint32_t> indices;
};

[[nodiscard]] ProxyMeshData generateUnitSphereProxy() {
    constexpr uint32_t kStacks = 32u;
    constexpr uint32_t kSlices = 32u;
    constexpr float kRadius = 0.5f;

    ProxyMeshData mesh;
    mesh.name = "Unit Sphere";
    mesh.positions.reserve((kStacks + 1u) * (kSlices + 1u));
    mesh.normals.reserve((kStacks + 1u) * (kSlices + 1u));
    mesh.texCoords.reserve((kStacks + 1u) * (kSlices + 1u));
    mesh.indices.reserve(kStacks * kSlices * 6u);

    for (uint32_t stack = 0u; stack <= kStacks; ++stack) {
        const float v = static_cast<float>(stack) / static_cast<float>(kStacks);
        const float phi = core::kPi * v;
        const float sinPhi = std::sin(phi);
        const float cosPhi = std::cos(phi);

        for (uint32_t slice = 0u; slice <= kSlices; ++slice) {
            const float u = static_cast<float>(slice) / static_cast<float>(kSlices);
            const float theta = core::kTwoPi * u;
            const glm::vec3 normal{
                sinPhi * std::cos(theta),
                cosPhi,
                sinPhi * std::sin(theta),
            };
            mesh.positions.push_back(normal * kRadius);
            mesh.normals.push_back(normal);
            mesh.texCoords.emplace_back(u, v);
        }
    }

    const uint32_t stride = kSlices + 1u;
    for (uint32_t stack = 0u; stack < kStacks; ++stack) {
        for (uint32_t slice = 0u; slice < kSlices; ++slice) {
            const uint32_t i0 = stack * stride + slice;
            const uint32_t i1 = (stack + 1u) * stride + slice;
            const uint32_t i2 = stack * stride + (slice + 1u);
            const uint32_t i3 = (stack + 1u) * stride + (slice + 1u);

            if (stack != 0u) {
                mesh.indices.push_back(i0);
                mesh.indices.push_back(i2);
                mesh.indices.push_back(i1);
            }
            if (stack != kStacks - 1u) {
                mesh.indices.push_back(i2);
                mesh.indices.push_back(i3);
                mesh.indices.push_back(i1);
            }
        }
    }

    return mesh;
}

[[nodiscard]] ProxyMeshData generateUnitBoxProxy() {
    constexpr float kH = 0.5f;

    struct FaceSpec {
        glm::vec3 normal;
        std::array<glm::vec3, 4> corners;
    };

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

    ProxyMeshData mesh;
    mesh.name = "Unit Box";
    mesh.positions.reserve(24u);
    mesh.normals.reserve(24u);
    mesh.texCoords.reserve(24u);
    mesh.indices.reserve(36u);

    for (const FaceSpec& face : faces) {
        const auto base = static_cast<uint32_t>(mesh.positions.size());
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

    return mesh;
}

[[nodiscard]] ProxyMeshData generateUnitCylinderProxy() {
    constexpr uint32_t kSegments = 36u;
    constexpr float kRadius = 0.5f;
    constexpr float kHalfHeight = 0.5f;

    ProxyMeshData mesh;
    mesh.name = "Unit Cylinder";
    mesh.positions.reserve((kSegments + 1u) * 4u + 2u);
    mesh.normals.reserve((kSegments + 1u) * 4u + 2u);
    mesh.texCoords.reserve((kSegments + 1u) * 4u + 2u);
    mesh.indices.reserve(kSegments * 12u);

    // Side wall with smooth radial normals
    const auto sideBase = static_cast<uint32_t>(mesh.positions.size());
    for (uint32_t i = 0u; i <= kSegments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(kSegments);
        const float theta = core::kTwoPi * u;
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const glm::vec3 normal{c, 0.0f, s};

        mesh.positions.emplace_back(kRadius * c, kHalfHeight, kRadius * s);
        mesh.normals.push_back(normal);
        mesh.texCoords.emplace_back(u, 0.0f);

        mesh.positions.emplace_back(kRadius * c, -kHalfHeight, kRadius * s);
        mesh.normals.push_back(normal);
        mesh.texCoords.emplace_back(u, 1.0f);
    }
    for (uint32_t i = 0u; i < kSegments; ++i) {
        const uint32_t top0 = sideBase + i * 2u;
        const uint32_t bot0 = top0 + 1u;
        const uint32_t top1 = top0 + 2u;
        const uint32_t bot1 = top0 + 3u;

        mesh.indices.push_back(top0);
        mesh.indices.push_back(top1);
        mesh.indices.push_back(bot0);

        mesh.indices.push_back(top1);
        mesh.indices.push_back(bot1);
        mesh.indices.push_back(bot0);
    }

    // Top cap (+Y)
    const auto topCenterIdx = static_cast<uint32_t>(mesh.positions.size());
    const glm::vec3 upNormal{0.0f, 1.0f, 0.0f};
    mesh.positions.emplace_back(0.0f, kHalfHeight, 0.0f);
    mesh.normals.push_back(upNormal);
    mesh.texCoords.emplace_back(0.5f, 0.5f);

    const auto topRingBase = static_cast<uint32_t>(mesh.positions.size());
    for (uint32_t i = 0u; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        mesh.positions.emplace_back(kRadius * c, kHalfHeight, kRadius * s);
        mesh.normals.push_back(upNormal);
        mesh.texCoords.emplace_back(0.5f + 0.5f * c, 0.5f + 0.5f * s);
    }
    for (uint32_t i = 0u; i < kSegments; ++i) {
        mesh.indices.push_back(topCenterIdx);
        mesh.indices.push_back(topRingBase + i + 1u);
        mesh.indices.push_back(topRingBase + i);
    }

    // Bottom cap (-Y)
    const auto bottomCenterIdx = static_cast<uint32_t>(mesh.positions.size());
    const glm::vec3 downNormal{0.0f, -1.0f, 0.0f};
    mesh.positions.emplace_back(0.0f, -kHalfHeight, 0.0f);
    mesh.normals.push_back(downNormal);
    mesh.texCoords.emplace_back(0.5f, 0.5f);

    const auto bottomRingBase = static_cast<uint32_t>(mesh.positions.size());
    for (uint32_t i = 0u; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        mesh.positions.emplace_back(kRadius * c, -kHalfHeight, kRadius * s);
        mesh.normals.push_back(downNormal);
        mesh.texCoords.emplace_back(0.5f + 0.5f * c, 0.5f - 0.5f * s);
    }
    for (uint32_t i = 0u; i < kSegments; ++i) {
        mesh.indices.push_back(bottomCenterIdx);
        mesh.indices.push_back(bottomRingBase + i);
        mesh.indices.push_back(bottomRingBase + i + 1u);
    }

    return mesh;
}

[[nodiscard]] ProxyMeshData generateUnitConeProxy() {
    constexpr uint32_t kSegments = 36u;
    constexpr float kRadius = 0.5f;
    constexpr float kHalfHeight = 0.5f;
    const float slopeInvLen = 1.0f / std::sqrt(1.0f + kRadius * kRadius);

    ProxyMeshData mesh;
    mesh.name = "Unit Cone";
    mesh.positions.reserve(kSegments * 3u + kSegments + 3u);
    mesh.normals.reserve(kSegments * 3u + kSegments + 3u);
    mesh.texCoords.reserve(kSegments * 3u + kSegments + 3u);
    mesh.indices.reserve(kSegments * 6u);

    // Side wall with per-segment apex normal for crisp cone shading
    const auto baseRingStart = static_cast<uint32_t>(mesh.positions.size());
    for (uint32_t i = 0u; i <= kSegments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(kSegments);
        const float theta = core::kTwoPi * u;
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        mesh.positions.emplace_back(kRadius * c, -kHalfHeight, kRadius * s);
        mesh.normals.emplace_back(c * slopeInvLen, kRadius * slopeInvLen, s * slopeInvLen);
        mesh.texCoords.emplace_back(u, 1.0f);
    }

    for (uint32_t i = 0u; i < kSegments; ++i) {
        const float uMid = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSegments);
        const float thetaMid = core::kTwoPi * uMid;
        const auto apexIdx = static_cast<uint32_t>(mesh.positions.size());
        mesh.positions.emplace_back(0.0f, kHalfHeight, 0.0f);
        mesh.normals.emplace_back(std::cos(thetaMid) * slopeInvLen, kRadius * slopeInvLen,
                                  std::sin(thetaMid) * slopeInvLen);
        mesh.texCoords.emplace_back(uMid, 0.0f);

        mesh.indices.push_back(apexIdx);
        mesh.indices.push_back(baseRingStart + i + 1u);
        mesh.indices.push_back(baseRingStart + i);
    }

    // Bottom cap (-Y)
    const auto bottomCenterIdx = static_cast<uint32_t>(mesh.positions.size());
    const glm::vec3 downNormal{0.0f, -1.0f, 0.0f};
    mesh.positions.emplace_back(0.0f, -kHalfHeight, 0.0f);
    mesh.normals.push_back(downNormal);
    mesh.texCoords.emplace_back(0.5f, 0.5f);

    const auto bottomRingBase = static_cast<uint32_t>(mesh.positions.size());
    for (uint32_t i = 0u; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        mesh.positions.emplace_back(kRadius * c, -kHalfHeight, kRadius * s);
        mesh.normals.push_back(downNormal);
        mesh.texCoords.emplace_back(0.5f + 0.5f * c, 0.5f - 0.5f * s);
    }
    for (uint32_t i = 0u; i < kSegments; ++i) {
        mesh.indices.push_back(bottomCenterIdx);
        mesh.indices.push_back(bottomRingBase + i);
        mesh.indices.push_back(bottomRingBase + i + 1u);
    }

    return mesh;
}

[[nodiscard]] ProxyMeshData generateUnitPlaneProxy() {
    constexpr float kH = 0.5f;
    const glm::vec3 upNormal{0.0f, 1.0f, 0.0f};

    ProxyMeshData mesh;
    mesh.name = "Unit Plane";
    mesh.positions = {
        {-kH, 0.0f, kH},
        {kH, 0.0f, kH},
        {kH, 0.0f, -kH},
        {-kH, 0.0f, -kH},
    };
    mesh.normals = {upNormal, upNormal, upNormal, upNormal};
    mesh.texCoords = {
        {0.0f, 1.0f},
        {1.0f, 1.0f},
        {1.0f, 0.0f},
        {0.0f, 0.0f},
    };
    mesh.indices = {0u, 1u, 2u, 0u, 2u, 3u};
    return mesh;
}

[[nodiscard]] ProxyMeshData generateProxyMeshForPrimitive(scene::PrimitiveType type) {
    switch (type) {
    case scene::PrimitiveType::Sphere:
        return generateUnitSphereProxy();
    case scene::PrimitiveType::Box:
        return generateUnitBoxProxy();
    case scene::PrimitiveType::Cylinder:
        return generateUnitCylinderProxy();
    case scene::PrimitiveType::Cone:
        return generateUnitConeProxy();
    case scene::PrimitiveType::Plane:
        return generateUnitPlaneProxy();
    case scene::PrimitiveType::Mesh:
        return ProxyMeshData{};
    }
    return generateUnitSphereProxy();
}

// =============================================================================
// Geometry / Mesh Caching Keys
// =============================================================================

struct GeometryKey {
    bool isMesh = false;
    uint64_t idOrPrimitive = 0;

    [[nodiscard]] bool operator==(const GeometryKey&) const noexcept = default;
};

struct GeometryKeyHash {
    [[nodiscard]] size_t operator()(const GeometryKey& key) const noexcept {
        const size_t h1 = std::hash<bool>{}(key.isMesh);
        const size_t h2 = std::hash<uint64_t>{}(key.idOrPrimitive);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct MeshVariantKey {
    GeometryKey geometry{};
    bool hasMaterial = false;
    uint32_t gltfMaterialIndex = 0;
    bool useGeneratedTexCoord = false;

    [[nodiscard]] bool operator==(const MeshVariantKey&) const noexcept = default;
};

struct MeshVariantKeyHash {
    [[nodiscard]] size_t operator()(const MeshVariantKey& key) const noexcept {
        size_t h = GeometryKeyHash{}(key.geometry);
        h ^= std::hash<bool>{}(key.hasMaterial) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(key.gltfMaterialIndex) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        h ^= std::hash<bool>{}(key.useGeneratedTexCoord) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        return h;
    }
};

struct GeometryAccessors {
    std::string name;
    uint32_t positionAccessor = 0;
    std::optional<uint32_t> normalAccessor;
    std::optional<uint32_t> texCoordAccessor;
    std::optional<uint32_t> generatedTexCoordAccessor;
    std::optional<uint32_t> tangentAccessor;
    uint32_t indicesAccessor = 0;
};

// =============================================================================
// Spec-Compliant glTF 2.0 Binary (GLB) Builder
// =============================================================================

class GlbBuilder {
public:
    [[nodiscard]] core::Result<GlbExportResult> build(const scene::Scene& scene,
                                                      const GlbExportOptions& options) {
        GlbExportResult result{};

        if (auto res = exportMaterials(scene, result); !res) {
            return core::Result<GlbExportResult>::err(res.error());
        }
        if (auto res = exportObjects(scene, options, result); !res) {
            return core::Result<GlbExportResult>::err(res.error());
        }
        exportCamera(scene, result);
        exportLights(scene, options, result);

        auto bytesRes = assembleGlb();
        if (!bytesRes) {
            return core::Result<GlbExportResult>::err(bytesRes.error());
        }
        result.glbBytes = std::move(bytesRes).value();
        return core::Result<GlbExportResult>::ok(std::move(result));
    }

private:
    void addExtensionUsed(std::string_view extensionName) {
        const auto it = std::find(m_extensionsUsed.begin(), m_extensionsUsed.end(), extensionName);
        if (it == m_extensionsUsed.end()) {
            m_extensionsUsed.emplace_back(extensionName);
        }
    }

    [[nodiscard]] core::Result<uint32_t> appendBufferView(std::span<const uint8_t> bytes,
                                                          std::optional<uint32_t> target) {
        if (bytes.empty()) {
            return core::Result<uint32_t>::err("Cannot emit empty glTF bufferView");
        }

        // Every bufferView offset MUST be 4-byte aligned in the GLB BIN chunk.
        padTo4Bytes(m_binBuffer, 0x00u);

        const uint64_t byteOffset = static_cast<uint64_t>(m_binBuffer.size());
        const uint64_t byteLength = static_cast<uint64_t>(bytes.size());
        if (byteOffset + byteLength > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return core::Result<uint32_t>::err(
                "GLB binary buffer exceeds 4 GiB glTF 2.0 container limit");
        }

        m_binBuffer.insert(m_binBuffer.end(), bytes.begin(), bytes.end());

        Json view = Json::object();
        view["buffer"] = 0u;
        view["byteOffset"] = static_cast<uint32_t>(byteOffset);
        view["byteLength"] = static_cast<uint32_t>(byteLength);
        if (target.has_value()) {
            view["target"] = *target;
        }

        const auto viewIndex = static_cast<uint32_t>(m_bufferViewsJson.size());
        m_bufferViewsJson.push_back(std::move(view));
        return core::Result<uint32_t>::ok(viewIndex);
    }

    [[nodiscard]] core::Result<uint32_t> addPositionAccessor(std::span<const glm::vec3> positions) {
        std::vector<uint8_t> raw;
        raw.reserve(positions.size() * 3u * sizeof(float));

        glm::vec3 minPos{std::numeric_limits<float>::max()};
        glm::vec3 maxPos{std::numeric_limits<float>::lowest()};

        for (const glm::vec3& p : positions) {
            const glm::vec3 clean = sanitizeVec3(p, glm::vec3{0.0f});
            minPos = glm::min(minPos, clean);
            maxPos = glm::max(maxPos, clean);
            appendFloatLe(raw, clean.x);
            appendFloatLe(raw, clean.y);
            appendFloatLe(raw, clean.z);
        }

        auto bvRes = appendBufferView(raw, kTargetArrayBuffer);
        if (!bvRes) {
            return bvRes;
        }

        Json accessor = Json::object();
        accessor["bufferView"] = bvRes.value();
        accessor["componentType"] = kComponentFloat;
        accessor["count"] = static_cast<uint32_t>(positions.size());
        accessor["type"] = "VEC3";
        accessor["min"] = Json::array({
            static_cast<double>(minPos.x),
            static_cast<double>(minPos.y),
            static_cast<double>(minPos.z),
        });
        accessor["max"] = Json::array({
            static_cast<double>(maxPos.x),
            static_cast<double>(maxPos.y),
            static_cast<double>(maxPos.z),
        });

        const auto accIndex = static_cast<uint32_t>(m_accessorsJson.size());
        m_accessorsJson.push_back(std::move(accessor));
        return core::Result<uint32_t>::ok(accIndex);
    }

    [[nodiscard]] core::Result<uint32_t> addNormalAccessor(std::span<const glm::vec3> normals) {
        std::vector<uint8_t> raw;
        raw.reserve(normals.size() * 3u * sizeof(float));

        for (const glm::vec3& n : normals) {
            const glm::vec3 unitN = safeNormalize(n, glm::vec3{0.0f, 1.0f, 0.0f});
            appendFloatLe(raw, unitN.x);
            appendFloatLe(raw, unitN.y);
            appendFloatLe(raw, unitN.z);
        }

        auto bvRes = appendBufferView(raw, kTargetArrayBuffer);
        if (!bvRes) {
            return bvRes;
        }

        Json accessor = Json::object();
        accessor["bufferView"] = bvRes.value();
        accessor["componentType"] = kComponentFloat;
        accessor["count"] = static_cast<uint32_t>(normals.size());
        accessor["type"] = "VEC3";

        const auto accIndex = static_cast<uint32_t>(m_accessorsJson.size());
        m_accessorsJson.push_back(std::move(accessor));
        return core::Result<uint32_t>::ok(accIndex);
    }

    [[nodiscard]] core::Result<uint32_t> addTexCoordAccessor(std::span<const glm::vec2> texCoords) {
        std::vector<uint8_t> raw;
        raw.reserve(texCoords.size() * 2u * sizeof(float));

        for (const glm::vec2& uv : texCoords) {
            appendFloatLe(raw, finiteOr(uv.x, 0.0f));
            appendFloatLe(raw, finiteOr(uv.y, 0.0f));
        }

        auto bvRes = appendBufferView(raw, kTargetArrayBuffer);
        if (!bvRes) {
            return bvRes;
        }

        Json accessor = Json::object();
        accessor["bufferView"] = bvRes.value();
        accessor["componentType"] = kComponentFloat;
        accessor["count"] = static_cast<uint32_t>(texCoords.size());
        accessor["type"] = "VEC2";

        const auto accIndex = static_cast<uint32_t>(m_accessorsJson.size());
        m_accessorsJson.push_back(std::move(accessor));
        return core::Result<uint32_t>::ok(accIndex);
    }

    [[nodiscard]] core::Result<uint32_t> addTangentAccessor(std::span<const glm::vec4> tangents,
                                                            std::span<const glm::vec3> normals) {
        std::vector<uint8_t> raw;
        raw.reserve(tangents.size() * 4u * sizeof(float));

        for (size_t i = 0; i < tangents.size(); ++i) {
            const glm::vec3 unitN = (i < normals.size())
                                        ? safeNormalize(normals[i], glm::vec3{0.0f, 1.0f, 0.0f})
                                        : glm::vec3{0.0f, 1.0f, 0.0f};
            const glm::vec3 rawT = sanitizeVec3(glm::vec3{tangents[i]}, glm::vec3{0.0f});
            const glm::vec3 orthoT = rawT - unitN * glm::dot(unitN, rawT);
            const glm::vec3 unitT = safeNormalize(orthoT, makeFallbackTangent(unitN));
            const float handedness =
                (std::isfinite(tangents[i].w) && tangents[i].w < 0.0f) ? -1.0f : 1.0f;

            appendFloatLe(raw, unitT.x);
            appendFloatLe(raw, unitT.y);
            appendFloatLe(raw, unitT.z);
            appendFloatLe(raw, handedness);
        }

        auto bvRes = appendBufferView(raw, kTargetArrayBuffer);
        if (!bvRes) {
            return bvRes;
        }

        Json accessor = Json::object();
        accessor["bufferView"] = bvRes.value();
        accessor["componentType"] = kComponentFloat;
        accessor["count"] = static_cast<uint32_t>(tangents.size());
        accessor["type"] = "VEC4";

        const auto accIndex = static_cast<uint32_t>(m_accessorsJson.size());
        m_accessorsJson.push_back(std::move(accessor));
        return core::Result<uint32_t>::ok(accIndex);
    }

    [[nodiscard]] core::Result<uint32_t> addIndicesAccessor(std::span<const uint32_t> indices) {
        std::vector<uint8_t> raw;
        raw.reserve(indices.size() * sizeof(uint32_t));
        for (const uint32_t idx : indices) {
            appendU32Le(raw, idx);
        }

        auto bvRes = appendBufferView(raw, kTargetElementArrayBuffer);
        if (!bvRes) {
            return bvRes;
        }

        Json accessor = Json::object();
        accessor["bufferView"] = bvRes.value();
        accessor["componentType"] = kComponentUnsignedInt;
        accessor["count"] = static_cast<uint32_t>(indices.size());
        accessor["type"] = "SCALAR";

        const auto accIndex = static_cast<uint32_t>(m_accessorsJson.size());
        m_accessorsJson.push_back(std::move(accessor));
        return core::Result<uint32_t>::ok(accIndex);
    }

    [[nodiscard]] core::Result<std::optional<uint32_t>>
    ensureTexture(const scene::Scene& scene, core::TextureId texId, GlbExportResult& result) {
        if (!texId.valid()) {
            return core::Result<std::optional<uint32_t>>::ok(std::nullopt);
        }

        if (const auto it = m_textureCache.find(texId); it != m_textureCache.end()) {
            return core::Result<std::optional<uint32_t>>::ok(it->second);
        }

        const auto tex = scene.findTexture(texId);
        if (!tex || tex->isHdr() || !tex->valid()) {
            return core::Result<std::optional<uint32_t>>::ok(std::nullopt);
        }

        // Fast path: embed original PNG/JPEG bytes ONLY when verified strictly from magic bytes
        // and decoded header dimensions matching the texture (never trust encodedMimeType alone).
        const std::string_view verifiedMime = validateConsistentEncodedBytes(*tex);
        const bool useOriginalEncoded =
            (verifiedMime == "image/png" || verifiedMime == "image/jpeg");

        std::vector<uint8_t> encodedPngFallback;
        std::span<const uint8_t> payloadBytes;
        std::string_view mimeType;

        if (useOriginalEncoded) {
            payloadBytes = tex->encodedBytes;
            mimeType = verifiedMime;
        } else {
            auto pngRes = encodeRgba8ToPngBytes(tex->width, tex->height, tex->rgba8, tex->name);
            if (!pngRes) {
                return core::Result<std::optional<uint32_t>>::err(pngRes.error());
            }
            encodedPngFallback = std::move(pngRes).value();
            payloadBytes = encodedPngFallback;
            mimeType = "image/png";
        }

        // Image bufferViews MUST NOT specify a WebGL target.
        auto bvRes = appendBufferView(payloadBytes, std::nullopt);
        if (!bvRes) {
            return core::Result<std::optional<uint32_t>>::err(bvRes.error());
        }

        const std::string safeTexName = sanitizeUtf8(tex->name);

        Json imageJson = Json::object();
        imageJson["bufferView"] = bvRes.value();
        imageJson["mimeType"] = std::string(mimeType);
        if (!safeTexName.empty()) {
            imageJson["name"] = safeTexName;
        }
        const auto imageIndex = static_cast<uint32_t>(m_imagesJson.size());
        m_imagesJson.push_back(std::move(imageJson));

        Json texJson = Json::object();
        texJson["sampler"] = 0u;
        texJson["source"] = imageIndex;
        if (!safeTexName.empty()) {
            texJson["name"] = safeTexName;
        }
        const auto gltfTexIndex = static_cast<uint32_t>(m_texturesJson.size());
        m_texturesJson.push_back(std::move(texJson));

        m_textureCache.emplace(texId, gltfTexIndex);
        result.textures.push_back(GlbTextureMapping{
            .gltfTextureIndex = gltfTexIndex,
            .gltfImageIndex = imageIndex,
            .textureId = texId,
        });
        return core::Result<std::optional<uint32_t>>::ok(gltfTexIndex);
    }

    [[nodiscard]] core::Result<void> exportMaterials(const scene::Scene& scene,
                                                     GlbExportResult& result) {
        result.materials.reserve(scene.materials().size());
        m_materialHasTextures.reserve(scene.materials().size());

        for (const scene::Material& mat : scene.materials()) {
            bool matHasTextures = false;
            Json matJson = Json::object();
            const std::string safeMatName = sanitizeUtf8(mat.name);
            if (!safeMatName.empty()) {
                matJson["name"] = safeMatName;
            }

            // Core pbrMetallicRoughness
            Json pbr = Json::object();
            pbr["baseColorFactor"] = Json::array({
                static_cast<double>(clampFinite(mat.albedo.r, 0.0f, 1.0f, 0.78f)),
                static_cast<double>(clampFinite(mat.albedo.g, 0.0f, 1.0f, 0.78f)),
                static_cast<double>(clampFinite(mat.albedo.b, 0.0f, 1.0f, 0.80f)),
                static_cast<double>(clampFinite(mat.opacity, 0.0f, 1.0f, 1.0f)),
            });
            pbr["metallicFactor"] =
                static_cast<double>(clampFinite(mat.metallic, 0.0f, 1.0f, 0.0f));
            pbr["roughnessFactor"] =
                static_cast<double>(clampFinite(mat.roughness, 0.0f, 1.0f, 0.5f));

            auto albedoTexRes = ensureTexture(scene, mat.albedoTextureId, result);
            if (!albedoTexRes) {
                return core::Result<void>::err(albedoTexRes.error());
            }
            if (albedoTexRes.value().has_value()) {
                Json texInfo = Json::object();
                texInfo["index"] = *albedoTexRes.value();
                pbr["baseColorTexture"] = std::move(texInfo);
                matHasTextures = true;
            }

            auto mrTexRes = ensureTexture(scene, mat.metallicRoughnessTextureId, result);
            if (!mrTexRes) {
                return core::Result<void>::err(mrTexRes.error());
            }
            if (mrTexRes.value().has_value()) {
                Json texInfo = Json::object();
                texInfo["index"] = *mrTexRes.value();
                pbr["metallicRoughnessTexture"] = std::move(texInfo);
                matHasTextures = true;
            }
            matJson["pbrMetallicRoughness"] = std::move(pbr);

            // Alpha compositing mode (glTF 2.0 default is OPAQUE; emit alphaCutoff only for MASK)
            if (mat.alphaMode == scene::AlphaMode::Mask) {
                matJson["alphaMode"] = "MASK";
                matJson["alphaCutoff"] =
                    static_cast<double>(clampFinite(mat.alphaCutoff, 0.0f, 1.0f, 0.5f));
            } else if (mat.alphaMode == scene::AlphaMode::Blend) {
                matJson["alphaMode"] = "BLEND";
            }

            // Normal map
            auto normalTexRes = ensureTexture(scene, mat.normalTextureId, result);
            if (!normalTexRes) {
                return core::Result<void>::err(normalTexRes.error());
            }
            if (normalTexRes.value().has_value()) {
                Json normalTex = Json::object();
                normalTex["index"] = *normalTexRes.value();
                normalTex["scale"] =
                    static_cast<double>(std::max(0.0f, finiteOr(mat.normalStrength, 1.0f)));
                matJson["normalTexture"] = std::move(normalTex);
                matHasTextures = true;
            }

            // Emissive factor & KHR_materials_emissive_strength
            auto emissiveTexRes = ensureTexture(scene, mat.emissiveTextureId, result);
            if (!emissiveTexRes) {
                return core::Result<void>::err(emissiveTexRes.error());
            }

            const glm::vec3 cleanEmission{
                std::max(0.0f, finiteOr(mat.emission.r, 0.0f)),
                std::max(0.0f, finiteOr(mat.emission.g, 0.0f)),
                std::max(0.0f, finiteOr(mat.emission.b, 0.0f)),
            };
            const float cleanStrength = std::max(0.0f, finiteOr(mat.emissiveStrength, 1.0f));
            const float maxEmissiveComp =
                std::max({cleanEmission.r, cleanEmission.g, cleanEmission.b});

            glm::vec3 emissiveFactor = cleanEmission;
            float effectiveEmissiveStrength = cleanStrength;
            if (maxEmissiveComp > 1.0f) {
                // Keep glTF 2.0 emissiveFactor strictly within [0, 1] and fold the scale into
                // KHR_materials_emissive_strength while clamping against float32 overflow (+Inf).
                emissiveFactor = glm::vec3{
                    clampFinite(cleanEmission.r / maxEmissiveComp, 0.0f, 1.0f, 0.0f),
                    clampFinite(cleanEmission.g / maxEmissiveComp, 0.0f, 1.0f, 0.0f),
                    clampFinite(cleanEmission.b / maxEmissiveComp, 0.0f, 1.0f, 0.0f),
                };
                effectiveEmissiveStrength =
                    finiteMulNonNeg(cleanStrength, maxEmissiveComp, cleanStrength);
            }

            const bool hasEmission = (maxEmissiveComp > 0.0f) || emissiveTexRes.value().has_value();
            if (hasEmission) {
                matJson["emissiveFactor"] = Json::array({
                    static_cast<double>(clampFinite(emissiveFactor.r, 0.0f, 1.0f, 0.0f)),
                    static_cast<double>(clampFinite(emissiveFactor.g, 0.0f, 1.0f, 0.0f)),
                    static_cast<double>(clampFinite(emissiveFactor.b, 0.0f, 1.0f, 0.0f)),
                });
            }
            if (emissiveTexRes.value().has_value()) {
                Json texInfo = Json::object();
                texInfo["index"] = *emissiveTexRes.value();
                matJson["emissiveTexture"] = std::move(texInfo);
                matHasTextures = true;
            }

            // Ratified KHR_materials_* extensions (emitted only when active)
            Json matExtensions = Json::object();

            if (hasEmission && std::abs(effectiveEmissiveStrength - 1.0f) > kExtThreshold) {
                Json ext = Json::object();
                ext["emissiveStrength"] =
                    static_cast<double>(std::max(0.0f, finiteOr(effectiveEmissiveStrength, 1.0f)));
                matExtensions["KHR_materials_emissive_strength"] = std::move(ext);
                addExtensionUsed("KHR_materials_emissive_strength");
            }

            const float transmission = clampFinite(mat.transmission, 0.0f, 1.0f, 0.0f);
            if (transmission > kExtThreshold) {
                Json ext = Json::object();
                ext["transmissionFactor"] = static_cast<double>(transmission);
                matExtensions["KHR_materials_transmission"] = std::move(ext);
                addExtensionUsed("KHR_materials_transmission");
            }

            const float ior = std::max(1.0f, finiteOr(mat.ior, 1.5f));
            if (std::abs(ior - 1.5f) > kExtThreshold || transmission > kExtThreshold) {
                Json ext = Json::object();
                ext["ior"] = static_cast<double>(ior);
                matExtensions["KHR_materials_ior"] = std::move(ext);
                addExtensionUsed("KHR_materials_ior");
            }

            const float attenuationDist = finiteOr(mat.volumeAttenuationDistance, 0.0f);
            if (transmission > kExtThreshold && attenuationDist > 0.0f) {
                Json ext = Json::object();
                ext["thicknessFactor"] = 1.0;
                ext["attenuationDistance"] = static_cast<double>(attenuationDist);
                ext["attenuationColor"] = Json::array({
                    static_cast<double>(
                        clampFinite(mat.volumeAttenuationColor.r, 0.0f, 1.0f, 1.0f)),
                    static_cast<double>(
                        clampFinite(mat.volumeAttenuationColor.g, 0.0f, 1.0f, 1.0f)),
                    static_cast<double>(
                        clampFinite(mat.volumeAttenuationColor.b, 0.0f, 1.0f, 1.0f)),
                });
                matExtensions["KHR_materials_volume"] = std::move(ext);
                addExtensionUsed("KHR_materials_volume");
            }

            const float anisotropy = clampFinite(mat.anisotropy, 0.0f, 1.0f, 0.0f);
            if (anisotropy > kExtThreshold) {
                const float rotationRad = clampFiniteDouble(
                    static_cast<double>(finiteOr(mat.anisotropyRotationDeg, 0.0f)) *
                        static_cast<double>(core::kDegToRad),
                    -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), 0.0f);
                Json ext = Json::object();
                ext["anisotropyStrength"] = static_cast<double>(anisotropy);
                ext["anisotropyRotation"] = static_cast<double>(rotationRad);
                matExtensions["KHR_materials_anisotropy"] = std::move(ext);
                addExtensionUsed("KHR_materials_anisotropy");
            }

            const float clearcoat = clampFinite(mat.clearcoat, 0.0f, 1.0f, 0.0f);
            if (clearcoat > kExtThreshold) {
                const float clearcoatRoughness =
                    clampFinite(mat.clearcoatRoughness, 0.0f, 1.0f, 0.05f);
                Json ext = Json::object();
                ext["clearcoatFactor"] = static_cast<double>(clearcoat);
                ext["clearcoatRoughnessFactor"] = static_cast<double>(clearcoatRoughness);
                matExtensions["KHR_materials_clearcoat"] = std::move(ext);
                addExtensionUsed("KHR_materials_clearcoat");
            }

            auto sheenColorTexRes = ensureTexture(scene, mat.sheenColorTextureId, result);
            if (!sheenColorTexRes) {
                return core::Result<void>::err(sheenColorTexRes.error());
            }
            auto sheenRoughTexRes = ensureTexture(scene, mat.sheenRoughnessTextureId, result);
            if (!sheenRoughTexRes) {
                return core::Result<void>::err(sheenRoughTexRes.error());
            }
            const glm::vec3 cleanSheenColor{
                clampFinite(mat.sheenColor.r, 0.0f, 1.0f, 0.0f),
                clampFinite(mat.sheenColor.g, 0.0f, 1.0f, 0.0f),
                clampFinite(mat.sheenColor.b, 0.0f, 1.0f, 0.0f),
            };
            const float maxSheenComp =
                std::max({cleanSheenColor.r, cleanSheenColor.g, cleanSheenColor.b});
            if (maxSheenComp > kExtThreshold || sheenColorTexRes.value().has_value() ||
                sheenRoughTexRes.value().has_value()) {
                const float sheenRoughness = clampFinite(mat.sheenRoughness, 0.01f, 1.0f, 0.5f);
                Json ext = Json::object();
                ext["sheenColorFactor"] = Json::array({
                    static_cast<double>(cleanSheenColor.r),
                    static_cast<double>(cleanSheenColor.g),
                    static_cast<double>(cleanSheenColor.b),
                });
                ext["sheenRoughnessFactor"] = static_cast<double>(sheenRoughness);
                if (sheenColorTexRes.value().has_value()) {
                    Json texInfo = Json::object();
                    texInfo["index"] = *sheenColorTexRes.value();
                    ext["sheenColorTexture"] = std::move(texInfo);
                    matHasTextures = true;
                }
                if (sheenRoughTexRes.value().has_value()) {
                    Json texInfo = Json::object();
                    texInfo["index"] = *sheenRoughTexRes.value();
                    ext["sheenRoughnessTexture"] = std::move(texInfo);
                    matHasTextures = true;
                }
                matExtensions["KHR_materials_sheen"] = std::move(ext);
                addExtensionUsed("KHR_materials_sheen");
            }

            auto iridTexRes = ensureTexture(scene, mat.iridescenceTextureId, result);
            if (!iridTexRes) {
                return core::Result<void>::err(iridTexRes.error());
            }
            auto iridThickTexRes = ensureTexture(scene, mat.iridescenceThicknessTextureId, result);
            if (!iridThickTexRes) {
                return core::Result<void>::err(iridThickTexRes.error());
            }
            const float iridescence = clampFinite(mat.iridescence, 0.0f, 1.0f, 0.0f);
            if (iridescence > kExtThreshold || iridTexRes.value().has_value() ||
                iridThickTexRes.value().has_value()) {
                const float iridescenceIor = clampFinite(mat.iridescenceIor, 1.0f, 3.0f, 1.3f);
                const float iridescenceThicknessMin =
                    clampFinite(mat.iridescenceThicknessMin, 0.0f, 2000.0f, 100.0f);
                const float iridescenceThicknessMax =
                    clampFinite(mat.iridescenceThicknessMax, 0.0f, 2000.0f, 400.0f);
                Json ext = Json::object();
                ext["iridescenceFactor"] = static_cast<double>(iridescence);
                ext["iridescenceIor"] = static_cast<double>(iridescenceIor);
                ext["iridescenceThicknessMinimum"] = static_cast<double>(iridescenceThicknessMin);
                ext["iridescenceThicknessMaximum"] = static_cast<double>(iridescenceThicknessMax);
                if (iridTexRes.value().has_value()) {
                    Json texInfo = Json::object();
                    texInfo["index"] = *iridTexRes.value();
                    ext["iridescenceTexture"] = std::move(texInfo);
                    matHasTextures = true;
                }
                if (iridThickTexRes.value().has_value()) {
                    Json texInfo = Json::object();
                    texInfo["index"] = *iridThickTexRes.value();
                    ext["iridescenceThicknessTexture"] = std::move(texInfo);
                    matHasTextures = true;
                }
                matExtensions["KHR_materials_iridescence"] = std::move(ext);
                addExtensionUsed("KHR_materials_iridescence");
            }

            const float dispersion = clampFinite(mat.dispersion, 0.0f, 5.0f, 0.0f);
            if (dispersion > kExtThreshold) {
                Json ext = Json::object();
                ext["dispersion"] = static_cast<double>(dispersion);
                matExtensions["KHR_materials_dispersion"] = std::move(ext);
                addExtensionUsed("KHR_materials_dispersion");
            }

            if (!matExtensions.empty()) {
                matJson["extensions"] = std::move(matExtensions);
            }

            const auto gltfMatIndex = static_cast<uint32_t>(m_materialsJson.size());
            m_materialsJson.push_back(std::move(matJson));
            m_materialHasTextures.push_back(matHasTextures);
            m_materialIdToIndex.emplace(mat.id, gltfMatIndex);

            result.materials.push_back(GlbMaterialMapping{
                .gltfMaterialIndex = gltfMatIndex,
                .materialId = mat.id,
                .specular = sanitizeVec3(mat.specular, glm::vec3{1.0f}),
                .shininess = finiteOr(mat.shininess, 32.0f),
                .reflectivity = clampFinite(mat.reflectivity, 0.0f, 1.0f, 0.0f),
            });
        }

        return core::Result<void>::ok();
    }

    [[nodiscard]] core::Result<std::optional<GeometryAccessors>>
    ensureGeometryAccessors(const scene::Scene& scene, const GeometryKey& key) {
        if (const auto it = m_geometryCache.find(key); it != m_geometryCache.end()) {
            return core::Result<std::optional<GeometryAccessors>>::ok(it->second);
        }

        if (key.isMesh) {
            const auto mesh = scene.findMesh(core::MeshId{key.idOrPrimitive});
            if (!mesh || mesh->empty()) {
                return core::Result<std::optional<GeometryAccessors>>::ok(std::nullopt);
            }

            const size_t vertCount = mesh->positions.size();
            if (vertCount >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                return core::Result<std::optional<GeometryAccessors>>::err(
                    "TriangleMesh '" + sanitizeUtf8(mesh->name) +
                    "' exceeds glTF 2.0 uint32 vertex index limit");
            }

            // Filter any malformed/out-of-range triangles defensively so cgltf_validate passes.
            std::vector<uint32_t> validIndices;
            validIndices.reserve(mesh->indices.size());
            const size_t triCount = mesh->indices.size() / 3u;
            for (size_t t = 0; t < triCount; ++t) {
                const uint32_t i0 = mesh->indices[t * 3u + 0u];
                const uint32_t i1 = mesh->indices[t * 3u + 1u];
                const uint32_t i2 = mesh->indices[t * 3u + 2u];
                if (i0 < vertCount && i1 < vertCount && i2 < vertCount) {
                    validIndices.push_back(i0);
                    validIndices.push_back(i1);
                    validIndices.push_back(i2);
                }
            }
            if (validIndices.size() < 3u) {
                return core::Result<std::optional<GeometryAccessors>>::ok(std::nullopt);
            }

            GeometryAccessors acc{};
            acc.name = mesh->name.empty() ? std::string("Mesh") : mesh->name;

            auto posRes = addPositionAccessor(mesh->positions);
            if (!posRes) {
                return core::Result<std::optional<GeometryAccessors>>::err(posRes.error());
            }
            acc.positionAccessor = posRes.value();

            if (mesh->normals.size() == vertCount) {
                auto normRes = addNormalAccessor(mesh->normals);
                if (!normRes) {
                    return core::Result<std::optional<GeometryAccessors>>::err(normRes.error());
                }
                acc.normalAccessor = normRes.value();
            }

            if (mesh->hasTexCoords && mesh->texCoords.size() == vertCount) {
                auto uvRes = addTexCoordAccessor(mesh->texCoords);
                if (!uvRes) {
                    return core::Result<std::optional<GeometryAccessors>>::err(uvRes.error());
                }
                acc.texCoordAccessor = uvRes.value();
            }

            if (mesh->hasTangents && mesh->tangents.size() == vertCount &&
                acc.normalAccessor.has_value()) {
                auto tanRes = addTangentAccessor(mesh->tangents, mesh->normals);
                if (!tanRes) {
                    return core::Result<std::optional<GeometryAccessors>>::err(tanRes.error());
                }
                acc.tangentAccessor = tanRes.value();
            }

            auto idxRes = addIndicesAccessor(validIndices);
            if (!idxRes) {
                return core::Result<std::optional<GeometryAccessors>>::err(idxRes.error());
            }
            acc.indicesAccessor = idxRes.value();

            m_geometryCache.emplace(key, acc);
            return core::Result<std::optional<GeometryAccessors>>::ok(acc);
        }

        const auto primitiveType = static_cast<scene::PrimitiveType>(key.idOrPrimitive);
        const ProxyMeshData proxy = generateProxyMeshForPrimitive(primitiveType);
        if (proxy.positions.empty() || proxy.indices.size() < 3u) {
            return core::Result<std::optional<GeometryAccessors>>::ok(std::nullopt);
        }

        GeometryAccessors acc{};
        acc.name = proxy.name;

        auto posRes = addPositionAccessor(proxy.positions);
        if (!posRes) {
            return core::Result<std::optional<GeometryAccessors>>::err(posRes.error());
        }
        acc.positionAccessor = posRes.value();

        auto normRes = addNormalAccessor(proxy.normals);
        if (!normRes) {
            return core::Result<std::optional<GeometryAccessors>>::err(normRes.error());
        }
        acc.normalAccessor = normRes.value();

        auto uvRes = addTexCoordAccessor(proxy.texCoords);
        if (!uvRes) {
            return core::Result<std::optional<GeometryAccessors>>::err(uvRes.error());
        }
        acc.texCoordAccessor = uvRes.value();

        auto idxRes = addIndicesAccessor(proxy.indices);
        if (!idxRes) {
            return core::Result<std::optional<GeometryAccessors>>::err(idxRes.error());
        }
        acc.indicesAccessor = idxRes.value();

        m_geometryCache.emplace(key, acc);
        return core::Result<std::optional<GeometryAccessors>>::ok(acc);
    }

    [[nodiscard]] core::Result<std::optional<uint32_t>>
    ensureMeshVariant(const scene::Scene& scene, const GeometryKey& geomKey,
                      std::optional<uint32_t> gltfMaterialIndex, const GlbExportOptions& options) {
        auto accRes = ensureGeometryAccessors(scene, geomKey);
        if (!accRes) {
            return core::Result<std::optional<uint32_t>>::err(accRes.error());
        }
        if (!accRes.value().has_value()) {
            return core::Result<std::optional<uint32_t>>::ok(std::nullopt);
        }

        const bool materialHasTextures =
            gltfMaterialIndex.has_value() &&
            static_cast<size_t>(*gltfMaterialIndex) < m_materialHasTextures.size() &&
            m_materialHasTextures[*gltfMaterialIndex];

        auto cacheIt = m_geometryCache.find(geomKey);
        if (cacheIt == m_geometryCache.end()) {
            return core::Result<std::optional<uint32_t>>::ok(std::nullopt);
        }
        GeometryAccessors& acc = cacheIt->second;

        std::optional<uint32_t> effectiveMatIndex = gltfMaterialIndex;
        bool useGeneratedTexCoord = false;
        if (!acc.texCoordAccessor.has_value() && materialHasTextures) {
            if (options.archiveMode) {
                // In archive mode, preserve UV-less mesh fidelity (`hasTexCoords == false`) by
                // omitting textured material binding on the glTF primitive; studio.json restores
                // the exact materialId on load while keeping scene.glb validator-clean.
                effectiveMatIndex = std::nullopt;
            } else {
                // In standalone .glb mode, synthesize canonical planar TEXCOORD_0 UVs so textured
                // materials never bind to UV-less primitives (Khronos glTF Validator compliance).
                if (!acc.generatedTexCoordAccessor.has_value() && geomKey.isMesh) {
                    const auto mesh = scene.findMesh(core::MeshId{geomKey.idOrPrimitive});
                    if (mesh && !mesh->positions.empty()) {
                        const std::vector<glm::vec2> planarUvs =
                            generateCanonicalPlanarUvs(mesh->positions);
                        auto uvRes = addTexCoordAccessor(planarUvs);
                        if (!uvRes) {
                            return core::Result<std::optional<uint32_t>>::err(uvRes.error());
                        }
                        acc.generatedTexCoordAccessor = uvRes.value();
                    }
                }
                if (acc.generatedTexCoordAccessor.has_value()) {
                    useGeneratedTexCoord = true;
                } else {
                    effectiveMatIndex = std::nullopt;
                }
            }
        }

        const MeshVariantKey variantKey{
            .geometry = geomKey,
            .hasMaterial = effectiveMatIndex.has_value(),
            .gltfMaterialIndex = effectiveMatIndex.value_or(0u),
            .useGeneratedTexCoord = useGeneratedTexCoord,
        };
        if (const auto it = m_meshVariantCache.find(variantKey); it != m_meshVariantCache.end()) {
            return core::Result<std::optional<uint32_t>>::ok(it->second);
        }

        Json attributes = Json::object();
        attributes["POSITION"] = acc.positionAccessor;
        if (acc.normalAccessor.has_value()) {
            attributes["NORMAL"] = *acc.normalAccessor;
        }
        if (acc.texCoordAccessor.has_value()) {
            attributes["TEXCOORD_0"] = *acc.texCoordAccessor;
        } else if (useGeneratedTexCoord && acc.generatedTexCoordAccessor.has_value()) {
            attributes["TEXCOORD_0"] = *acc.generatedTexCoordAccessor;
        }
        if (acc.tangentAccessor.has_value()) {
            attributes["TANGENT"] = *acc.tangentAccessor;
        }

        Json primitive = Json::object();
        primitive["attributes"] = std::move(attributes);
        primitive["indices"] = acc.indicesAccessor;
        primitive["mode"] = kPrimitiveModeTriangles;
        if (effectiveMatIndex.has_value()) {
            primitive["material"] = *effectiveMatIndex;
        }

        Json primitivesArr = Json::array();
        primitivesArr.push_back(std::move(primitive));

        Json meshJson = Json::object();
        const std::string safeMeshName = sanitizeUtf8(acc.name);
        if (!safeMeshName.empty()) {
            meshJson["name"] = safeMeshName;
        }
        meshJson["primitives"] = std::move(primitivesArr);

        const auto gltfMeshIndex = static_cast<uint32_t>(m_meshesJson.size());
        m_meshesJson.push_back(std::move(meshJson));
        m_meshVariantCache.emplace(variantKey, gltfMeshIndex);
        return core::Result<std::optional<uint32_t>>::ok(gltfMeshIndex);
    }

    [[nodiscard]] std::optional<uint32_t> resolveMaterialIndex(core::MaterialId id) const noexcept {
        if (const auto it = m_materialIdToIndex.find(id); it != m_materialIdToIndex.end()) {
            return it->second;
        }
        if (!m_materialsJson.empty()) {
            return 0u;
        }
        return std::nullopt;
    }

    [[nodiscard]] uint32_t getOrCreateGroupNode(const std::string& groupName) {
        const std::string safeGroupName = sanitizeUtf8(groupName);
        if (const auto it = m_groupNodeCache.find(safeGroupName); it != m_groupNodeCache.end()) {
            return it->second;
        }
        Json groupNode = Json::object();
        groupNode["name"] = safeGroupName;
        groupNode["children"] = Json::array();

        const auto groupNodeIndex = static_cast<uint32_t>(m_nodesJson.size());
        m_nodesJson.push_back(std::move(groupNode));
        m_rootNodes.push_back(groupNodeIndex);
        m_groupNodeCache.emplace(safeGroupName, groupNodeIndex);
        return groupNodeIndex;
    }

    [[nodiscard]] core::Result<void> exportObjects(const scene::Scene& scene,
                                                   const GlbExportOptions& options,
                                                   GlbExportResult& result) {
        result.objects.reserve(scene.objects().size());

        for (const scene::SceneObject& obj : scene.objects()) {
            if (options.skipHiddenObjects && !obj.visible) {
                continue;
            }

            const GeometryKey geomKey =
                (obj.primitive == scene::PrimitiveType::Mesh)
                    ? GeometryKey{.isMesh = true, .idOrPrimitive = obj.meshId.value}
                    : GeometryKey{.isMesh = false,
                                  .idOrPrimitive = static_cast<uint64_t>(obj.primitive)};

            const std::optional<uint32_t> gltfMatIndex = resolveMaterialIndex(obj.materialId);
            auto meshIdxRes = ensureMeshVariant(scene, geomKey, gltfMatIndex, options);
            if (!meshIdxRes) {
                return core::Result<void>::err(meshIdxRes.error());
            }

            // Ensure the parent group node exists before creating the child node so every group
            // node has identity transform and strictly non-empty children.
            std::optional<uint32_t> parentGroupNodeIndex;
            const std::string safeGroupName = sanitizeUtf8(obj.groupName);
            if (!safeGroupName.empty()) {
                parentGroupNodeIndex = getOrCreateGroupNode(safeGroupName);
            }

            const glm::vec3 pos = sanitizeVec3(obj.transform.position, glm::vec3{0.0f});
            const glm::quat rot = safeRotationQuat(obj.transform);
            const glm::vec3 scl = obj.transform.safeScale();

            Json nodeJson = Json::object();
            const std::string safeObjName = sanitizeUtf8(obj.name);
            if (!safeObjName.empty()) {
                nodeJson["name"] = safeObjName;
            }
            if (meshIdxRes.value().has_value()) {
                nodeJson["mesh"] = *meshIdxRes.value();
            }
            nodeJson["translation"] = Json::array({
                static_cast<double>(pos.x),
                static_cast<double>(pos.y),
                static_cast<double>(pos.z),
            });
            nodeJson["rotation"] = quatToGltfJson(rot);
            nodeJson["scale"] = Json::array({
                static_cast<double>(scl.x),
                static_cast<double>(scl.y),
                static_cast<double>(scl.z),
            });

            const auto nodeIndex = static_cast<uint32_t>(m_nodesJson.size());
            m_nodesJson.push_back(std::move(nodeJson));

            if (parentGroupNodeIndex.has_value()) {
                m_nodesJson[*parentGroupNodeIndex]["children"].push_back(nodeIndex);
            } else {
                m_rootNodes.push_back(nodeIndex);
            }

            const bool hasMeshGeometry =
                (obj.primitive != scene::PrimitiveType::Mesh) || meshIdxRes.value().has_value();

            result.objects.push_back(GlbObjectMapping{
                .gltfNodeIndex = nodeIndex,
                .objectId = obj.id,
                .primitive = obj.primitive,
                .meshId = obj.meshId,
                .materialId = obj.materialId,
                .groupName = safeGroupName,
                .visible = obj.visible,
                .hasMeshGeometry = hasMeshGeometry,
            });
        }

        // In archive mode, also embed any unreferenced meshes into glTF `meshes[]` (with no scene
        // node referencing them) so `studio.json` can preserve the complete mesh asset library.
        if (options.archiveMode) {
            for (const auto& mesh : scene.meshes()) {
                if (!mesh || !mesh->id.valid() || mesh->empty()) {
                    continue;
                }
                const GeometryKey geomKey{.isMesh = true, .idOrPrimitive = mesh->id.value};
                if (m_geometryCache.find(geomKey) != m_geometryCache.end()) {
                    continue;
                }
                auto meshIdxRes = ensureMeshVariant(scene, geomKey, std::nullopt, options);
                if (!meshIdxRes) {
                    return core::Result<void>::err(meshIdxRes.error());
                }
                if (meshIdxRes.value().has_value()) {
                    result.unreferencedMeshes.push_back(GlbMeshMapping{
                        .gltfMeshIndex = *meshIdxRes.value(),
                        .meshId = mesh->id,
                    });
                }
            }
        }

        return core::Result<void>::ok();
    }

    void exportCamera(const scene::Scene& scene, GlbExportResult& result) {
        const scene::Camera& cam = scene.renderCamera();
        const std::string camName =
            sanitizeUtf8(scene.renderCameraName().empty() ? std::string("Render Camera")
                                                          : scene.renderCameraName());

        const float rawAspect = scene.renderSettings().aspectRatio();
        const float aspect =
            (std::isfinite(rawAspect) && rawAspect > core::kEpsilon) ? rawAspect : (16.0f / 9.0f);

        // glTF cameras look along local -Z with +Y up: basis columns = (right, orthoUp, -forward).
        const glm::vec3 camRight = safeNormalize(cam.right(), glm::vec3{1.0f, 0.0f, 0.0f});
        const glm::vec3 camUp = safeNormalize(cam.orthoUp(), glm::vec3{0.0f, 1.0f, 0.0f});
        const glm::vec3 camForward = safeNormalize(cam.forward(), glm::vec3{0.0f, 0.0f, -1.0f});
        const glm::vec3 camBack = -camForward;
        const glm::mat3 camRotMat{camRight, camUp, camBack};
        const glm::quat camQuat = glm::normalize(glm::quat_cast(camRotMat));
        glm::vec3 camNodePos = sanitizeVec3(cam.position, glm::vec3{0.0f});

        Json camJson = Json::object();
        camJson["name"] = camName;

        if (cam.projection == scene::ProjectionType::Orthographic) {
            const float ymag =
                (std::isfinite(cam.orthoHalfHeight) && cam.orthoHalfHeight > core::kMinScale)
                    ? cam.orthoHalfHeight
                    : 5.0f;
            const float xmag = std::max(core::kMinScale, finiteMulNonNeg(ymag, aspect, ymag));

            float safeNear = std::isfinite(cam.orthoNear) ? cam.orthoNear : -500.0f;
            float safeFar = std::isfinite(cam.orthoFar) ? cam.orthoFar : 500.0f;
            if (safeNear > safeFar) {
                std::swap(safeNear, safeFar);
            }
            const double rawSpan = static_cast<double>(safeFar) - static_cast<double>(safeNear);
            const double clampedSpan =
                (std::isfinite(rawSpan) && rawSpan >= 1e-3) ? rawSpan : 1000.0;

            float znear = 1e-3f;
            float zfar = 1000.0f;
            if (safeNear < 0.0f) {
                // glTF 2.0 orthographic cameras require znear >= 0 (and zfar > znear). When
                // orthoNear < 0, translate the camera node backward along -forward by |orthoNear|
                // (equivalently +forward * orthoNear) so znear > 0 and zfar = orthoFar - orthoNear
                // match the true world-space orthographic clip frustum.
                const double shiftAlongForward = static_cast<double>(safeNear);
                constexpr float kMaxF = std::numeric_limits<float>::max();
                camNodePos = glm::vec3{
                    clampFiniteDouble(static_cast<double>(camNodePos.x) +
                                          static_cast<double>(camForward.x) * shiftAlongForward,
                                      -kMaxF, kMaxF, camNodePos.x),
                    clampFiniteDouble(static_cast<double>(camNodePos.y) +
                                          static_cast<double>(camForward.y) * shiftAlongForward,
                                      -kMaxF, kMaxF, camNodePos.y),
                    clampFiniteDouble(static_cast<double>(camNodePos.z) +
                                          static_cast<double>(camForward.z) * shiftAlongForward,
                                      -kMaxF, kMaxF, camNodePos.z),
                };
                zfar = clampFiniteDouble(clampedSpan, 1e-3f, kMaxF, 1000.0f);
                znear = std::min(1e-3f, zfar * 0.25f);
            } else {
                const float maxNear = std::numeric_limits<float>::max() * 0.25f;
                znear = std::clamp(safeNear, 1e-4f, maxNear);
                const double minFar =
                    static_cast<double>(znear) + std::max(1e-3, static_cast<double>(znear) * 1e-3);
                const double desiredFar =
                    (std::isfinite(safeFar) && static_cast<double>(safeFar) > minFar)
                        ? static_cast<double>(safeFar)
                        : (static_cast<double>(znear) + clampedSpan);
                zfar = clampFiniteDouble(desiredFar, znear * 1.001f + 1e-3f,
                                         std::numeric_limits<float>::max(), znear + 1000.0f);
            }

            camJson["type"] = "orthographic";
            Json ortho = Json::object();
            ortho["xmag"] = static_cast<double>(xmag);
            ortho["ymag"] = static_cast<double>(ymag);
            ortho["znear"] = static_cast<double>(znear);
            ortho["zfar"] = static_cast<double>(zfar);
            camJson["orthographic"] = std::move(ortho);
        } else {
            const float yfovRad = clampFinite(cam.fovYDeg, 1.0f, 179.0f, 45.0f) * core::kDegToRad;
            const float maxNear = std::numeric_limits<float>::max() * 0.25f;
            const float znear = (std::isfinite(cam.nearPlane) && cam.nearPlane > 1e-4f)
                                    ? std::min(cam.nearPlane, maxNear)
                                    : 0.05f;
            const double minFar =
                static_cast<double>(znear) + std::max(1e-3, static_cast<double>(znear) * 1e-3);
            const double rawFar =
                (std::isfinite(cam.farPlane) && static_cast<double>(cam.farPlane) > minFar)
                    ? static_cast<double>(cam.farPlane)
                    : (static_cast<double>(znear) + 100.0);
            const float zfar = clampFiniteDouble(rawFar, znear * 1.001f + 1e-3f,
                                                 std::numeric_limits<float>::max(), znear + 100.0f);

            camJson["type"] = "perspective";
            Json persp = Json::object();
            persp["aspectRatio"] = static_cast<double>(aspect);
            persp["yfov"] = static_cast<double>(yfovRad);
            persp["znear"] = static_cast<double>(znear);
            persp["zfar"] = static_cast<double>(zfar);
            camJson["perspective"] = std::move(persp);
        }

        const auto cameraIndex = static_cast<uint32_t>(m_camerasJson.size());
        m_camerasJson.push_back(std::move(camJson));

        Json camNode = Json::object();
        camNode["name"] = camName;
        camNode["camera"] = cameraIndex;
        camNode["translation"] = Json::array({
            static_cast<double>(camNodePos.x),
            static_cast<double>(camNodePos.y),
            static_cast<double>(camNodePos.z),
        });
        camNode["rotation"] = quatToGltfJson(camQuat);

        const auto camNodeIndex = static_cast<uint32_t>(m_nodesJson.size());
        m_nodesJson.push_back(std::move(camNode));
        m_rootNodes.push_back(camNodeIndex);
        result.cameraNodeIndex = static_cast<int32_t>(camNodeIndex);
    }

    void exportLights(const scene::Scene& scene, const GlbExportOptions& options,
                      GlbExportResult& result) {
        if (scene.lights().empty()) {
            return;
        }

        result.lights.reserve(scene.lights().size());

        // RaySplitter lights emit along local -Y with local +X right and local +Z up, whereas
        // glTF KHR_lights_punctual lights emit along local -Z. Right-multiplying by Rx(-90 deg)
        // maps local (0, 0, -1) -> worldDirection(), (1, 0, 0) -> worldRight(), and
        // (0, -1, 0) -> worldUp() while remaining a proper det = +1 rotation for all angles.
        const glm::quat kLocalMinusZToMinusY =
            glm::angleAxis(-0.5f * core::kPi, glm::vec3{1.0f, 0.0f, 0.0f});

        for (const scene::Light& light : scene.lights()) {
            if (options.skipDisabledLights && !light.enabled) {
                continue;
            }

            const glm::vec3 cleanColor{
                std::max(0.0f, finiteOr(light.color.r, 1.0f)),
                std::max(0.0f, finiteOr(light.color.g, 1.0f)),
                std::max(0.0f, finiteOr(light.color.b, 1.0f)),
            };
            float effectiveIntensity = std::max(0.0f, finiteOr(light.intensity, 1.0f));
            glm::vec3 gltfColor = cleanColor;
            const float maxColorComp = std::max({cleanColor.r, cleanColor.g, cleanColor.b});
            if (maxColorComp > 1.0f) {
                gltfColor = glm::vec3{
                    clampFinite(cleanColor.r / maxColorComp, 0.0f, 1.0f, 0.0f),
                    clampFinite(cleanColor.g / maxColorComp, 0.0f, 1.0f, 0.0f),
                    clampFinite(cleanColor.b / maxColorComp, 0.0f, 1.0f, 0.0f),
                };
                effectiveIntensity =
                    finiteMulNonNeg(effectiveIntensity, maxColorComp, effectiveIntensity);
            }

            const char* gltfLightType = "point";
            switch (light.type) {
            case scene::LightType::Point:
                gltfLightType = "point";
                break;
            case scene::LightType::Directional:
                gltfLightType = "directional";
                break;
            case scene::LightType::Area:
                // Standard glTF fallback; studio.json restores exact LightType::Area dimensions.
                gltfLightType = "point";
                break;
            }

            const std::string safeLightName = sanitizeUtf8(light.name);

            Json lightJson = Json::object();
            if (!safeLightName.empty()) {
                lightJson["name"] = safeLightName;
            }
            lightJson["type"] = gltfLightType;
            lightJson["color"] = Json::array({
                static_cast<double>(clampFinite(gltfColor.r, 0.0f, 1.0f, 1.0f)),
                static_cast<double>(clampFinite(gltfColor.g, 0.0f, 1.0f, 1.0f)),
                static_cast<double>(clampFinite(gltfColor.b, 0.0f, 1.0f, 1.0f)),
            });
            lightJson["intensity"] =
                static_cast<double>(std::max(0.0f, finiteOr(effectiveIntensity, 1.0f)));

            const auto gltfLightIndex = static_cast<uint32_t>(m_lightsJson.size());
            m_lightsJson.push_back(std::move(lightJson));

            const glm::vec3 pos = sanitizeVec3(light.transform.position, glm::vec3{0.0f});
            const glm::quat lightRot =
                glm::normalize(safeRotationQuat(light.transform) * kLocalMinusZToMinusY);

            Json lightNode = Json::object();
            if (!safeLightName.empty()) {
                lightNode["name"] = safeLightName;
            }
            lightNode["translation"] = Json::array({
                static_cast<double>(pos.x),
                static_cast<double>(pos.y),
                static_cast<double>(pos.z),
            });
            lightNode["rotation"] = quatToGltfJson(lightRot);
            Json punctualRef = Json::object();
            punctualRef["light"] = gltfLightIndex;
            Json nodeExts = Json::object();
            nodeExts["KHR_lights_punctual"] = std::move(punctualRef);
            lightNode["extensions"] = std::move(nodeExts);

            const auto lightNodeIndex = static_cast<uint32_t>(m_nodesJson.size());
            m_nodesJson.push_back(std::move(lightNode));
            m_rootNodes.push_back(lightNodeIndex);

            result.lights.push_back(GlbLightMapping{
                .gltfLightIndex = gltfLightIndex,
                .lightId = light.id,
                .type = light.type,
                .radius = std::max(0.0f, finiteOr(light.radius, 0.0f)),
                .angularRadiusDeg = std::max(0.0f, finiteOr(light.angularRadiusDeg, 0.0f)),
                .width = std::max(core::kMinScale, finiteOr(light.width, 2.0f)),
                .height = std::max(core::kMinScale, finiteOr(light.height, 2.0f)),
                .doubleSided = light.doubleSided,
                .enabled = light.enabled,
            });
        }

        if (!m_lightsJson.empty()) {
            addExtensionUsed("KHR_lights_punctual");
        }
    }

    [[nodiscard]] core::Result<std::vector<uint8_t>> assembleGlb() {
        // Pad BIN chunk to 4-byte boundary before recording buffers[0].byteLength.
        const bool hasBin = !m_binBuffer.empty();
        if (hasBin) {
            padTo4Bytes(m_binBuffer, 0x00u);
            if (m_binBuffer.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                return core::Result<std::vector<uint8_t>>::err(
                    "GLB binary buffer exceeds 4 GiB glTF 2.0 container limit");
            }
        }

        Json asset = Json::object();
        asset["version"] = "2.0";
        asset["generator"] = "RaySplitter";

        Json root = Json::object();
        root["asset"] = std::move(asset);

        Json sceneObj = Json::object();
        sceneObj["name"] = "Scene";
        if (!m_rootNodes.empty()) {
            sceneObj["nodes"] = m_rootNodes;
        }
        Json scenesArr = Json::array();
        scenesArr.push_back(std::move(sceneObj));
        root["scene"] = 0u;
        root["scenes"] = std::move(scenesArr);

        if (!m_nodesJson.empty()) {
            root["nodes"] = std::move(m_nodesJson);
        }
        if (!m_camerasJson.empty()) {
            root["cameras"] = std::move(m_camerasJson);
        }
        if (!m_meshesJson.empty()) {
            root["meshes"] = std::move(m_meshesJson);
        }
        if (!m_materialsJson.empty()) {
            root["materials"] = std::move(m_materialsJson);
        }
        if (!m_texturesJson.empty()) {
            Json sampler = Json::object();
            sampler["magFilter"] = kMagFilterLinear;
            sampler["minFilter"] = kMinFilterLinearMipmapLinear;
            sampler["wrapS"] = kWrapRepeat;
            sampler["wrapT"] = kWrapRepeat;
            Json samplersArr = Json::array();
            samplersArr.push_back(std::move(sampler));
            root["samplers"] = std::move(samplersArr);
            root["images"] = std::move(m_imagesJson);
            root["textures"] = std::move(m_texturesJson);
        }
        if (!m_accessorsJson.empty()) {
            root["accessors"] = std::move(m_accessorsJson);
        }
        if (!m_bufferViewsJson.empty()) {
            root["bufferViews"] = std::move(m_bufferViewsJson);
        }
        if (hasBin) {
            Json bufferObj = Json::object();
            bufferObj["byteLength"] = static_cast<uint32_t>(m_binBuffer.size());
            Json buffersArr = Json::array();
            buffersArr.push_back(std::move(bufferObj));
            root["buffers"] = std::move(buffersArr);
        }
        if (!m_lightsJson.empty()) {
            Json punctual = Json::object();
            punctual["lights"] = std::move(m_lightsJson);
            Json rootExts = Json::object();
            rootExts["KHR_lights_punctual"] = std::move(punctual);
            root["extensions"] = std::move(rootExts);
        }
        if (!m_extensionsUsed.empty()) {
            root["extensionsUsed"] = m_extensionsUsed;
        }

        const std::string jsonStr = dumpJsonSafe(root);
        std::vector<uint8_t> jsonBytes(jsonStr.begin(), jsonStr.end());
        // glTF 2.0 spec requires JSON chunk padding with ASCII space (0x20) to a 4-byte boundary.
        padTo4Bytes(jsonBytes, 0x20u);

        const uint64_t jsonChunkBytes =
            static_cast<uint64_t>(kGlbChunkHeaderBytes) + static_cast<uint64_t>(jsonBytes.size());
        const uint64_t binChunkBytes = hasBin ? (static_cast<uint64_t>(kGlbChunkHeaderBytes) +
                                                 static_cast<uint64_t>(m_binBuffer.size()))
                                              : 0u;
        const uint64_t totalLength =
            static_cast<uint64_t>(kGlbHeaderBytes) + jsonChunkBytes + binChunkBytes;

        if (jsonBytes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            totalLength > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return core::Result<std::vector<uint8_t>>::err(
                "Serialized GLB payload exceeds 4 GiB glTF 2.0 container limit");
        }

        std::vector<uint8_t> glb;
        glb.reserve(static_cast<size_t>(totalLength));

        // 12-byte GLB header
        appendU32Le(glb, kGlbMagic);
        appendU32Le(glb, kGlbVersion);
        appendU32Le(glb, static_cast<uint32_t>(totalLength));

        // JSON chunk
        appendU32Le(glb, static_cast<uint32_t>(jsonBytes.size()));
        appendU32Le(glb, kGlbChunkJson);
        glb.insert(glb.end(), jsonBytes.begin(), jsonBytes.end());

        // BIN chunk (emitted whenever binary buffer is non-empty)
        if (hasBin) {
            appendU32Le(glb, static_cast<uint32_t>(m_binBuffer.size()));
            appendU32Le(glb, kGlbChunkBin);
            glb.insert(glb.end(), m_binBuffer.begin(), m_binBuffer.end());
        }

        return core::Result<std::vector<uint8_t>>::ok(std::move(glb));
    }

    std::vector<uint8_t> m_binBuffer;
    Json m_bufferViewsJson = Json::array();
    Json m_accessorsJson = Json::array();
    Json m_imagesJson = Json::array();
    Json m_texturesJson = Json::array();
    Json m_materialsJson = Json::array();
    Json m_meshesJson = Json::array();
    Json m_nodesJson = Json::array();
    Json m_camerasJson = Json::array();
    Json m_lightsJson = Json::array();
    std::vector<uint32_t> m_rootNodes;
    std::vector<std::string> m_extensionsUsed;

    std::unordered_map<core::TextureId, uint32_t> m_textureCache;
    std::unordered_map<core::MaterialId, uint32_t> m_materialIdToIndex;
    std::vector<bool> m_materialHasTextures;
    std::unordered_map<GeometryKey, GeometryAccessors, GeometryKeyHash> m_geometryCache;
    std::unordered_map<MeshVariantKey, uint32_t, MeshVariantKeyHash> m_meshVariantCache;
    std::unordered_map<std::string, uint32_t> m_groupNodeCache;
};

} // namespace

core::Result<GlbExportResult> serializeSceneToGlb(const scene::Scene& scene,
                                                  const GlbExportOptions& options) {
    try {
        GlbBuilder builder;
        return builder.build(scene, options);
    } catch (const std::exception& ex) {
        return core::Result<GlbExportResult>::err(
            std::string("Failed to serialize scene to GLB: ") + ex.what());
    } catch (...) {
        return core::Result<GlbExportResult>::err("Unknown error serializing scene to GLB");
    }
}

core::Result<void> exportSceneToGlbFile(const scene::Scene& scene,
                                        const std::filesystem::path& path,
                                        const GlbExportOptions& options) {
    try {
        if (path.empty()) {
            return core::Result<void>::err("GLB output path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec) || !path.has_filename()) {
            return core::Result<void>::err("Target GLB path is a directory, not a file: '" +
                                           pathToUtf8Safe(path) + "'");
        }

        auto glbRes = serializeSceneToGlb(scene, options);
        if (!glbRes) {
            return core::Result<void>::err(glbRes.error());
        }

        return atomicWriteFile(path, glbRes.value().glbBytes);
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save GLB file: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving GLB file");
    }
}

} // namespace rs::io
