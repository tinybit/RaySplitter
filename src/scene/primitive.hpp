#pragma once

#include "core/math.hpp"

#include <glm/glm.hpp>
#include <string_view>

namespace rs::scene {

/// Canonical analytic primitive types centered at the origin with unit local extent:
/// - Sphere:   radius 0.5
/// - Box:      [-0.5, +0.5]^3
/// - Cylinder: radius 0.5, y in [-0.5, +0.5], capped top and bottom
/// - Cone:     base radius 0.5 at y = -0.5, apex at y = +0.5, capped base
/// - Plane:    finite quad x,z in [-0.5, +0.5] at y = 0, normal +Y
enum class PrimitiveType {
    Sphere,
    Box,
    Cylinder,
    Cone,
    Plane,
    Mesh,
};

[[nodiscard]] constexpr std::string_view primitiveTypeName(PrimitiveType type) noexcept {
    switch (type) {
    case PrimitiveType::Sphere:
        return "Sphere";
    case PrimitiveType::Box:
        return "Box";
    case PrimitiveType::Cylinder:
        return "Cylinder";
    case PrimitiveType::Cone:
        return "Cone";
    case PrimitiveType::Plane:
        return "Plane";
    case PrimitiveType::Mesh:
        return "Mesh";
    }
    return "Sphere";
}

struct LocalHit {
    bool hit = false;
    float t = 0.0f;
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    bool frontFace = true;
};

/// Intersects a ray in canonical unit local space against the specified primitive.
/// Local ray direction does NOT need to be normalized; returned `t` matches `localRay.at(t)`.
[[nodiscard]] LocalHit intersectUnitPrimitive(PrimitiveType type, const core::Ray& localRay,
                                              float tMin, float tMax) noexcept;

/// Fast shadow-only intersection in canonical unit local space that skips computing normalized
/// surface normals. Returns true on a valid hit in [tMin, tMax] and outputs `outT` and
/// `outFrontFace` (for transmissive entry-face checks).
[[nodiscard]] bool intersectUnitPrimitiveShadow(PrimitiveType type, const core::Ray& localRay,
                                                float tMin, float tMax, float& outT,
                                                bool& outFrontFace) noexcept;

struct WorldHit {
    bool hit = false;
    float t = 0.0f;
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    bool frontFace = true;
};

/// Transforms a world-space ray into canonical unit space, intersects the primitive,
/// and transforms the hit point and normal (via normalMatrix) back to world space.
[[nodiscard]] WorldHit intersectTransformedPrimitive(PrimitiveType type,
                                                     const core::Transform& transform,
                                                     const core::Ray& worldRay, float tMin,
                                                     float tMax) noexcept;

} // namespace rs::scene
