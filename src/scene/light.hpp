#pragma once

#include "core/ids.hpp"
#include "core/math.hpp"

#include <glm/glm.hpp>
#include <string>
#include <string_view>

namespace rs::scene {

enum class LightType {
    Point,
    Directional,
    Area, // Rectangular physical softbox emitter (Epic 4 soft shadows & MIS)
};

[[nodiscard]] constexpr std::string_view lightTypeName(LightType type) noexcept {
    switch (type) {
    case LightType::Point:
        return "Point";
    case LightType::Directional:
        return "Directional";
    case LightType::Area:
        return "Area";
    }
    return "Point";
}

/// Physical scene light source.
/// - Point: emits omnidirectionally from `transform.position` (`radius > 0` gives soft spherical
///   shadows in the Path Tracer).
/// - Directional: emits along `worldDirection()` = rotated `(0, -1, 0)` (`angularRadiusDeg > 0`
///   gives realistic solar-disk soft shadows in the Path Tracer).
/// - Area: rectangular emitter centered at `transform.position` with extent `width` along
///   `worldRight()` and `height` along `worldUp()`, emitting along `worldDirection()`.
struct Light {
    core::LightId id{};
    std::string name = "Light";
    LightType type = LightType::Point;
    core::Transform transform{};
    glm::vec3 color{1.0f, 0.98f, 0.95f};
    float intensity = 2.0f;
    bool enabled = true;

    // Epic 4 physical soft-shadow & Area Light parameters (optional in legacy JSON)
    float radius = 0.0f;           // Point light emitter sphere radius in meters (0 = sharp)
    float angularRadiusDeg = 0.0f; // Directional light solar-disk half-angle in degrees (0 = sharp)
    float width = 2.0f;            // Area light width along worldRight() in meters
    float height = 2.0f;           // Area light height along worldUp() in meters
    bool doubleSided = false;      // Area light emits from both front and back faces when true

    [[nodiscard]] glm::vec3 worldDirection() const noexcept {
        return glm::normalize(transform.rotationQuat() * glm::vec3{0.0f, -1.0f, 0.0f});
    }

    [[nodiscard]] glm::vec3 worldRight() const noexcept {
        return glm::normalize(transform.rotationQuat() * glm::vec3{1.0f, 0.0f, 0.0f});
    }

    [[nodiscard]] glm::vec3 worldUp() const noexcept {
        return glm::normalize(transform.rotationQuat() * glm::vec3{0.0f, 0.0f, 1.0f});
    }

    [[nodiscard]] bool operator==(const Light&) const noexcept = default;
};

} // namespace rs::scene
