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
};

[[nodiscard]] constexpr std::string_view lightTypeName(LightType type) noexcept {
    switch (type) {
    case LightType::Point:
        return "Point";
    case LightType::Directional:
        return "Directional";
    }
    return "Point";
}

/// Scene light source. For Directional lights, direction is derived by rotating (0, -1, 0)
/// by `transform.rotationQuat()`, allowing intuitive gizmo rotation in the editor.
struct Light {
    core::LightId id{};
    std::string name = "Light";
    LightType type = LightType::Point;
    core::Transform transform{};
    glm::vec3 color{1.0f, 0.98f, 0.95f};
    float intensity = 2.0f;
    bool enabled = true;

    [[nodiscard]] glm::vec3 worldDirection() const noexcept {
        return glm::normalize(transform.rotationQuat() * glm::vec3{0.0f, -1.0f, 0.0f});
    }

    [[nodiscard]] bool operator==(const Light&) const noexcept = default;
};

} // namespace rs::scene
