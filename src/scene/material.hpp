#pragma once

#include "core/ids.hpp"

#include <glm/glm.hpp>
#include <string>

namespace rs::scene {

/// Forward-compatible material definition.
/// Linear RGB colors throughout; supports Epic 2 Phong/Whitted and Epic 3-4 glTF PBR parameters.
struct Material {
    core::MaterialId id{};
    std::string name = "Material";

    // Base surface properties (linear RGB)
    glm::vec3 albedo{0.78f, 0.78f, 0.80f};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;

    // Whitted reflection / refraction
    float reflectivity = 0.0f;
    float transmission = 0.0f;
    float ior = 1.5f;
    glm::vec3 emission{0.0f};

    // PBR extensions preserved across serialization for Epic 3-4
    float metallic = 0.0f;
    float roughness = 0.5f;

    // Epic 3 surface texture asset slots (invalid TextureId = unset / constant factor only)
    core::TextureId albedoTextureId{};
    core::TextureId normalTextureId{};
    core::TextureId metallicRoughnessTextureId{};
    core::TextureId emissiveTextureId{};
    float normalStrength = 1.0f;

    [[nodiscard]] bool operator==(const Material&) const noexcept = default;
};

} // namespace rs::scene
