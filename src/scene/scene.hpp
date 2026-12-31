#pragma once

#include "core/ids.hpp"
#include "core/math.hpp"
#include "scene/camera.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace rs::scene {

struct SceneObject {
    core::ObjectId id{};
    std::string name = "Object";
    PrimitiveType primitive = PrimitiveType::Sphere;
    core::Transform transform{};
    core::MaterialId materialId{};
    bool visible = true;

    [[nodiscard]] bool operator==(const SceneObject&) const noexcept = default;
};

struct RenderSettings {
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t samplesPerPixel = 4;
    uint32_t maxDepth = 5;
    glm::vec3 backgroundColor{0.08f, 0.09f, 0.11f};

    // Shading, environment, fog, and tone-mapping controls (persisted with safe v1 defaults)
    bool useSkyGradient = true;
    float ambientStrength = 0.12f;
    bool enableShadows = true;
    bool enableReflections = true;
    bool enableRefractions = true;
    bool enableFog = false;
    float fogDensity = 0.04f;
    glm::vec3 fogColor{0.10f, 0.12f, 0.16f};
    float exposure = 1.0f;
    bool acesToneMap = true;
    uint32_t threadCount = 0; // 0 = auto (hardware_concurrency)

    [[nodiscard]] float aspectRatio() const noexcept {
        return height > 0 ? static_cast<float>(width) / static_cast<float>(height) : 16.0f / 9.0f;
    }

    [[nodiscard]] bool operator==(const RenderSettings&) const noexcept = default;
};

/// Pure-data 3D scene owned by value. Zero GPU or UI dependencies.
/// Cheaply copyable for UndoStack snapshots and Epic 2 immutable render snapshots.
class Scene {
public:
    Scene();

    /// Creates a pleasant starter scene (ground plane, spheres, box, cylinder, cone, key+fill
    /// lights).
    [[nodiscard]] static Scene createDefaultScene();

    // Object CRUD
    core::ObjectId addObject(PrimitiveType primitive, std::string name = {},
                             core::Transform transform = {}, core::MaterialId materialId = {});
    core::ObjectId addObjectWithId(SceneObject object);
    bool removeObject(core::ObjectId id);
    core::ObjectId duplicateObject(core::ObjectId id);

    [[nodiscard]] SceneObject* findObject(core::ObjectId id) noexcept;
    [[nodiscard]] const SceneObject* findObject(core::ObjectId id) const noexcept;
    [[nodiscard]] const std::vector<SceneObject>& objects() const noexcept { return m_objects; }
    [[nodiscard]] std::vector<SceneObject>& objects() noexcept { return m_objects; }

    // Material CRUD
    core::MaterialId addMaterial(Material material);
    core::MaterialId addMaterialWithId(Material material);
    bool removeMaterial(core::MaterialId id);
    [[nodiscard]] Material* findMaterial(core::MaterialId id) noexcept;
    [[nodiscard]] const Material* findMaterial(core::MaterialId id) const noexcept;
    [[nodiscard]] const Material& resolveMaterial(core::MaterialId id) const noexcept;
    [[nodiscard]] const std::vector<Material>& materials() const noexcept { return m_materials; }
    [[nodiscard]] std::vector<Material>& materials() noexcept { return m_materials; }

    // Light CRUD
    core::LightId addLight(LightType type, std::string name = {}, core::Transform transform = {});
    core::LightId addLightWithId(Light light);
    bool removeLight(core::LightId id);
    core::LightId duplicateLight(core::LightId id);

    [[nodiscard]] Light* findLight(core::LightId id) noexcept;
    [[nodiscard]] const Light* findLight(core::LightId id) const noexcept;
    [[nodiscard]] const std::vector<Light>& lights() const noexcept { return m_lights; }
    [[nodiscard]] std::vector<Light>& lights() noexcept { return m_lights; }

    // Render Camera & Settings
    [[nodiscard]] Camera& renderCamera() noexcept { return m_renderCamera; }
    [[nodiscard]] const Camera& renderCamera() const noexcept { return m_renderCamera; }

    [[nodiscard]] RenderSettings& renderSettings() noexcept { return m_renderSettings; }
    [[nodiscard]] const RenderSettings& renderSettings() const noexcept { return m_renderSettings; }

    /// Synchronizes monotonic ID counters above all existing entity IDs (called after
    /// deserialization).
    void syncIdCounters() noexcept;

    [[nodiscard]] bool operator==(const Scene& other) const noexcept;

private:
    std::vector<SceneObject> m_objects;
    std::vector<Material> m_materials;
    std::vector<Light> m_lights;
    Camera m_renderCamera{};
    RenderSettings m_renderSettings{};

    uint64_t m_nextObjectId = 1;
    uint64_t m_nextMaterialId = 1;
    uint64_t m_nextLightId = 1;
};

} // namespace rs::scene
