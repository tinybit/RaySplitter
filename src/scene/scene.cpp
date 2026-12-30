#include "scene/scene.hpp"

#include <algorithm>
#include <utility>

namespace rs::scene {

namespace {

[[nodiscard]] Material makeFallbackMaterial() {
    Material mat;
    mat.id = core::MaterialId{0};
    mat.name = "Fallback Matte";
    mat.albedo = glm::vec3{0.78f, 0.78f, 0.80f};
    mat.roughness = 0.65f;
    return mat;
}

} // namespace

Scene::Scene() {
    Material defaultMat;
    defaultMat.id = core::MaterialId{m_nextMaterialId++};
    defaultMat.name = "Default Matte";
    defaultMat.albedo = glm::vec3{0.78f, 0.78f, 0.80f};
    defaultMat.roughness = 0.65f;
    m_materials.push_back(std::move(defaultMat));
}

Scene Scene::createDefaultScene() {
    Scene scene;

    // Starter materials (linear RGB)
    Material groundMat;
    groundMat.name = "Ground Gray-Blue";
    groundMat.albedo = glm::vec3{0.34f, 0.38f, 0.44f};
    groundMat.specular = glm::vec3{0.25f, 0.27f, 0.30f};
    groundMat.shininess = 16.0f;
    groundMat.roughness = 0.85f;
    const core::MaterialId groundMatId = scene.addMaterial(std::move(groundMat));

    Material glossyRedMat;
    glossyRedMat.name = "Glossy Red-Orange";
    glossyRedMat.albedo = glm::vec3{0.86f, 0.23f, 0.13f};
    glossyRedMat.specular = glm::vec3{1.0f, 0.94f, 0.90f};
    glossyRedMat.shininess = 96.0f;
    glossyRedMat.reflectivity = 0.35f;
    glossyRedMat.roughness = 0.18f;
    const core::MaterialId glossyRedMatId = scene.addMaterial(std::move(glossyRedMat));

    Material metalBlueMat;
    metalBlueMat.name = "Metallic Blue";
    metalBlueMat.albedo = glm::vec3{0.18f, 0.42f, 0.76f};
    metalBlueMat.specular = glm::vec3{0.85f, 0.92f, 1.0f};
    metalBlueMat.shininess = 128.0f;
    metalBlueMat.reflectivity = 0.45f;
    metalBlueMat.metallic = 0.85f;
    metalBlueMat.roughness = 0.22f;
    const core::MaterialId metalBlueMatId = scene.addMaterial(std::move(metalBlueMat));

    Material sageMat;
    sageMat.name = "Sage Green";
    sageMat.albedo = glm::vec3{0.40f, 0.58f, 0.44f};
    sageMat.specular = glm::vec3{0.50f, 0.55f, 0.50f};
    sageMat.shininess = 32.0f;
    sageMat.roughness = 0.55f;
    const core::MaterialId sageMatId = scene.addMaterial(std::move(sageMat));

    Material goldMat;
    goldMat.name = "Warm Gold";
    goldMat.albedo = glm::vec3{0.88f, 0.66f, 0.20f};
    goldMat.specular = glm::vec3{1.0f, 0.88f, 0.52f};
    goldMat.shininess = 110.0f;
    goldMat.reflectivity = 0.50f;
    goldMat.metallic = 0.90f;
    goldMat.roughness = 0.20f;
    const core::MaterialId goldMatId = scene.addMaterial(std::move(goldMat));

    Material glassMat;
    glassMat.name = "Clear Glass";
    glassMat.albedo = glm::vec3{0.96f, 0.98f, 1.0f};
    glassMat.specular = glm::vec3{1.0f, 1.0f, 1.0f};
    glassMat.shininess = 256.0f;
    glassMat.reflectivity = 0.08f;
    glassMat.transmission = 0.85f;
    glassMat.ior = 1.5f;
    glassMat.roughness = 0.04f;
    const core::MaterialId glassMatId = scene.addMaterial(std::move(glassMat));

    // Starter geometry resting cleanly on the y = 0 ground plane (unit height => pos.y = scale.y/2)
    scene.addObject(PrimitiveType::Plane, "Ground Plane",
                    core::Transform{
                        glm::vec3{0.0f, 0.0f, 0.0f},
                        glm::vec3{0.0f},
                        glm::vec3{14.0f, 1.0f, 14.0f},
                    },
                    groundMatId);

    scene.addObject(PrimitiveType::Sphere, "Center Sphere",
                    core::Transform{
                        glm::vec3{0.0f, 0.75f, 0.0f},
                        glm::vec3{0.0f},
                        glm::vec3{1.5f, 1.5f, 1.5f},
                    },
                    glossyRedMatId);

    scene.addObject(PrimitiveType::Box, "Metallic Box",
                    core::Transform{
                        glm::vec3{-1.85f, 0.60f, -0.55f},
                        glm::vec3{0.0f, 28.0f, 0.0f},
                        glm::vec3{1.2f, 1.2f, 1.2f},
                    },
                    metalBlueMatId);

    scene.addObject(PrimitiveType::Cylinder, "Sage Cylinder",
                    core::Transform{
                        glm::vec3{1.75f, 0.70f, -0.75f},
                        glm::vec3{0.0f},
                        glm::vec3{0.95f, 1.4f, 0.95f},
                    },
                    sageMatId);

    scene.addObject(PrimitiveType::Cone, "Gold Cone",
                    core::Transform{
                        glm::vec3{-0.95f, 0.75f, 1.45f},
                        glm::vec3{0.0f},
                        glm::vec3{1.05f, 1.5f, 1.05f},
                    },
                    goldMatId);

    scene.addObject(PrimitiveType::Sphere, "Glass Sphere",
                    core::Transform{
                        glm::vec3{1.25f, 0.50f, 1.35f},
                        glm::vec3{0.0f},
                        glm::vec3{1.0f, 1.0f, 1.0f},
                    },
                    glassMatId);

    // Key point light + subtle cool directional fill light
    const core::LightId keyId = scene.addLight(LightType::Point, "Key Light",
                                               core::Transform{
                                                   glm::vec3{4.0f, 6.0f, 4.0f},
                                                   glm::vec3{0.0f},
                                                   glm::vec3{1.0f},
                                               });
    if (Light* keyLight = scene.findLight(keyId)) {
        keyLight->color = glm::vec3{1.0f, 0.97f, 0.92f};
        keyLight->intensity = 3.5f;
    }

    const core::LightId fillId = scene.addLight(LightType::Directional, "Fill Light",
                                                core::Transform{
                                                    glm::vec3{-4.0f, 5.0f, -2.0f},
                                                    glm::vec3{-35.0f, 0.0f, 25.0f},
                                                    glm::vec3{1.0f},
                                                });
    if (Light* fillLight = scene.findLight(fillId)) {
        fillLight->color = glm::vec3{0.72f, 0.84f, 1.0f};
        fillLight->intensity = 0.85f;
    }

    // Framed render camera looking at the hero cluster
    Camera& cam = scene.renderCamera();
    cam.projection = ProjectionType::Perspective;
    cam.position = glm::vec3{4.5f, 3.2f, 6.2f};
    cam.target = glm::vec3{0.0f, 0.6f, 0.0f};
    cam.up = glm::vec3{0.0f, 1.0f, 0.0f};
    cam.fovYDeg = 42.0f;
    cam.nearPlane = 0.05f;
    cam.farPlane = 500.0f;

    return scene;
}

core::ObjectId Scene::addObject(PrimitiveType primitive, std::string name,
                                core::Transform transform, core::MaterialId materialId) {
    const core::ObjectId id{m_nextObjectId++};
    if (name.empty()) {
        name = std::string{primitiveTypeName(primitive)} + " " + std::to_string(id.value);
    }
    if (!materialId.valid() && !m_materials.empty()) {
        materialId = m_materials.front().id;
    }

    SceneObject object;
    object.id = id;
    object.name = std::move(name);
    object.primitive = primitive;
    object.transform = transform;
    object.materialId = materialId;
    object.visible = true;
    m_objects.push_back(std::move(object));
    return id;
}

core::ObjectId Scene::addObjectWithId(SceneObject object) {
    if (!object.id.valid()) {
        object.id = core::ObjectId{m_nextObjectId++};
    } else if (object.id.value >= m_nextObjectId) {
        m_nextObjectId = object.id.value + 1;
    }

    if (SceneObject* existing = findObject(object.id)) {
        *existing = std::move(object);
        return existing->id;
    }

    const core::ObjectId id = object.id;
    m_objects.push_back(std::move(object));
    return id;
}

bool Scene::removeObject(core::ObjectId id) {
    const auto erased =
        std::erase_if(m_objects, [id](const SceneObject& obj) { return obj.id == id; });
    return erased > 0;
}

core::ObjectId Scene::duplicateObject(core::ObjectId id) {
    const SceneObject* src = findObject(id);
    if (!src) {
        return core::ObjectId{};
    }

    SceneObject copy = *src;
    copy.id = core::ObjectId{m_nextObjectId++};
    copy.name += " Copy";
    copy.transform.position.x += 0.5f;
    const core::ObjectId newId = copy.id;
    m_objects.push_back(std::move(copy));
    return newId;
}

SceneObject* Scene::findObject(core::ObjectId id) noexcept {
    for (SceneObject& obj : m_objects) {
        if (obj.id == id) {
            return &obj;
        }
    }
    return nullptr;
}

const SceneObject* Scene::findObject(core::ObjectId id) const noexcept {
    for (const SceneObject& obj : m_objects) {
        if (obj.id == id) {
            return &obj;
        }
    }
    return nullptr;
}

core::MaterialId Scene::addMaterial(Material material) {
    material.id = core::MaterialId{m_nextMaterialId++};
    if (material.name.empty()) {
        material.name = "Material " + std::to_string(material.id.value);
    }
    const core::MaterialId id = material.id;
    m_materials.push_back(std::move(material));
    return id;
}

core::MaterialId Scene::addMaterialWithId(Material material) {
    if (!material.id.valid()) {
        material.id = core::MaterialId{m_nextMaterialId++};
    } else if (material.id.value >= m_nextMaterialId) {
        m_nextMaterialId = material.id.value + 1;
    }

    if (Material* existing = findMaterial(material.id)) {
        *existing = std::move(material);
        return existing->id;
    }

    const core::MaterialId id = material.id;
    m_materials.push_back(std::move(material));
    return id;
}

bool Scene::removeMaterial(core::MaterialId id) {
    const auto erased =
        std::erase_if(m_materials, [id](const Material& mat) { return mat.id == id; });
    return erased > 0;
}

Material* Scene::findMaterial(core::MaterialId id) noexcept {
    for (Material& mat : m_materials) {
        if (mat.id == id) {
            return &mat;
        }
    }
    return nullptr;
}

const Material* Scene::findMaterial(core::MaterialId id) const noexcept {
    for (const Material& mat : m_materials) {
        if (mat.id == id) {
            return &mat;
        }
    }
    return nullptr;
}

const Material& Scene::resolveMaterial(core::MaterialId id) const noexcept {
    if (const Material* mat = findMaterial(id)) {
        return *mat;
    }
    if (!m_materials.empty()) {
        return m_materials.front();
    }
    static const Material kFallback = makeFallbackMaterial();
    return kFallback;
}

core::LightId Scene::addLight(LightType type, std::string name, core::Transform transform) {
    const core::LightId id{m_nextLightId++};
    if (name.empty()) {
        name = std::string{lightTypeName(type)} + " Light " + std::to_string(id.value);
    }

    Light light;
    light.id = id;
    light.name = std::move(name);
    light.type = type;
    light.transform = transform;
    m_lights.push_back(std::move(light));
    return id;
}

core::LightId Scene::addLightWithId(Light light) {
    if (!light.id.valid()) {
        light.id = core::LightId{m_nextLightId++};
    } else if (light.id.value >= m_nextLightId) {
        m_nextLightId = light.id.value + 1;
    }

    if (Light* existing = findLight(light.id)) {
        *existing = std::move(light);
        return existing->id;
    }

    const core::LightId id = light.id;
    m_lights.push_back(std::move(light));
    return id;
}

bool Scene::removeLight(core::LightId id) {
    const auto erased =
        std::erase_if(m_lights, [id](const Light& light) { return light.id == id; });
    return erased > 0;
}

core::LightId Scene::duplicateLight(core::LightId id) {
    const Light* src = findLight(id);
    if (!src) {
        return core::LightId{};
    }

    Light copy = *src;
    copy.id = core::LightId{m_nextLightId++};
    copy.name += " Copy";
    copy.transform.position.x += 0.5f;
    const core::LightId newId = copy.id;
    m_lights.push_back(std::move(copy));
    return newId;
}

Light* Scene::findLight(core::LightId id) noexcept {
    for (Light& light : m_lights) {
        if (light.id == id) {
            return &light;
        }
    }
    return nullptr;
}

const Light* Scene::findLight(core::LightId id) const noexcept {
    for (const Light& light : m_lights) {
        if (light.id == id) {
            return &light;
        }
    }
    return nullptr;
}

void Scene::syncIdCounters() noexcept {
    uint64_t maxObj = 0;
    for (const SceneObject& obj : m_objects) {
        maxObj = std::max(maxObj, obj.id.value);
    }
    m_nextObjectId = maxObj + 1;

    uint64_t maxMat = 0;
    for (const Material& mat : m_materials) {
        maxMat = std::max(maxMat, mat.id.value);
    }
    m_nextMaterialId = maxMat + 1;

    uint64_t maxLight = 0;
    for (const Light& light : m_lights) {
        maxLight = std::max(maxLight, light.id.value);
    }
    m_nextLightId = maxLight + 1;
}

bool Scene::operator==(const Scene& other) const noexcept {
    return m_objects == other.m_objects && m_materials == other.m_materials &&
           m_lights == other.m_lights && m_renderCamera == other.m_renderCamera &&
           m_renderSettings == other.m_renderSettings;
}

} // namespace rs::scene
