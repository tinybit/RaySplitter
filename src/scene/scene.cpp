#include "scene/scene.hpp"

#include <algorithm>
#include <limits>
#include <unordered_set>
#include <utility>

namespace rs::scene {

namespace {

constexpr uint64_t kMaxEntityId = std::numeric_limits<uint64_t>::max();

[[nodiscard]] uint64_t saturatingNextId(uint64_t id) noexcept {
    return (id < kMaxEntityId) ? (id + 1u) : kMaxEntityId;
}

template <typename ExistsFn>
[[nodiscard]] uint64_t allocateUniqueId(uint64_t& counter, ExistsFn&& existsFn) noexcept {
    if (counter == 0u) {
        counter = 1u;
    }
    if (!existsFn(counter)) {
        const uint64_t chosen = counter;
        if (counter < kMaxEntityId) {
            ++counter;
        }
        return chosen;
    }
    // Fallback when counter saturated at UINT64_MAX or collided with an explicitly injected ID:
    // scan monotonically from 1 for the lowest unused non-zero ID.
    for (uint64_t candidate = 1u; candidate < kMaxEntityId; ++candidate) {
        if (!existsFn(candidate)) {
            counter = saturatingNextId(candidate);
            return candidate;
        }
    }
    return 0u;
}

[[nodiscard]] Material makeFallbackMaterial() {
    Material mat;
    mat.id = core::MaterialId{0};
    mat.name = "Fallback Matte";
    mat.albedo = glm::vec3{0.78f, 0.78f, 0.80f};
    mat.roughness = 0.65f;
    return mat;
}

[[nodiscard]] bool meshesEqual(const std::shared_ptr<const TriangleMesh>& a,
                               const std::shared_ptr<const TriangleMesh>& b) noexcept {
    if (a == b) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    return a->id == b->id && a->name == b->name && a->sourcePath == b->sourcePath &&
           a->sourceSubmeshIndex == b->sourceSubmeshIndex && a->hasTexCoords == b->hasTexCoords &&
           a->hasTangents == b->hasTangents && a->positions == b->positions &&
           a->normals == b->normals && a->texCoords == b->texCoords && a->tangents == b->tangents &&
           a->indices == b->indices;
}

[[nodiscard]] bool texturesEqual(const std::shared_ptr<const Texture>& a,
                                 const std::shared_ptr<const Texture>& b) noexcept {
    if (a == b) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    return *a == *b;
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
        keyLight->intensity = 55.0f;
        keyLight->radius = 0.75f; // Pleasant studio soft-shadow penumbra in Path Tracer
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
        fillLight->angularRadiusDeg = 6.0f; // Soft cool sky-fill shadow edge in Path Tracer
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
    const core::ObjectId id{allocateUniqueId(m_nextObjectId, [this](uint64_t v) noexcept {
        return findObject(core::ObjectId{v}) != nullptr;
    })};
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

core::ObjectId Scene::addMeshObject(core::MeshId meshId, std::string name,
                                    core::Transform transform, core::MaterialId materialId) {
    const core::ObjectId id{allocateUniqueId(m_nextObjectId, [this](uint64_t v) noexcept {
        return findObject(core::ObjectId{v}) != nullptr;
    })};
    if (name.empty()) {
        if (const auto mesh = findMesh(meshId); mesh && !mesh->name.empty()) {
            name = mesh->name + " " + std::to_string(id.value);
        } else {
            name = std::string{primitiveTypeName(PrimitiveType::Mesh)} + " " +
                   std::to_string(id.value);
        }
    }
    if (!materialId.valid() && !m_materials.empty()) {
        materialId = m_materials.front().id;
    }

    SceneObject object;
    object.id = id;
    object.name = std::move(name);
    object.primitive = PrimitiveType::Mesh;
    object.meshId = meshId;
    object.transform = transform;
    object.materialId = materialId;
    object.visible = true;
    m_objects.push_back(std::move(object));
    return id;
}

core::ObjectId Scene::addObjectWithId(SceneObject object) {
    if (!object.id.valid()) {
        object.id = core::ObjectId{allocateUniqueId(m_nextObjectId, [this](uint64_t v) noexcept {
            return findObject(core::ObjectId{v}) != nullptr;
        })};
    } else if (object.id.value >= m_nextObjectId) {
        m_nextObjectId = saturatingNextId(object.id.value);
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

    // Preserves primitive & meshId cleanly for zero-copy mesh instancing.
    SceneObject copy = *src;
    copy.id = core::ObjectId{allocateUniqueId(m_nextObjectId, [this](uint64_t v) noexcept {
        return findObject(core::ObjectId{v}) != nullptr;
    })};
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

core::MeshId Scene::addMesh(TriangleMesh mesh) {
    if ((mesh.blas.empty() || mesh.blas4.empty()) && !mesh.empty()) {
        mesh.finalize();
    }
    mesh.id = core::MeshId{allocateUniqueId(m_nextMeshId, [this](uint64_t v) noexcept {
        return findMesh(core::MeshId{v}) != nullptr;
    })};
    if (mesh.name.empty()) {
        mesh.name = "Mesh " + std::to_string(mesh.id.value);
    }
    const core::MeshId id = mesh.id;
    m_meshes.push_back(std::make_shared<const TriangleMesh>(std::move(mesh)));
    return id;
}

core::MeshId Scene::addMeshWithId(std::shared_ptr<const TriangleMesh> mesh) {
    if (!mesh) {
        return core::MeshId{};
    }
    if (!mesh->id.valid() || ((mesh->blas.empty() || mesh->blas4.empty()) && !mesh->empty())) {
        TriangleMesh copy = *mesh;
        if ((copy.blas.empty() || copy.blas4.empty()) && !copy.empty()) {
            copy.finalize();
        }
        if (!copy.id.valid()) {
            copy.id = core::MeshId{allocateUniqueId(m_nextMeshId, [this](uint64_t v) noexcept {
                return findMesh(core::MeshId{v}) != nullptr;
            })};
        }
        mesh = std::make_shared<const TriangleMesh>(std::move(copy));
    }
    if (mesh->id.value >= m_nextMeshId) {
        m_nextMeshId = saturatingNextId(mesh->id.value);
    }

    const core::MeshId id = mesh->id;
    for (auto& existing : m_meshes) {
        if (existing && existing->id == id) {
            existing = std::move(mesh);
            return id;
        }
    }
    m_meshes.push_back(std::move(mesh));
    return id;
}

bool Scene::removeMesh(core::MeshId id) {
    const auto erased =
        std::erase_if(m_meshes, [id](const std::shared_ptr<const TriangleMesh>& mesh) {
            return mesh && mesh->id == id;
        });
    if (erased > 0) {
        // Scrub dangling mesh references so a future mesh cannot hijack removed IDs.
        for (SceneObject& obj : m_objects) {
            if (obj.meshId == id) {
                obj.meshId = core::MeshId{};
            }
        }
    }
    return erased > 0;
}

std::shared_ptr<const TriangleMesh> Scene::findMesh(core::MeshId id) const noexcept {
    if (!id.valid()) {
        return nullptr;
    }
    for (const auto& mesh : m_meshes) {
        if (mesh && mesh->id == id) {
            return mesh;
        }
    }
    return nullptr;
}

core::TextureId Scene::addTexture(Texture texture) {
    texture.id = core::TextureId{allocateUniqueId(m_nextTextureId, [this](uint64_t v) noexcept {
        return findTexture(core::TextureId{v}) != nullptr;
    })};
    if (texture.name.empty()) {
        texture.name = "Texture " + std::to_string(texture.id.value);
    }
    const core::TextureId id = texture.id;
    m_textures.push_back(std::make_shared<const Texture>(std::move(texture)));
    return id;
}

core::TextureId Scene::addTextureWithId(std::shared_ptr<const Texture> texture) {
    if (!texture) {
        return core::TextureId{};
    }
    if (!texture->id.valid()) {
        Texture copy = *texture;
        copy.id = core::TextureId{allocateUniqueId(m_nextTextureId, [this](uint64_t v) noexcept {
            return findTexture(core::TextureId{v}) != nullptr;
        })};
        texture = std::make_shared<const Texture>(std::move(copy));
    }
    if (texture->id.value >= m_nextTextureId) {
        m_nextTextureId = saturatingNextId(texture->id.value);
    }

    const core::TextureId id = texture->id;
    for (auto& existing : m_textures) {
        if (existing && existing->id == id) {
            existing = std::move(texture);
            return id;
        }
    }
    m_textures.push_back(std::move(texture));
    return id;
}

bool Scene::removeTexture(core::TextureId id) {
    const auto erased = std::erase_if(m_textures, [id](const std::shared_ptr<const Texture>& tex) {
        return tex && tex->id == id;
    });
    if (erased > 0) {
        // Scrub dangling texture references on every material and environment slot.
        for (Material& mat : m_materials) {
            if (mat.albedoTextureId == id) {
                mat.albedoTextureId = core::TextureId{};
            }
            if (mat.normalTextureId == id) {
                mat.normalTextureId = core::TextureId{};
            }
            if (mat.metallicRoughnessTextureId == id) {
                mat.metallicRoughnessTextureId = core::TextureId{};
            }
            if (mat.emissiveTextureId == id) {
                mat.emissiveTextureId = core::TextureId{};
            }
            if (mat.sheenColorTextureId == id) {
                mat.sheenColorTextureId = core::TextureId{};
            }
            if (mat.sheenRoughnessTextureId == id) {
                mat.sheenRoughnessTextureId = core::TextureId{};
            }
            if (mat.iridescenceTextureId == id) {
                mat.iridescenceTextureId = core::TextureId{};
            }
            if (mat.iridescenceThicknessTextureId == id) {
                mat.iridescenceThicknessTextureId = core::TextureId{};
            }
        }
        if (m_renderSettings.environmentTextureId == id) {
            m_renderSettings.environmentTextureId = core::TextureId{};
        }
    }
    return erased > 0;
}

std::shared_ptr<const Texture> Scene::findTexture(core::TextureId id) const noexcept {
    if (!id.valid()) {
        return nullptr;
    }
    for (const auto& tex : m_textures) {
        if (tex && tex->id == id) {
            return tex;
        }
    }
    return nullptr;
}

core::MaterialId Scene::addMaterial(Material material) {
    material.id = core::MaterialId{allocateUniqueId(m_nextMaterialId, [this](uint64_t v) noexcept {
        return findMaterial(core::MaterialId{v}) != nullptr;
    })};
    if (material.name.empty()) {
        material.name = "Material " + std::to_string(material.id.value);
    }
    const core::MaterialId id = material.id;
    m_materials.push_back(std::move(material));
    return id;
}

core::MaterialId Scene::addMaterialWithId(Material material) {
    if (!material.id.valid()) {
        material.id =
            core::MaterialId{allocateUniqueId(m_nextMaterialId, [this](uint64_t v) noexcept {
                return findMaterial(core::MaterialId{v}) != nullptr;
            })};
    } else if (material.id.value >= m_nextMaterialId) {
        m_nextMaterialId = saturatingNextId(material.id.value);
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
    if (erased > 0) {
        const core::MaterialId fallbackMatId =
            !m_materials.empty() ? m_materials.front().id : core::MaterialId{};
        for (SceneObject& obj : m_objects) {
            if (obj.materialId == id) {
                obj.materialId = fallbackMatId;
            }
        }
    }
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
    const core::LightId id{allocateUniqueId(m_nextLightId, [this](uint64_t v) noexcept {
        return findLight(core::LightId{v}) != nullptr;
    })};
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
        light.id = core::LightId{allocateUniqueId(m_nextLightId, [this](uint64_t v) noexcept {
            return findLight(core::LightId{v}) != nullptr;
        })};
    } else if (light.id.value >= m_nextLightId) {
        m_nextLightId = saturatingNextId(light.id.value);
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
    copy.id = core::LightId{allocateUniqueId(m_nextLightId, [this](uint64_t v) noexcept {
        return findLight(core::LightId{v}) != nullptr;
    })};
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
    m_nextObjectId = std::max(m_nextObjectId, saturatingNextId(maxObj));

    uint64_t maxMat = 0;
    for (const Material& mat : m_materials) {
        maxMat = std::max(maxMat, mat.id.value);
    }
    for (const SceneObject& obj : m_objects) {
        maxMat = std::max(maxMat, obj.materialId.value);
    }
    m_nextMaterialId = std::max(m_nextMaterialId, saturatingNextId(maxMat));

    uint64_t maxLight = 0;
    for (const Light& light : m_lights) {
        maxLight = std::max(maxLight, light.id.value);
    }
    m_nextLightId = std::max(m_nextLightId, saturatingNextId(maxLight));

    uint64_t maxMesh = 0;
    for (const auto& mesh : m_meshes) {
        if (mesh) {
            maxMesh = std::max(maxMesh, mesh->id.value);
        }
    }
    for (const SceneObject& obj : m_objects) {
        maxMesh = std::max(maxMesh, obj.meshId.value);
    }
    m_nextMeshId = std::max(m_nextMeshId, saturatingNextId(maxMesh));

    uint64_t maxTexture = 0;
    for (const auto& tex : m_textures) {
        if (tex) {
            maxTexture = std::max(maxTexture, tex->id.value);
        }
    }
    for (const Material& mat : m_materials) {
        maxTexture =
            std::max({maxTexture, mat.albedoTextureId.value, mat.normalTextureId.value,
                      mat.metallicRoughnessTextureId.value, mat.emissiveTextureId.value,
                      mat.sheenColorTextureId.value, mat.sheenRoughnessTextureId.value,
                      mat.iridescenceTextureId.value, mat.iridescenceThicknessTextureId.value});
    }
    maxTexture = std::max(maxTexture, m_renderSettings.environmentTextureId.value);
    m_nextTextureId = std::max(m_nextTextureId, saturatingNextId(maxTexture));
}

void Scene::raiseIdCountersFrom(const Scene& other) noexcept {
    m_nextObjectId = std::max(m_nextObjectId, other.m_nextObjectId);
    m_nextMaterialId = std::max(m_nextMaterialId, other.m_nextMaterialId);
    m_nextLightId = std::max(m_nextLightId, other.m_nextLightId);
    m_nextMeshId = std::max(m_nextMeshId, other.m_nextMeshId);
    m_nextTextureId = std::max(m_nextTextureId, other.m_nextTextureId);
}

size_t Scene::pruneUnreferencedAssets() {
    std::unordered_set<uint64_t> usedMeshes;
    usedMeshes.reserve(m_objects.size());
    for (const SceneObject& obj : m_objects) {
        if (obj.primitive == PrimitiveType::Mesh && obj.meshId.valid()) {
            usedMeshes.insert(obj.meshId.value);
        }
    }

    std::unordered_set<uint64_t> usedTextures;
    usedTextures.reserve(m_materials.size() * 8u + 1u);
    for (const Material& mat : m_materials) {
        if (mat.albedoTextureId.valid()) {
            usedTextures.insert(mat.albedoTextureId.value);
        }
        if (mat.normalTextureId.valid()) {
            usedTextures.insert(mat.normalTextureId.value);
        }
        if (mat.metallicRoughnessTextureId.valid()) {
            usedTextures.insert(mat.metallicRoughnessTextureId.value);
        }
        if (mat.emissiveTextureId.valid()) {
            usedTextures.insert(mat.emissiveTextureId.value);
        }
        if (mat.sheenColorTextureId.valid()) {
            usedTextures.insert(mat.sheenColorTextureId.value);
        }
        if (mat.sheenRoughnessTextureId.valid()) {
            usedTextures.insert(mat.sheenRoughnessTextureId.value);
        }
        if (mat.iridescenceTextureId.valid()) {
            usedTextures.insert(mat.iridescenceTextureId.value);
        }
        if (mat.iridescenceThicknessTextureId.valid()) {
            usedTextures.insert(mat.iridescenceThicknessTextureId.value);
        }
    }
    if (m_renderSettings.environmentTextureId.valid()) {
        usedTextures.insert(m_renderSettings.environmentTextureId.value);
    }

    const size_t removedMeshes =
        std::erase_if(m_meshes, [&usedMeshes](const std::shared_ptr<const TriangleMesh>& mesh) {
            return !mesh || !usedMeshes.contains(mesh->id.value);
        });
    const size_t removedTextures =
        std::erase_if(m_textures, [&usedTextures](const std::shared_ptr<const Texture>& tex) {
            return !tex || !usedTextures.contains(tex->id.value);
        });
    return removedMeshes + removedTextures;
}

bool Scene::operator==(const Scene& other) const noexcept {
    if (m_meshes.size() != other.m_meshes.size() || m_textures.size() != other.m_textures.size()) {
        return false;
    }
    if (m_objects != other.m_objects || m_materials != other.m_materials ||
        m_lights != other.m_lights || m_renderCamera != other.m_renderCamera ||
        m_renderCameraName != other.m_renderCameraName ||
        m_renderSettings != other.m_renderSettings) {
        return false;
    }
    for (size_t i = 0; i < m_meshes.size(); ++i) {
        if (!meshesEqual(m_meshes[i], other.m_meshes[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < m_textures.size(); ++i) {
        if (!texturesEqual(m_textures[i], other.m_textures[i])) {
            return false;
        }
    }
    return true;
}

} // namespace rs::scene
