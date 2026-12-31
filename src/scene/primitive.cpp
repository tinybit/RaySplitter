#include "scene/primitive.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace rs::scene {

namespace {

constexpr float kHalfExtent = 0.5f;
constexpr float kRadius = 0.5f;
constexpr float kRadiusSq = kRadius * kRadius;
constexpr float kParallelEps = 1e-8f;
constexpr float kMinDirSqEps = 1e-30f; // Allows unnormalized rays across extreme object scales.
constexpr float kZeroNormalSqEps = 1e-12f;

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] LocalHit makeFaceHit(const core::Ray& ray, float t,
                                   const glm::vec3& outwardNormal) noexcept {
    LocalHit hit;
    hit.hit = true;
    hit.t = t;
    hit.frontFace = glm::dot(ray.dir, outwardNormal) < 0.0f;
    hit.normal = hit.frontFace ? outwardNormal : -outwardNormal;
    return hit;
}

/// Unit sphere: x^2 + y^2 + z^2 = 0.25 (radius 0.5 centered at origin).
/// Uses Hearn & Baker's closest-approach discriminant (Ray Tracing Gems Ch. 7) to avoid
/// catastrophic float32 cancellation for far rays (e.g. orthographic near=-500 on small spheres)
/// and remains 100% scale-invariant for unnormalized local ray directions.
[[nodiscard]] LocalHit intersectSphere(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kMinDirSqEps || !std::isfinite(a)) {
        return {};
    }
    const float invA = 1.0f / a;
    const float tc = -glm::dot(ray.origin, ray.dir) * invA;
    const glm::vec3 closest = ray.origin + tc * ray.dir;
    const float q = kRadiusSq - glm::dot(closest, closest);
    if (q < 0.0f) {
        return {};
    }

    const float dt = std::sqrt(q * invA);
    float t = tc - dt;
    if (t < tMin || t > tMax) {
        t = tc + dt;
        if (t < tMin || t > tMax) {
            return {};
        }
    }

    // Canonical unit sphere has radius 0.5 centered at origin => outward unit normal is p * 2.
    const glm::vec3 outward = ray.at(t) * 2.0f;
    return makeFaceHit(ray, t, outward);
}

[[nodiscard]] bool intersectSphereShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                         bool& outFrontFace) noexcept {
    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kMinDirSqEps || !std::isfinite(a)) {
        return false;
    }
    const float invA = 1.0f / a;
    const float tc = -glm::dot(ray.origin, ray.dir) * invA;
    const glm::vec3 closest = ray.origin + tc * ray.dir;
    const float q = kRadiusSq - glm::dot(closest, closest);
    if (q < 0.0f) {
        return false;
    }

    const float dt = std::sqrt(q * invA);
    const float t0 = tc - dt;
    if (t0 >= tMin && t0 <= tMax) {
        outT = t0;
        outFrontFace = true;
        return true;
    }
    const float t1 = tc + dt;
    if (t1 >= tMin && t1 <= tMax) {
        outT = t1;
        outFrontFace = false;
        return true;
    }
    return false;
}

/// Unit box: [-0.5, +0.5]^3 via scale-invariant slab intersection tracking exact face normals.
[[nodiscard]] LocalHit intersectBox(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !std::isfinite(dirScale)) {
        return {};
    }
    const float parallelTol = kParallelEps * dirScale;

    float tEnter = -std::numeric_limits<float>::infinity();
    float tExit = std::numeric_limits<float>::infinity();
    int enterAxis = -1;
    int exitAxis = -1;
    float enterSign = 0.0f;
    float exitSign = 0.0f;

    for (int axis = 0; axis < 3; ++axis) {
        const float originComp = ray.origin[axis];
        const float dirComp = ray.dir[axis];

        if (std::abs(dirComp) < parallelTol) {
            if (originComp < -kHalfExtent || originComp > kHalfExtent) {
                return {};
            }
            continue;
        }

        const float invD = 1.0f / dirComp;
        float t0 = (-kHalfExtent - originComp) * invD;
        float t1 = (kHalfExtent - originComp) * invD;
        float nearFaceSign = -1.0f;
        if (t0 > t1) {
            std::swap(t0, t1);
            nearFaceSign = 1.0f;
        }

        if (t0 > tEnter) {
            tEnter = t0;
            enterAxis = axis;
            enterSign = nearFaceSign;
        }
        if (t1 < tExit) {
            tExit = t1;
            exitAxis = axis;
            exitSign = -nearFaceSign;
        }
        if (tEnter > tExit) {
            return {};
        }
    }

    if (tExit < tMin || tEnter > tMax) {
        return {};
    }

    float hitT = 0.0f;
    glm::vec3 outward{0.0f};
    if (tEnter >= tMin && tEnter <= tMax && enterAxis >= 0) {
        hitT = tEnter;
        outward[enterAxis] = enterSign;
    } else if (tExit >= tMin && tExit <= tMax && exitAxis >= 0) {
        hitT = tExit;
        outward[exitAxis] = exitSign;
    } else {
        return {};
    }

    return makeFaceHit(ray, hitT, outward);
}

[[nodiscard]] bool intersectBoxShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                      bool& outFrontFace) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !std::isfinite(dirScale)) {
        return false;
    }
    const float parallelTol = kParallelEps * dirScale;

    float tEnter = -std::numeric_limits<float>::infinity();
    float tExit = std::numeric_limits<float>::infinity();
    for (int axis = 0; axis < 3; ++axis) {
        const float o = ray.origin[axis];
        const float d = ray.dir[axis];
        if (std::abs(d) < parallelTol) {
            if (o < -kHalfExtent || o > kHalfExtent) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / d;
        float t0 = (-kHalfExtent - o) * invD;
        float t1 = (kHalfExtent - o) * invD;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tEnter = std::max(tEnter, t0);
        tExit = std::min(tExit, t1);
        if (tEnter > tExit) {
            return false;
        }
    }
    if (tEnter >= tMin && tEnter <= tMax) {
        outT = tEnter;
        outFrontFace = true;
        return true;
    }
    if (tExit >= tMin && tExit <= tMax) {
        outT = tExit;
        outFrontFace = false;
        return true;
    }
    return false;
}

/// Unit cylinder: x^2 + z^2 <= 0.25, y in [-0.5, +0.5], capped top and bottom.
/// Uses 2D closest-approach discriminant in XZ to prevent far-origin float32 cancellation.
[[nodiscard]] LocalHit intersectCylinder(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !std::isfinite(dirLenSq)) {
        return {};
    }
    const float dirScale = maxAbsComponent(ray.dir);

    bool found = false;
    float bestT = tMax;
    glm::vec3 bestOutward{0.0f, 1.0f, 0.0f};

    auto tryCandidate = [&](float t, const glm::vec3& outward) noexcept {
        if (t >= tMin && (found ? t < bestT : t <= bestT)) {
            found = true;
            bestT = t;
            bestOutward = outward;
        }
    };

    // Cylindrical side wall via 2D XZ closest-approach discriminant.
    const float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > kZeroNormalSqEps * dirLenSq) {
        const float invA = 1.0f / a;
        const float tc = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) * invA;
        const float cx = ray.origin.x + tc * ray.dir.x;
        const float cz = ray.origin.z + tc * ray.dir.z;
        const float q = kRadiusSq - (cx * cx + cz * cz);
        if (q >= 0.0f) {
            const float dt = std::sqrt(q * invA);
            const float roots[2] = {tc - dt, tc + dt};
            for (const float t : roots) {
                if (t < tMin || (found ? t >= bestT : t > bestT)) {
                    continue;
                }
                const float y = ray.origin.y + t * ray.dir.y;
                if (y >= -kHalfExtent && y <= kHalfExtent) {
                    // Canonical unit cylinder has radius 0.5 => radial unit normal is {2x, 0, 2z}.
                    const float px = ray.origin.x + t * ray.dir.x;
                    const float pz = ray.origin.z + t * ray.dir.z;
                    tryCandidate(t, glm::vec3{px * 2.0f, 0.0f, pz * 2.0f});
                }
            }
        }
    }

    // Top (y = +0.5) and bottom (y = -0.5) disk caps.
    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const float capHeights[2] = {-kHalfExtent, kHalfExtent};
        for (const float capY : capHeights) {
            const float t = (capY - ray.origin.y) / ray.dir.y;
            if (t < tMin || (found ? t >= bestT : t > bestT)) {
                continue;
            }
            const float x = ray.origin.x + t * ray.dir.x;
            const float z = ray.origin.z + t * ray.dir.z;
            if (x * x + z * z <= kRadiusSq) {
                const glm::vec3 outward =
                    (capY > 0.0f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{0.0f, -1.0f, 0.0f};
                tryCandidate(t, outward);
            }
        }
    }

    if (!found) {
        return {};
    }
    return makeFaceHit(ray, bestT, bestOutward);
}

[[nodiscard]] bool intersectCylinderShadow(const core::Ray& ray, float tMin, float tMax,
                                           float& outT, bool& outFrontFace) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !std::isfinite(dirLenSq)) {
        return false;
    }
    const float dirScale = maxAbsComponent(ray.dir);

    bool found = false;
    float bestT = tMax;
    bool bestFront = true;

    const float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > kZeroNormalSqEps * dirLenSq) {
        const float invA = 1.0f / a;
        const float tc = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) * invA;
        const float cx = ray.origin.x + tc * ray.dir.x;
        const float cz = ray.origin.z + tc * ray.dir.z;
        const float q = kRadiusSq - (cx * cx + cz * cz);
        if (q >= 0.0f) {
            const float dt = std::sqrt(q * invA);
            const float roots[2] = {tc - dt, tc + dt};
            for (int r = 0; r < 2; ++r) {
                const float t = roots[r];
                if (t < tMin || (found ? t >= bestT : t > bestT)) {
                    continue;
                }
                const float y = ray.origin.y + t * ray.dir.y;
                if (y >= -kHalfExtent && y <= kHalfExtent) {
                    found = true;
                    bestT = t;
                    // Entry root (r == 0) is front-facing; exit root (r == 1) is back-facing.
                    bestFront = (r == 0);
                }
            }
        }
    }

    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const float capHeights[2] = {-kHalfExtent, kHalfExtent};
        for (const float capY : capHeights) {
            const float t = (capY - ray.origin.y) / ray.dir.y;
            if (t < tMin || (found ? t >= bestT : t > bestT)) {
                continue;
            }
            const float x = ray.origin.x + t * ray.dir.x;
            const float z = ray.origin.z + t * ray.dir.z;
            if (x * x + z * z <= kRadiusSq) {
                found = true;
                bestT = t;
                bestFront = (capY * ray.dir.y) < 0.0f;
            }
        }
    }

    if (!found) {
        return false;
    }
    outT = bestT;
    outFrontFace = bestFront;
    return true;
}

/// Unit cone: apex at (0, +0.5, 0), base disk radius 0.5 at y = -0.5 (slope k = R/H = 0.5).
/// Evaluates the indefinite side-wall quadratic in double precision to eliminate float32
/// cancellation for far orthographic rays while staying scale-invariant for unnormalized dirs.
[[nodiscard]] LocalHit intersectCone(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !std::isfinite(dirLenSq)) {
        return {};
    }
    const float dirScale = maxAbsComponent(ray.dir);

    constexpr float kSlope = kRadius / (2.0f * kHalfExtent); // 0.5
    constexpr double kSlopeSqD = 0.25;

    bool found = false;
    float bestT = tMax;
    glm::vec3 bestOutward{0.0f, 1.0f, 0.0f};

    auto tryCandidate = [&](float t, const glm::vec3& outward) noexcept {
        if (t >= tMin && (found ? t < bestT : t <= bestT)) {
            found = true;
            bestT = t;
            bestOutward = outward;
        }
    };

    auto testSideRoot = [&](double td) noexcept {
        const float t = static_cast<float>(td);
        if (t < tMin || (found ? t >= bestT : t > bestT)) {
            return;
        }
        const glm::vec3 p = ray.at(t);
        if (p.y < -kHalfExtent || p.y > kHalfExtent) {
            return;
        }
        // On canonical cone (slope = 0.5), r = 0.5 * (0.5 - y) and |(px, 0.5*r, pz)| = r*sqrt(5)/2,
        // so outward normal = (2 / (r * sqrt(5))) * (px, 0, pz) + (0, 1 / sqrt(5), 0) — zero sqrt!
        constexpr float kConeNormalY = 0.4472135955f;     // 1 / sqrt(5)
        constexpr float kConeRadialScale = 0.8944271910f; // 2 / sqrt(5)
        const float r = kSlope * (kHalfExtent - p.y);
        glm::vec3 outward{0.0f, 1.0f, 0.0f};
        if (r > 1e-6f) {
            const float invRadial = kConeRadialScale / r;
            outward = glm::vec3{p.x * invRadial, kConeNormalY, p.z * invRadial};
        }
        tryCandidate(t, outward);
    };

    const double ox = static_cast<double>(ray.origin.x);
    const double oyFromApex = static_cast<double>(ray.origin.y) - 0.5;
    const double oz = static_cast<double>(ray.origin.z);
    const double dx = static_cast<double>(ray.dir.x);
    const double dy = static_cast<double>(ray.dir.y);
    const double dz = static_cast<double>(ray.dir.z);

    const double a = dx * dx + dz * dz - kSlopeSqD * dy * dy;
    const double h = ox * dx + oz * dz - kSlopeSqD * oyFromApex * dy;
    const double c = ox * ox + oz * oz - kSlopeSqD * oyFromApex * oyFromApex;
    const double dirLenSqD = dx * dx + dy * dy + dz * dz;

    if (std::abs(a) < static_cast<double>(kParallelEps) * dirLenSqD) {
        if (std::abs(h) > static_cast<double>(kParallelEps) * std::sqrt(dirLenSqD)) {
            testSideRoot(-c / (2.0 * h));
        }
    } else {
        const double disc = h * h - a * c;
        if (disc >= 0.0) {
            const double sqrtDisc = std::sqrt(disc);
            testSideRoot((-h - sqrtDisc) / a);
            testSideRoot((-h + sqrtDisc) / a);
        }
    }

    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const float t = (-kHalfExtent - ray.origin.y) / ray.dir.y;
        if (t >= tMin && (found ? t < bestT : t <= bestT)) {
            const float x = ray.origin.x + t * ray.dir.x;
            const float z = ray.origin.z + t * ray.dir.z;
            if (x * x + z * z <= kRadiusSq) {
                tryCandidate(t, glm::vec3{0.0f, -1.0f, 0.0f});
            }
        }
    }

    if (!found) {
        return {};
    }
    return makeFaceHit(ray, bestT, bestOutward);
}

[[nodiscard]] bool intersectConeShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                       bool& outFrontFace) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !std::isfinite(dirLenSq)) {
        return false;
    }
    const float dirScale = maxAbsComponent(ray.dir);

    constexpr float kSlope = kRadius / (2.0f * kHalfExtent); // 0.5
    constexpr double kSlopeSqD = 0.25;

    bool found = false;
    float bestT = tMax;
    bool bestFront = true;

    auto testSideRoot = [&](double td) noexcept {
        const float t = static_cast<float>(td);
        if (t < tMin || (found ? t >= bestT : t > bestT)) {
            return;
        }
        const float py = ray.origin.y + t * ray.dir.y;
        if (py < -kHalfExtent || py > kHalfExtent) {
            return;
        }
        const float px = ray.origin.x + t * ray.dir.x;
        const float pz = ray.origin.z + t * ray.dir.z;
        const float r = std::sqrt(px * px + pz * pz);
        // Unnormalized outward normal dot ray.dir has identical sign to normalized normal dot dir.
        const float dotOut =
            (r > 1e-7f) ? (ray.dir.x * px + ray.dir.y * (kSlope * r) + ray.dir.z * pz) : ray.dir.y;
        found = true;
        bestT = t;
        bestFront = dotOut < 0.0f;
    };

    const double ox = static_cast<double>(ray.origin.x);
    const double oyFromApex = static_cast<double>(ray.origin.y) - 0.5;
    const double oz = static_cast<double>(ray.origin.z);
    const double dx = static_cast<double>(ray.dir.x);
    const double dy = static_cast<double>(ray.dir.y);
    const double dz = static_cast<double>(ray.dir.z);

    const double a = dx * dx + dz * dz - kSlopeSqD * dy * dy;
    const double h = ox * dx + oz * dz - kSlopeSqD * oyFromApex * dy;
    const double c = ox * ox + oz * oz - kSlopeSqD * oyFromApex * oyFromApex;
    const double dirLenSqD = dx * dx + dy * dy + dz * dz;

    if (std::abs(a) < static_cast<double>(kParallelEps) * dirLenSqD) {
        if (std::abs(h) > static_cast<double>(kParallelEps) * std::sqrt(dirLenSqD)) {
            testSideRoot(-c / (2.0 * h));
        }
    } else {
        const double disc = h * h - a * c;
        if (disc >= 0.0) {
            const double sqrtDisc = std::sqrt(disc);
            testSideRoot((-h - sqrtDisc) / a);
            testSideRoot((-h + sqrtDisc) / a);
        }
    }

    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const float t = (-kHalfExtent - ray.origin.y) / ray.dir.y;
        if (t >= tMin && (found ? t < bestT : t <= bestT)) {
            const float x = ray.origin.x + t * ray.dir.x;
            const float z = ray.origin.z + t * ray.dir.z;
            if (x * x + z * z <= kRadiusSq) {
                found = true;
                bestT = t;
                bestFront = ray.dir.y > 0.0f; // Base cap outward normal is (0, -1, 0).
            }
        }
    }

    if (!found) {
        return false;
    }
    outT = bestT;
    outFrontFace = bestFront;
    return true;
}

/// Unit plane: finite quad y = 0, x,z in [-0.5, +0.5], canonical normal (0, +1, 0).
[[nodiscard]] LocalHit intersectPlane(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || std::abs(ray.dir.y) < kParallelEps * dirScale) {
        return {};
    }
    const float t = -ray.origin.y / ray.dir.y;
    if (t < tMin || t > tMax) {
        return {};
    }
    const float x = ray.origin.x + t * ray.dir.x;
    const float z = ray.origin.z + t * ray.dir.z;
    if (std::abs(x) > kHalfExtent || std::abs(z) > kHalfExtent) {
        return {};
    }
    return makeFaceHit(ray, t, glm::vec3{0.0f, 1.0f, 0.0f});
}

[[nodiscard]] bool intersectPlaneShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                        bool& outFrontFace) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || std::abs(ray.dir.y) < kParallelEps * dirScale) {
        return false;
    }
    const float t = -ray.origin.y / ray.dir.y;
    if (t < tMin || t > tMax) {
        return false;
    }
    const float x = ray.origin.x + t * ray.dir.x;
    const float z = ray.origin.z + t * ray.dir.z;
    if (std::abs(x) > kHalfExtent || std::abs(z) > kHalfExtent) {
        return false;
    }
    outT = t;
    outFrontFace = ray.dir.y < 0.0f;
    return true;
}

} // namespace

LocalHit intersectUnitPrimitive(PrimitiveType type, const core::Ray& localRay, float tMin,
                                float tMax) noexcept {
    if (tMin > tMax) {
        return {};
    }
    switch (type) {
    case PrimitiveType::Sphere:
        return intersectSphere(localRay, tMin, tMax);
    case PrimitiveType::Box:
        return intersectBox(localRay, tMin, tMax);
    case PrimitiveType::Cylinder:
        return intersectCylinder(localRay, tMin, tMax);
    case PrimitiveType::Cone:
        return intersectCone(localRay, tMin, tMax);
    case PrimitiveType::Plane:
        return intersectPlane(localRay, tMin, tMax);
    case PrimitiveType::Mesh:
        return {};
    }
    return {};
}

bool intersectUnitPrimitiveShadow(PrimitiveType type, const core::Ray& localRay, float tMin,
                                  float tMax, float& outT, bool& outFrontFace) noexcept {
    if (tMin > tMax) {
        return false;
    }
    switch (type) {
    case PrimitiveType::Sphere:
        return intersectSphereShadow(localRay, tMin, tMax, outT, outFrontFace);
    case PrimitiveType::Box:
        return intersectBoxShadow(localRay, tMin, tMax, outT, outFrontFace);
    case PrimitiveType::Cylinder:
        return intersectCylinderShadow(localRay, tMin, tMax, outT, outFrontFace);
    case PrimitiveType::Cone:
        return intersectConeShadow(localRay, tMin, tMax, outT, outFrontFace);
    case PrimitiveType::Plane:
        return intersectPlaneShadow(localRay, tMin, tMax, outT, outFrontFace);
    case PrimitiveType::Mesh:
        return false;
    }
    return false;
}

WorldHit intersectTransformedPrimitive(PrimitiveType type, const core::Transform& transform,
                                       const core::Ray& worldRay, float tMin, float tMax) noexcept {
    const glm::mat4 invModel = transform.invModelMatrix();

    // Unnormalized local ray preserves the exact world-space t parameter directly (all primitive
    // tolerances are scale-relative), avoiding per-test sqrt and division overhead.
    const glm::vec3 localOrigin = glm::vec3{invModel * glm::vec4{worldRay.origin, 1.0f}};
    const glm::vec3 localDir = glm::vec3{invModel * glm::vec4{worldRay.dir, 0.0f}};
    const core::Ray localRay{localOrigin, localDir};

    const LocalHit localHit = intersectUnitPrimitive(type, localRay, tMin, tMax);
    if (!localHit.hit || localHit.t < tMin || localHit.t > tMax) {
        return {};
    }

    WorldHit worldHit;
    worldHit.hit = true;
    worldHit.t = localHit.t;
    worldHit.position = worldRay.at(localHit.t);
    worldHit.frontFace = localHit.frontFace;

    const glm::vec3 transformedNormal = transform.normalMatrix() * localHit.normal;
    const float normalLenSq = glm::dot(transformedNormal, transformedNormal);
    worldHit.normal = (normalLenSq > kZeroNormalSqEps)
                          ? (transformedNormal / std::sqrt(normalLenSq))
                          : glm::vec3{0.0f, 1.0f, 0.0f};
    return worldHit;
}

} // namespace rs::scene
