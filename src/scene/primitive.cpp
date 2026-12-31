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
constexpr float kZeroDirSqEps = 1e-12f;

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
/// catastrophic float32 cancellation when far rays (e.g. orthographic near=-500 on small spheres)
/// intersect near the origin.
[[nodiscard]] LocalHit intersectSphere(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kZeroDirSqEps) {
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

    const glm::vec3 p = ray.at(t);
    const float pLenSq = glm::dot(p, p);
    const glm::vec3 outward =
        (pLenSq > kZeroDirSqEps) ? (p / std::sqrt(pLenSq)) : glm::vec3{0.0f, 1.0f, 0.0f};
    return makeFaceHit(ray, t, outward);
}

[[nodiscard]] bool intersectSphereShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                         bool& outFrontFace) noexcept {
    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kZeroDirSqEps) {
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
        outFrontFace = true; // Entry root of a convex sphere is always front-facing.
        return true;
    }
    const float t1 = tc + dt;
    if (t1 >= tMin && t1 <= tMax) {
        outT = t1;
        outFrontFace = false; // Exit root of a convex sphere is back-facing.
        return true;
    }
    return false;
}

/// Unit box: [-0.5, +0.5]^3 via slab intersection tracking exact entry and exit face normals.
[[nodiscard]] LocalHit intersectBox(const core::Ray& ray, float tMin, float tMax) noexcept {
    if (glm::dot(ray.dir, ray.dir) < kZeroDirSqEps) {
        return {};
    }

    float tEnter = -std::numeric_limits<float>::infinity();
    float tExit = std::numeric_limits<float>::infinity();
    int enterAxis = -1;
    int exitAxis = -1;
    float enterSign = 0.0f;
    float exitSign = 0.0f;

    for (int axis = 0; axis < 3; ++axis) {
        const float originComp = ray.origin[axis];
        const float dirComp = ray.dir[axis];

        if (std::abs(dirComp) < kParallelEps) {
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

/// Unit cylinder: x^2 + z^2 <= 0.25, y in [-0.5, +0.5], capped top and bottom.
[[nodiscard]] LocalHit intersectCylinder(const core::Ray& ray, float tMin, float tMax) noexcept {
    if (glm::dot(ray.dir, ray.dir) < kZeroDirSqEps) {
        return {};
    }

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

    // Cylindrical side wall: (o.x + t*d.x)^2 + (o.z + t*d.z)^2 = R^2.
    const float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > kZeroDirSqEps) {
        const float h = ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z;
        const float c = ray.origin.x * ray.origin.x + ray.origin.z * ray.origin.z - kRadiusSq;
        const float disc = h * h - a * c;
        if (disc >= 0.0f) {
            const float sqrtDisc = std::sqrt(disc);
            const float roots[2] = {(-h - sqrtDisc) / a, (-h + sqrtDisc) / a};
            for (const float t : roots) {
                if (t < tMin || (found ? t >= bestT : t > bestT)) {
                    continue;
                }
                const float y = ray.origin.y + t * ray.dir.y;
                if (y >= -kHalfExtent && y <= kHalfExtent) {
                    const glm::vec3 p = ray.at(t);
                    const glm::vec3 radial{p.x, 0.0f, p.z};
                    const float radialLenSq = glm::dot(radial, radial);
                    const glm::vec3 outward = (radialLenSq > kZeroDirSqEps)
                                                  ? (radial / std::sqrt(radialLenSq))
                                                  : glm::vec3{1.0f, 0.0f, 0.0f};
                    tryCandidate(t, outward);
                }
            }
        }
    }

    // Top (y = +0.5) and bottom (y = -0.5) disk caps.
    if (std::abs(ray.dir.y) > kParallelEps) {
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

/// Unit cone: apex at (0, +0.5, 0), base disk radius 0.5 at y = -0.5 (slope k = R/H = 0.5).
/// Double-nappe equation: x^2 + z^2 = k^2 * (0.5 - y)^2; valid hits satisfy y in [-0.5, +0.5].
[[nodiscard]] LocalHit intersectCone(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kZeroDirSqEps) {
        return {};
    }

    constexpr float kSlope = kRadius / (2.0f * kHalfExtent); // 0.5
    constexpr float kSlopeSq = kSlope * kSlope;              // 0.25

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

    auto testSideRoot = [&](float t) noexcept {
        if (t < tMin || (found ? t >= bestT : t > bestT)) {
            return;
        }
        const glm::vec3 p = ray.at(t);
        // Reject hits on the upper inverted nappe (y > +0.5) or below the base (y < -0.5).
        if (p.y < -kHalfExtent || p.y > kHalfExtent) {
            return;
        }
        // Outward normal from gradient of F = x^2 + z^2 - k^2*(0.5 - y)^2:
        // proportional to (x, k * sqrt(x^2 + z^2), z), perpendicular to the cone slope.
        const float r = std::sqrt(p.x * p.x + p.z * p.z);
        glm::vec3 outward{0.0f, 1.0f, 0.0f};
        if (r > 1e-7f) {
            outward = glm::normalize(glm::vec3{p.x, kSlope * r, p.z});
        }
        tryCandidate(t, outward);
    };

    const float oyFromApex = ray.origin.y - kHalfExtent;
    const float a =
        ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z - kSlopeSq * ray.dir.y * ray.dir.y;
    const float h =
        ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z - kSlopeSq * oyFromApex * ray.dir.y;
    const float c = ray.origin.x * ray.origin.x + ray.origin.z * ray.origin.z -
                    kSlopeSq * oyFromApex * oyFromApex;

    // Scale parallel tolerance by |dir|^2 so large/small unnormalized rays never trip the
    // generatrix-parallel fallback prematurely.
    if (std::abs(a) < kParallelEps * dirLenSq) {
        // Ray is parallel to a cone generatrix; quadratic degenerates to 2*h*t + c = 0.
        if (std::abs(h) > kParallelEps * std::sqrt(dirLenSq)) {
            testSideRoot(-c / (2.0f * h));
        }
    } else {
        const float disc = h * h - a * c;
        if (disc >= 0.0f) {
            const float sqrtDisc = std::sqrt(disc);
            testSideRoot((-h - sqrtDisc) / a);
            testSideRoot((-h + sqrtDisc) / a);
        }
    }

    // Bottom disk cap at y = -0.5 with outward normal (0, -1, 0).
    if (std::abs(ray.dir.y) > kParallelEps) {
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

/// Unit plane: finite quad y = 0, x,z in [-0.5, +0.5], canonical normal (0, +1, 0).
[[nodiscard]] LocalHit intersectPlane(const core::Ray& ray, float tMin, float tMax) noexcept {
    if (std::abs(ray.dir.y) < kParallelEps) {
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
    }
    return {};
}

bool intersectUnitPrimitiveShadow(PrimitiveType type, const core::Ray& localRay, float tMin,
                                  float tMax, float& outT, bool& outFrontFace) noexcept {
    if (tMin > tMax) {
        return false;
    }
    if (type == PrimitiveType::Sphere) {
        return intersectSphereShadow(localRay, tMin, tMax, outT, outFrontFace);
    }
    if (type == PrimitiveType::Plane) {
        if (std::abs(localRay.dir.y) < kParallelEps) {
            return false;
        }
        const float t = -localRay.origin.y / localRay.dir.y;
        if (t < tMin || t > tMax) {
            return false;
        }
        const float x = localRay.origin.x + t * localRay.dir.x;
        const float z = localRay.origin.z + t * localRay.dir.z;
        if (std::abs(x) > kHalfExtent || std::abs(z) > kHalfExtent) {
            return false;
        }
        outT = t;
        outFrontFace = localRay.dir.y < 0.0f;
        return true;
    }
    if (type == PrimitiveType::Box) {
        if (glm::dot(localRay.dir, localRay.dir) < kZeroDirSqEps) {
            return false;
        }
        float tEnter = -std::numeric_limits<float>::infinity();
        float tExit = std::numeric_limits<float>::infinity();
        for (int axis = 0; axis < 3; ++axis) {
            const float o = localRay.origin[axis];
            const float d = localRay.dir[axis];
            if (std::abs(d) < kParallelEps) {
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

    const LocalHit hit = intersectUnitPrimitive(type, localRay, tMin, tMax);
    if (!hit.hit) {
        return false;
    }
    outT = hit.t;
    outFrontFace = hit.frontFace;
    return true;
}

WorldHit intersectTransformedPrimitive(PrimitiveType type, const core::Transform& transform,
                                       const core::Ray& worldRay, float tMin, float tMax) noexcept {
    const glm::mat4 invModel = transform.invModelMatrix();

    // Transform into unit local space and normalize localRay.dir so primitive epsilon checks
    // stay scale-invariant across extreme object scales, rescaling t cleanly back to world space.
    const glm::vec3 localOrigin = glm::vec3{invModel * glm::vec4{worldRay.origin, 1.0f}};
    const glm::vec3 localDirUnnorm = glm::vec3{invModel * glm::vec4{worldRay.dir, 0.0f}};
    const float localDirLen = glm::length(localDirUnnorm);
    if (!std::isfinite(localDirLen) || localDirLen <= 0.0f) {
        return {};
    }

    const core::Ray localRay{localOrigin, localDirUnnorm / localDirLen};
    const float localTMin = std::isfinite(tMin) ? (tMin * localDirLen) : tMin;
    const float localTMax = std::isfinite(tMax) ? (tMax * localDirLen) : tMax;

    const LocalHit localHit = intersectUnitPrimitive(type, localRay, localTMin, localTMax);
    if (!localHit.hit) {
        return {};
    }

    const float worldT = localHit.t / localDirLen;
    if (worldT < tMin || worldT > tMax) {
        return {};
    }

    WorldHit worldHit;
    worldHit.hit = true;
    worldHit.t = worldT;
    worldHit.position = worldRay.at(worldT);
    worldHit.frontFace = localHit.frontFace;

    const glm::vec3 transformedNormal = transform.normalMatrix() * localHit.normal;
    const float normalLenSq = glm::dot(transformedNormal, transformedNormal);
    worldHit.normal = (normalLenSq > kZeroDirSqEps) ? (transformedNormal / std::sqrt(normalLenSq))
                                                    : glm::vec3{0.0f, 1.0f, 0.0f};
    return worldHit;
}

} // namespace rs::scene
