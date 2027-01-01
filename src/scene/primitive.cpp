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
constexpr float kParallelEps = 1e-12f;
constexpr float kMinDirSqEps = 1e-30f; // Allows unnormalized rays across extreme object scales.
constexpr float kZeroNormalSqEps = 1e-30f;

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool isValidRayInterval(const core::Ray& ray, float tMin,
                                             float tMax) noexcept {
    return isFiniteVec3(ray.origin) && isFiniteVec3(ray.dir) && std::isfinite(tMin) &&
           !std::isnan(tMax) && tMin <= tMax;
}

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] inline glm::vec3 safeNormalizeNormal(const glm::vec3& v) noexcept {
    if (!isFiniteVec3(v)) {
        return glm::vec3{0.0f, 1.0f, 0.0f};
    }
    const float lenSq = glm::dot(v, v);
    if (lenSq > kZeroNormalSqEps && std::isfinite(lenSq)) {
        return v / std::sqrt(lenSq);
    }
    const float maxC = maxAbsComponent(v);
    if (maxC > 0.0f && std::isfinite(maxC)) {
        const glm::vec3 scaled = v / maxC;
        const float sLenSq = glm::dot(scaled, scaled);
        if (sLenSq > 0.0f && std::isfinite(sLenSq)) {
            return scaled / std::sqrt(sLenSq);
        }
    }
    return glm::vec3{0.0f, 1.0f, 0.0f};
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
    if (!(q >= 0.0f)) {
        return {};
    }

    const float dt = std::sqrt(q * invA);
    float signedDt = -dt;
    float t = tc - dt;
    if (!std::isfinite(t) || t < tMin || t > tMax) {
        signedDt = dt;
        t = tc + dt;
        if (!std::isfinite(t) || t < tMin || t > tMax) {
            return {};
        }
    }

    // Reconstruct hit point relative to `closest` so far-origin rays (|origin| ~ 2^24) keep full
    // float32 normal precision instead of cancelling origin + tc * dir.
    const glm::vec3 outward = safeNormalizeNormal(closest + signedDt * ray.dir);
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
    if (!(q >= 0.0f)) {
        return false;
    }

    const float dt = std::sqrt(q * invA);
    const float t0 = tc - dt;
    if (std::isfinite(t0) && t0 >= tMin && t0 <= tMax) {
        outT = t0;
        outFrontFace = (dt > 0.0f);
        return true;
    }
    const float t1 = tc + dt;
    if (std::isfinite(t1) && t1 >= tMin && t1 <= tMax) {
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
    if (a > 1e-24f * dirLenSq) {
        const float invA = 1.0f / a;
        const float tc = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) * invA;
        const float cx = ray.origin.x + tc * ray.dir.x;
        const float cz = ray.origin.z + tc * ray.dir.z;
        const float q = kRadiusSq - (cx * cx + cz * cz);
        if (q >= 0.0f) {
            const float dt = std::sqrt(q * invA);
            const float signedDts[2] = {-dt, dt};
            for (const float signedDt : signedDts) {
                const float t = tc + signedDt;
                if (!std::isfinite(t) || t < tMin || (found ? t >= bestT : t > bestT)) {
                    continue;
                }
                const float y = ray.origin.y + t * ray.dir.y;
                if (y >= -kHalfExtent && y <= kHalfExtent) {
                    const float px = cx + signedDt * ray.dir.x;
                    const float pz = cz + signedDt * ray.dir.z;
                    tryCandidate(t, safeNormalizeNormal(glm::vec3{px, 0.0f, pz}));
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
    if (a > 1e-24f * dirLenSq) {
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
                if (!std::isfinite(t) || t < tMin || (found ? t >= bestT : t > bestT)) {
                    continue;
                }
                const float y = ray.origin.y + t * ray.dir.y;
                if (y >= -kHalfExtent && y <= kHalfExtent) {
                    found = true;
                    bestT = t;
                    // Entry root (r == 0) is front-facing when non-tangent; exit root is back.
                    bestFront = (r == 0 && dt > 0.0f);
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
/// Evaluates the indefinite side-wall quadratic and hit-point radial normal in double precision
/// to eliminate float32 cancellation near the apex and for far orthographic rays.
[[nodiscard]] LocalHit intersectCone(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirLenSq = glm::dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !std::isfinite(dirLenSq)) {
        return {};
    }
    const float dirScale = maxAbsComponent(ray.dir);

    constexpr double kSlopeSqD = 0.25;
    constexpr double kConeNormalYD = 0.44721359549995793;     // 1 / sqrt(5)
    constexpr double kConeRadialScaleD = 0.89442719099991586; // 2 / sqrt(5)
    constexpr double kApexRadiusEpsD = 1e-7;
    constexpr double kQuadLinearEpsD = 1e-14;

    bool found = false;
    double bestTd = static_cast<double>(tMax);
    glm::vec3 bestOutward{0.0f, 1.0f, 0.0f};

    auto tryCandidate = [&](double td, const glm::vec3& outward) noexcept {
        if (std::isfinite(td) && td >= static_cast<double>(tMin) &&
            (found ? td < bestTd : td <= bestTd)) {
            found = true;
            bestTd = td;
            bestOutward = outward;
        }
    };

    const double ox = static_cast<double>(ray.origin.x);
    const double oy = static_cast<double>(ray.origin.y);
    const double oyFromApex = oy - 0.5;
    const double oz = static_cast<double>(ray.origin.z);
    const double dx = static_cast<double>(ray.dir.x);
    const double dy = static_cast<double>(ray.dir.y);
    const double dz = static_cast<double>(ray.dir.z);

    auto testSideRoot = [&](double td) noexcept {
        if (!std::isfinite(td) || td < static_cast<double>(tMin) ||
            (found ? td >= bestTd : td > bestTd)) {
            return;
        }
        const double pyD = oy + td * dy;
        if (pyD < -0.5 || pyD > 0.5) {
            return;
        }
        const double pxD = ox + td * dx;
        const double pzD = oz + td * dz;
        const double rD = std::hypot(pxD, pzD);
        glm::vec3 outward{0.0f, 1.0f, 0.0f};
        if (rD > kApexRadiusEpsD) {
            const double invR = kConeRadialScaleD / rD;
            outward = glm::vec3{static_cast<float>(pxD * invR), static_cast<float>(kConeNormalYD),
                                static_cast<float>(pzD * invR)};
        }
        tryCandidate(td, outward);
    };

    const double a = dx * dx + dz * dz - kSlopeSqD * dy * dy;
    const double h = ox * dx + oz * dz - kSlopeSqD * oyFromApex * dy;
    const double c = ox * ox + oz * oz - kSlopeSqD * oyFromApex * oyFromApex;
    const double dirLenSqD = dx * dx + dy * dy + dz * dz;

    if (std::abs(a) <= kQuadLinearEpsD * dirLenSqD) {
        if (std::abs(h) > kQuadLinearEpsD * std::sqrt(dirLenSqD)) {
            testSideRoot(-c / (2.0 * h));
        }
    } else {
        const double disc = h * h - a * c;
        if (disc >= 0.0) {
            const double sqrtDisc = std::sqrt(disc);
            // Citardauq stable quadratic roots preserve both near and far roots cleanly even when
            // `a` is tiny (near-generatrix rays).
            const double q = -h - ((h >= 0.0) ? sqrtDisc : -sqrtDisc);
            if (std::abs(q) > 0.0) {
                testSideRoot(q / a);
                testSideRoot(c / q);
            } else {
                const double root = std::sqrt(std::max(0.0, -c / a));
                testSideRoot(-root);
                testSideRoot(root);
            }
        }
    }

    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const double td = (-0.5 - oy) / dy;
        if (std::isfinite(td) && td >= static_cast<double>(tMin) &&
            (found ? td < bestTd : td <= bestTd)) {
            const double x = ox + td * dx;
            const double z = oz + td * dz;
            if (x * x + z * z <= static_cast<double>(kRadiusSq)) {
                tryCandidate(td, glm::vec3{0.0f, -1.0f, 0.0f});
            }
        }
    }

    if (!found) {
        return {};
    }
    const float bestT = static_cast<float>(bestTd);
    if (!std::isfinite(bestT) || bestT < tMin || bestT > tMax) {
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

    constexpr double kSlopeD = 0.5;
    constexpr double kSlopeSqD = 0.25;
    constexpr double kApexRadiusEpsD = 1e-7;
    constexpr double kQuadLinearEpsD = 1e-14;

    bool found = false;
    double bestTd = static_cast<double>(tMax);
    bool bestFront = true;

    const double ox = static_cast<double>(ray.origin.x);
    const double oy = static_cast<double>(ray.origin.y);
    const double oyFromApex = oy - 0.5;
    const double oz = static_cast<double>(ray.origin.z);
    const double dx = static_cast<double>(ray.dir.x);
    const double dy = static_cast<double>(ray.dir.y);
    const double dz = static_cast<double>(ray.dir.z);

    auto testSideRoot = [&](double td) noexcept {
        if (!std::isfinite(td) || td < static_cast<double>(tMin) ||
            (found ? td >= bestTd : td > bestTd)) {
            return;
        }
        const double pyD = oy + td * dy;
        if (pyD < -0.5 || pyD > 0.5) {
            return;
        }
        const double pxD = ox + td * dx;
        const double pzD = oz + td * dz;
        const double rD = std::hypot(pxD, pzD);
        // Unnormalized outward normal dot ray.dir has identical sign to normalized normal dot dir.
        const double dotOut =
            (rD > kApexRadiusEpsD) ? (dx * pxD + dy * (kSlopeD * rD) + dz * pzD) : dy;
        found = true;
        bestTd = td;
        bestFront = dotOut < 0.0;
    };

    const double a = dx * dx + dz * dz - kSlopeSqD * dy * dy;
    const double h = ox * dx + oz * dz - kSlopeSqD * oyFromApex * dy;
    const double c = ox * ox + oz * oz - kSlopeSqD * oyFromApex * oyFromApex;
    const double dirLenSqD = dx * dx + dy * dy + dz * dz;

    if (std::abs(a) <= kQuadLinearEpsD * dirLenSqD) {
        if (std::abs(h) > kQuadLinearEpsD * std::sqrt(dirLenSqD)) {
            testSideRoot(-c / (2.0 * h));
        }
    } else {
        const double disc = h * h - a * c;
        if (disc >= 0.0) {
            const double sqrtDisc = std::sqrt(disc);
            const double q = -h - ((h >= 0.0) ? sqrtDisc : -sqrtDisc);
            if (std::abs(q) > 0.0) {
                testSideRoot(q / a);
                testSideRoot(c / q);
            } else {
                const double root = std::sqrt(std::max(0.0, -c / a));
                testSideRoot(-root);
                testSideRoot(root);
            }
        }
    }

    if (std::abs(ray.dir.y) > kParallelEps * dirScale) {
        const double td = (-0.5 - oy) / dy;
        if (std::isfinite(td) && td >= static_cast<double>(tMin) &&
            (found ? td < bestTd : td <= bestTd)) {
            const double x = ox + td * dx;
            const double z = oz + td * dz;
            if (x * x + z * z <= static_cast<double>(kRadiusSq)) {
                found = true;
                bestTd = td;
                bestFront = ray.dir.y > 0.0f; // Base cap outward normal is (0, -1, 0).
            }
        }
    }

    if (!found) {
        return false;
    }
    const float bestT = static_cast<float>(bestTd);
    if (!std::isfinite(bestT) || bestT < tMin || bestT > tMax) {
        return false;
    }
    outT = bestT;
    outFrontFace = bestFront;
    return true;
}

/// Unit plane: finite quad y = 0, x,z in [-0.5, +0.5], canonical normal (0, +1, 0).
[[nodiscard]] LocalHit intersectPlane(const core::Ray& ray, float tMin, float tMax) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !std::isfinite(dirScale) ||
        std::abs(ray.dir.y) < kParallelEps * dirScale) {
        return {};
    }
    const float t = -ray.origin.y / ray.dir.y;
    if (!std::isfinite(t) || t < tMin || t > tMax) {
        return {};
    }
    const float x = ray.origin.x + t * ray.dir.x;
    const float z = ray.origin.z + t * ray.dir.z;
    if (!std::isfinite(x) || !std::isfinite(z) || std::abs(x) > kHalfExtent ||
        std::abs(z) > kHalfExtent) {
        return {};
    }
    return makeFaceHit(ray, t, glm::vec3{0.0f, 1.0f, 0.0f});
}

[[nodiscard]] bool intersectPlaneShadow(const core::Ray& ray, float tMin, float tMax, float& outT,
                                        bool& outFrontFace) noexcept {
    const float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !std::isfinite(dirScale) ||
        std::abs(ray.dir.y) < kParallelEps * dirScale) {
        return false;
    }
    const float t = -ray.origin.y / ray.dir.y;
    if (!std::isfinite(t) || t < tMin || t > tMax) {
        return false;
    }
    const float x = ray.origin.x + t * ray.dir.x;
    const float z = ray.origin.z + t * ray.dir.z;
    if (!std::isfinite(x) || !std::isfinite(z) || std::abs(x) > kHalfExtent ||
        std::abs(z) > kHalfExtent) {
        return false;
    }
    outT = t;
    outFrontFace = ray.dir.y < 0.0f;
    return true;
}

} // namespace

LocalHit intersectUnitPrimitive(PrimitiveType type, const core::Ray& localRay, float tMin,
                                float tMax) noexcept {
    if (!isValidRayInterval(localRay, tMin, tMax)) {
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
    if (!isValidRayInterval(localRay, tMin, tMax)) {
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
    if (!isValidRayInterval(worldRay, tMin, tMax)) {
        return {};
    }

    const glm::mat4 invModel = transform.invModelMatrix();

    // Unnormalized local ray preserves the exact world-space t parameter directly (all primitive
    // tolerances are scale-relative), avoiding per-test sqrt and division overhead.
    const glm::vec3 localOrigin = glm::vec3{invModel * glm::vec4{worldRay.origin, 1.0f}};
    const glm::vec3 localDir = glm::vec3{invModel * glm::vec4{worldRay.dir, 0.0f}};
    const core::Ray localRay{localOrigin, localDir};

    const LocalHit localHit = intersectUnitPrimitive(type, localRay, tMin, tMax);
    if (!localHit.hit || !std::isfinite(localHit.t) || localHit.t < tMin || localHit.t > tMax) {
        return {};
    }

    WorldHit worldHit;
    worldHit.hit = true;
    worldHit.t = localHit.t;
    worldHit.position = worldRay.at(localHit.t);
    worldHit.frontFace = localHit.frontFace;

    const glm::vec3 transformedNormal = transform.normalMatrix() * localHit.normal;
    worldHit.normal = safeNormalizeNormal(transformedNormal);
    return worldHit;
}

} // namespace rs::scene
