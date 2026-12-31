#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// Shared Host <-> GPU Packed Structures (strictly 16-byte aligned float4/uint)
// -----------------------------------------------------------------------------

struct GpuObject {
    float4 invRow0;       // xyz = invLinear row 0, w = invTranslation.x
    float4 invRow1;       // xyz = invLinear row 1, w = invTranslation.y
    float4 invRow2;       // xyz = invLinear row 2, w = invTranslation.z
    float4 normRow0;      // xyz = normalMatrix row 0
    float4 normRow1;      // xyz = normalMatrix row 1
    float4 normRow2;      // xyz = normalMatrix row 2
    float4 aabbMin;       // xyz = world AABB min
    float4 aabbMax;       // xyz = world AABB max
    float4 albedoRefl;    // rgb = albedo, w = reflectivity
    float4 specShininess; // rgb = specular, w = shininess
    float4 emissionTrans; // rgb = emission, w = transmission
    float4 matParams;     // x = metallic, y = ior, z = as_type<float>(primitiveType), w = 0
};

struct GpuLight {
    float4 posOrDir; // xyz = position (Point) or dirToLight (Directional), w = type (0=Point, 1=Dir)
    float4 radiance; // rgb = max(color, 0) * intensity
};

struct GpuBvhNode {
    float4 boundsMinAndChild; // xyz = boundsMin, w = as_type<float>(firstOrRightChild)
    float4 boundsMaxAndCount; // xyz = boundsMax, w = as_type<float>(primitiveCount)
};

struct GpuRenderParams {
    uint width;
    uint height;
    uint stripY;
    uint stripHeight;

    uint spp;
    uint maxDepth;
    uint samplePattern; // 0=R2, 1=Stratified, 2=UniformGrid, 3=Random
    uint filterType;    // 0=Mitchell, 1=BlackmanHarris, 2=Gaussian, 3=Tent, 4=Box

    float filterRadius;
    uint adaptiveActive;
    uint minAdaptiveSamples;
    float adaptiveThreshold;

    uint showSampleHeatmap;
    uint dofActive;
    float aperture;
    float focusDistance;

    uint isPerspective;
    uint gridDim;
    uint useSkyGradient;
    uint enableShadows;

    uint enableReflections;
    uint enableRefractions;
    uint enableFog;
    uint acesToneMap;

    float fogDensity;
    float ambientStrength;
    float exposure;
    uint objectCount;

    uint lightCount;
    uint useBvh;
    uint hasTransmissiveObjects;
    uint directResolve; // 1 = resolve directly in trace pass; 0 = preview + final filter pass

    float4 backgroundColor;
    float4 fogColor;
    float4 camOrigin;
    float4 camForward;
    float4 camRight;
    float4 camUp;
    float4 camTopLeft;
    float4 camStepU;
    float4 camStepV;
};

struct GpuCounters {
    atomic_uint stripRays;
    atomic_uint stripSamples;
};

// -----------------------------------------------------------------------------
// Constants & Primitive IDs (matching rs::scene::PrimitiveType)
// -----------------------------------------------------------------------------

constant uint kPrimSphere = 0u;
constant uint kPrimBox = 1u;
constant uint kPrimCylinder = 2u;
constant uint kPrimCone = 3u;
constant uint kPrimPlane = 4u;

constant uint kPatternR2 = 0u;
constant uint kPatternStratified = 1u;
constant uint kPatternUniformGrid = 2u;
constant uint kPatternRandom = 3u;

constant uint kFilterMitchell = 0u;
constant uint kFilterBlackmanHarris = 1u;
constant uint kFilterGaussian = 2u;
constant uint kFilterTent = 3u;
constant uint kFilterBox = 4u;

constant float kBaseRayBias = 1e-4f;
constant float kZeroNormalSqEps = 1e-12f;
constant float kUnitBoxSlabEps = 1e-4f;
constant float kRobustExitPad = 1.00000024f;
constant float kMaxSampleRadiance = 1e6f;
constant float kMinThroughput = 1e-3f;
constant int kMaxGlassShadowInterfaces = 4;
constant uint kLensSeedOffset = 9973u;
constant float kPi = 3.14159265358979323846f;

// -----------------------------------------------------------------------------
// Deterministic Hash, R2 Quasi-Random, Stratified, UniformGrid, DoF Disk
// -----------------------------------------------------------------------------

static inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float uintToUnitFloat(uint h) {
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

static inline float2 r2Subpixel(uint index, float2 pixelShift) {
    // Plastic constant g = 1.32471795724474602596, a1 = 1/g, a2 = 1/g^2
    const float kAlpha1 = 0.7548776662466927f;
    const float kAlpha2 = 0.5698402909980532f;
    float idx = float(index + 1u);
    float u = fract(pixelShift.x + idx * kAlpha1);
    float v = fract(pixelShift.y + idx * kAlpha2);
    return float2(u, v);
}

static inline float2 generatePixelSample(uint pattern, uint px, uint py, uint sampleIdx,
                                         uint gridDim, float2 cpShift, uint pixelHash) {
    if (pattern == kPatternR2) {
        return r2Subpixel(sampleIdx, cpShift);
    }
    if (pattern == kPatternStratified) {
        uint totalCells = gridDim * gridDim;
        uint cell = sampleIdx % totalCells;
        uint gx = cell % gridDim;
        uint gy = cell / gridDim;
        uint h0 = pcgHash(pixelHash ^ (sampleIdx * 0x9E3779B9u + 0xA511E9B3u));
        uint h1 = pcgHash(h0 ^ 0x63D83595u);
        float invDim = 1.0f / float(gridDim);
        return float2((float(gx) + uintToUnitFloat(h0)) * invDim,
                      (float(gy) + uintToUnitFloat(h1)) * invDim);
    }
    if (pattern == kPatternUniformGrid) {
        uint totalCells = gridDim * gridDim;
        uint cell = sampleIdx % totalCells;
        uint gx = cell % gridDim;
        uint gy = cell / gridDim;
        float invDim = 1.0f / float(gridDim);
        return float2((float(gx) + 0.5f) * invDim, (float(gy) + 0.5f) * invDim);
    }
    // Random
    uint h0 = pcgHash(pixelHash ^ (sampleIdx * 0x85EBCA6Bu + 0xC2B2AE35u));
    uint h1 = pcgHash(h0 ^ 0x27D4EB2Fu);
    return float2(uintToUnitFloat(h0), uintToUnitFloat(h1));
}

static inline float2 sampleConcentricDisk(float2 u) {
    float2 offset = 2.0f * u - float2(1.0f);
    if (offset.x == 0.0f && offset.y == 0.0f) {
        return float2(0.0f);
    }
    float r;
    float theta;
    if (abs(offset.x) > abs(offset.y)) {
        r = offset.x;
        theta = (kPi * 0.25f) * (offset.y / offset.x);
    } else {
        r = offset.y;
        theta = (kPi * 0.5f) - (kPi * 0.25f) * (offset.x / offset.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// -----------------------------------------------------------------------------
// Ray + AABB Slab Helper
// -----------------------------------------------------------------------------

struct Ray {
    float3 origin;
    float3 dir;
};

struct RaySlabData {
    float3 origin;
    float3 invDir;
    uint zeroAxisMask;
};

static inline RaySlabData makeRaySlabData(Ray ray) {
    RaySlabData s;
    s.origin = ray.origin;
    s.zeroAxisMask = 0u;

    if (abs(ray.dir.x) < 1e-8f) {
        s.zeroAxisMask |= 1u;
        s.invDir.x = 0.0f;
    } else {
        s.invDir.x = 1.0f / ray.dir.x;
    }

    if (abs(ray.dir.y) < 1e-8f) {
        s.zeroAxisMask |= 2u;
        s.invDir.y = 0.0f;
    } else {
        s.invDir.y = 1.0f / ray.dir.y;
    }

    if (abs(ray.dir.z) < 1e-8f) {
        s.zeroAxisMask |= 4u;
        s.invDir.z = 0.0f;
    } else {
        s.invDir.z = 1.0f / ray.dir.z;
    }
    return s;
}

static inline bool intersectAabb(RaySlabData slab, float3 bMin, float3 bMax, float tMin,
                                 float tMax, thread float& outTNear) {
    if (slab.zeroAxisMask == 0u) {
        float3 t0 = (bMin - slab.origin) * slab.invDir;
        float3 t1 = (bMax - slab.origin) * slab.invDir;
        float3 tSmall = min(t0, t1);
        float3 tBig = max(t0, t1);
        float tEnter = max(tMin, max(tSmall.x, max(tSmall.y, tSmall.z)));
        float tExit = min(tMax, min(tBig.x, min(tBig.y, tBig.z)));
        outTNear = tEnter;
        return tEnter <= tExit * kRobustExitPad;
    }

    float tEnter = tMin;
    float tExit = tMax;
    for (int axis = 0; axis < 3; ++axis) {
        if ((slab.zeroAxisMask & (1u << axis)) != 0u) {
            if (slab.origin[axis] < bMin[axis] || slab.origin[axis] > bMax[axis]) {
                return false;
            }
            continue;
        }
        float t0 = (bMin[axis] - slab.origin[axis]) * slab.invDir[axis];
        float t1 = (bMax[axis] - slab.origin[axis]) * slab.invDir[axis];
        tEnter = max(tEnter, min(t0, t1));
        tExit = min(tExit, max(t0, t1));
        if (tEnter > tExit * kRobustExitPad) {
            return false;
        }
    }
    outTNear = tEnter;
    return tEnter <= tExit * kRobustExitPad;
}

// -----------------------------------------------------------------------------
// Canonical Unit Primitive Intersectors (Exact Scale-Invariant Unnormalized Ray)
// -----------------------------------------------------------------------------

static inline bool intersectUnitSphere(Ray ray, float tMin, float tMax, thread float& outT,
                                       thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq <= 1e-24f) {
        return false;
    }
    float tClosest = -dot(ray.origin, ray.dir) / dirLenSq;
    float3 closest = ray.origin + ray.dir * tClosest;
    float d2 = dot(closest, closest);
    if (d2 > kR2) {
        return false;
    }
    float halfT = sqrt(max(0.0f, (kR2 - d2) / dirLenSq));
    float t = tClosest - halfT;
    if (t < tMin || t > tMax) {
        t = tClosest + halfT;
        if (t < tMin || t > tMax) {
            return false;
        }
    }
    // Canonical unit sphere has radius 0.5 => outward unit normal is p * 2.0f (zero sqrt).
    float3 outward = (ray.origin + ray.dir * t) * 2.0f;
    outFrontFace = dot(ray.dir, outward) < 0.0f;
    outNormal = outFrontFace ? outward : -outward;
    outT = t;
    return true;
}

static inline bool intersectUnitBox(Ray ray, float tMin, float tMax, thread float& outT,
                                    thread float3& outNormal, thread bool& outFrontFace) {
    float tEnter = tMin;
    float tExit = tMax;
    int hitAxis = -1;
    float hitSign = 1.0f;

    for (int axis = 0; axis < 3; ++axis) {
        float o = ray.origin[axis];
        float d = ray.dir[axis];
        if (abs(d) < 1e-12f) {
            if (o < -0.5f || o > 0.5f) {
                return false;
            }
            continue;
        }
        float invD = 1.0f / d;
        float t0 = (-0.5f - o) * invD;
        float t1 = (0.5f - o) * invD;
        float s0 = -1.0f;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
            s0 = 1.0f;
        }
        if (t0 > tEnter) {
            tEnter = t0;
            hitAxis = axis;
            hitSign = s0;
        }
        tExit = min(tExit, t1);
        if (tEnter > tExit) {
            return false;
        }
    }

    bool inside = (hitAxis < 0);
    float t = inside ? tExit : tEnter;
    if (t < tMin || t > tMax) {
        return false;
    }

    float3 outward = float3(0.0f);
    if (!inside) {
        outward[hitAxis] = hitSign;
    } else {
        float3 p = ray.origin + ray.dir * t;
        float ax = abs(p.x);
        float ay = abs(p.y);
        float az = abs(p.z);
        if (ax >= ay && ax >= az) {
            outward = float3(p.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
        } else if (ay >= az) {
            outward = float3(0.0f, p.y >= 0.0f ? 1.0f : -1.0f, 0.0f);
        } else {
            outward = float3(0.0f, 0.0f, p.z >= 0.0f ? 1.0f : -1.0f);
        }
    }
    outFrontFace = !inside;
    outNormal = outFrontFace ? outward : -outward;
    outT = t;
    return true;
}

static inline bool intersectUnitCylinder(Ray ray, float tMin, float tMax, thread float& outT,
                                         thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

    // Side wall via 2D XZ closest-approach (cancellation-free at far ray origins).
    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > 1e-18f) {
        float tClosest = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) / a;
        float cx = ray.origin.x + ray.dir.x * tClosest;
        float cz = ray.origin.z + ray.dir.z * tClosest;
        float d2 = cx * cx + cz * cz;
        if (d2 <= kR2) {
            float halfT = sqrt(max(0.0f, (kR2 - d2) / a));
            float candidates[2] = {tClosest - halfT, tClosest + halfT};
            for (int i = 0; i < 2; ++i) {
                float t = candidates[i];
                if (t >= tMin && t < bestT) {
                    float y = ray.origin.y + ray.dir.y * t;
                    if (y >= -0.5f && y <= 0.5f) {
                        bestT = t;
                        hit = true;
                        float x = ray.origin.x + ray.dir.x * t;
                        float z = ray.origin.z + ray.dir.z * t;
                        bestOutward = float3(x * 2.0f, 0.0f, z * 2.0f);
                    }
                }
            }
        }
    }

    // Top (+0.5) and bottom (-0.5) disk caps
    if (abs(ray.dir.y) > 1e-12f) {
        float invDy = 1.0f / ray.dir.y;
        float capYs[2] = {-0.5f, 0.5f};
        for (int i = 0; i < 2; ++i) {
            float capY = capYs[i];
            float t = (capY - ray.origin.y) * invDy;
            if (t >= tMin && t < bestT) {
                float x = ray.origin.x + ray.dir.x * t;
                float z = ray.origin.z + ray.dir.z * t;
                if (x * x + z * z <= kR2 + kUnitBoxSlabEps) {
                    bestT = t;
                    hit = true;
                    bestOutward = float3(0.0f, capY > 0.0f ? 1.0f : -1.0f, 0.0f);
                }
            }
        }
    }

    if (!hit) {
        return false;
    }
    outFrontFace = dot(ray.dir, bestOutward) < 0.0f;
    outNormal = outFrontFace ? bestOutward : -bestOutward;
    outT = bestT;
    return true;
}

static inline bool intersectUnitCone(Ray ray, float tMin, float tMax, thread float& outT,
                                     thread float3& outNormal, thread bool& outFrontFace) {
    // Canonical unit cone: apex at (0, +0.5, 0), base at y = -0.5, base radius = 0.5.
    // Equation: x^2 + z^2 = k^2 * (0.5 - y)^2, k = 0.5 => k^2 = 0.25.
    const float k2 = 0.25f;
    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

    // Shift ray origin to closest approach to the cone center (0,0,0) for FP32 precision at large distances.
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq <= 1e-24f) {
        return false;
    }
    float tShift = -dot(ray.origin, ray.dir) / dirLenSq;
    float3 o = ray.origin + ray.dir * tShift;
    float oy = 0.5f - o.y;
    float d = ray.dir.y;

    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z - k2 * d * d;
    float bHalf = o.x * ray.dir.x + o.z * ray.dir.z + k2 * oy * d;
    float c = o.x * o.x + o.z * o.z - k2 * oy * oy;

    if (abs(a) > 1e-12f * dirLenSq) {
        float disc = bHalf * bHalf - a * c;
        if (disc >= 0.0f) {
            float sqrtDisc = sqrt(disc);
            float tRel0 = (-bHalf - sqrtDisc) / a;
            float tRel1 = (-bHalf + sqrtDisc) / a;
            float candidates[2] = {tShift + tRel0, tShift + tRel1};
            for (int i = 0; i < 2; ++i) {
                float t = candidates[i];
                if (t >= tMin && t < bestT) {
                    float y = ray.origin.y + ray.dir.y * t;
                    if (y >= -0.5f && y <= 0.5f) {
                        bestT = t;
                        hit = true;
                        float x = ray.origin.x + ray.dir.x * t;
                        float z = ray.origin.z + ray.dir.z * t;
                        float r = 0.5f * (0.5f - y);
                        if (r > 1e-6f) {
                            float invRadial = 0.89442719f / r;
                            bestOutward = float3(x * invRadial, 0.44721360f, z * invRadial);
                        } else {
                            bestOutward = float3(0.0f, 1.0f, 0.0f);
                        }
                    }
                }
            }
        }
    } else if (abs(bHalf) > 1e-12f) {
        float t = tShift - c / (2.0f * bHalf);
        if (t >= tMin && t < bestT) {
            float y = ray.origin.y + ray.dir.y * t;
            if (y >= -0.5f && y <= 0.5f) {
                bestT = t;
                hit = true;
                float x = ray.origin.x + ray.dir.x * t;
                float z = ray.origin.z + ray.dir.z * t;
                float r = 0.5f * (0.5f - y);
                bestOutward = (r > 1e-6f)
                                  ? float3(x * (0.89442719f / r), 0.44721360f, z * (0.89442719f / r))
                                  : float3(0.0f, 1.0f, 0.0f);
            }
        }
    }

    // Base cap at y = -0.5
    if (abs(ray.dir.y) > 1e-12f) {
        float t = (-0.5f - ray.origin.y) / ray.dir.y;
        if (t >= tMin && t < bestT) {
            float x = ray.origin.x + ray.dir.x * t;
            float z = ray.origin.z + ray.dir.z * t;
            if (x * x + z * z <= 0.25f + kUnitBoxSlabEps) {
                bestT = t;
                hit = true;
                bestOutward = float3(0.0f, -1.0f, 0.0f);
            }
        }
    }

    if (!hit) {
        return false;
    }
    outFrontFace = dot(ray.dir, bestOutward) < 0.0f;
    outNormal = outFrontFace ? bestOutward : -bestOutward;
    outT = bestT;
    return true;
}

static inline bool intersectUnitPlane(Ray ray, float tMin, float tMax, thread float& outT,
                                      thread float3& outNormal, thread bool& outFrontFace) {
    if (abs(ray.dir.y) < 1e-12f) {
        return false;
    }
    float t = -ray.origin.y / ray.dir.y;
    if (t < tMin || t > tMax) {
        return false;
    }
    float x = ray.origin.x + ray.dir.x * t;
    float z = ray.origin.z + ray.dir.z * t;
    if (abs(x) > 0.5f || abs(z) > 0.5f) {
        return false;
    }
    outFrontFace = (ray.dir.y < 0.0f);
    outNormal = outFrontFace ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, -1.0f, 0.0f);
    outT = t;
    return true;
}

static inline bool intersectCompiledObject(const device GpuObject& obj, Ray worldRay, float tMin,
                                           float tMax, thread float& outT,
                                           thread float3& outLocalNormal,
                                           thread bool& outFrontFace) {
    Ray localRay;
    localRay.origin = float3(dot(obj.invRow0.xyz, worldRay.origin) + obj.invRow0.w,
                             dot(obj.invRow1.xyz, worldRay.origin) + obj.invRow1.w,
                             dot(obj.invRow2.xyz, worldRay.origin) + obj.invRow2.w);
    localRay.dir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                          dot(obj.invRow1.xyz, worldRay.dir),
                          dot(obj.invRow2.xyz, worldRay.dir));

    uint prim = as_type<uint>(obj.matParams.z);
    if (prim == kPrimSphere) {
        return intersectUnitSphere(localRay, tMin, tMax, outT, outLocalNormal, outFrontFace);
    }
    if (prim == kPrimBox) {
        return intersectUnitBox(localRay, tMin, tMax, outT, outLocalNormal, outFrontFace);
    }
    if (prim == kPrimCylinder) {
        return intersectUnitCylinder(localRay, tMin, tMax, outT, outLocalNormal, outFrontFace);
    }
    if (prim == kPrimCone) {
        return intersectUnitCone(localRay, tMin, tMax, outT, outLocalNormal, outFrontFace);
    }
    return intersectUnitPlane(localRay, tMin, tMax, outT, outLocalNormal, outFrontFace);
}

// -----------------------------------------------------------------------------
// Scene Traversal (SAH BVH + Linear Scan for Small Scenes / --no-bvh)
// -----------------------------------------------------------------------------

struct SceneHit {
    bool hit;
    float t;
    float3 position;
    float3 normal;
    bool frontFace;
    uint objIndex;
};

static inline SceneHit traceClosest(const device GpuObject* objects,
                                    const device GpuBvhNode* bvhNodes,
                                    const device uint* bvhPrims,
                                    constant GpuRenderParams& params, Ray worldRay, float tMin,
                                    float tMax, thread uint& rayCount) {
    ++rayCount;

    SceneHit result;
    result.hit = false;
    result.t = tMax;
    result.objIndex = 0xFFFFFFFFu;
    float3 bestLocalNormal = float3(0.0f, 1.0f, 0.0f);
    bool bestFrontFace = true;

    RaySlabData slab = makeRaySlabData(worldRay);

    if (params.useBvh != 0u) {
        uint stackNode[48];
        float stackT[48];
        int stackTop = 0;

        uint nodeIdx = 0u;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin,
                          result.t, rootTNear)) {
            for (;;) {
                const device GpuBvhNode& node = bvhNodes[nodeIdx];
                uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
                uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

                if (primCount > 0u) {
                    for (uint i = 0u; i < primCount; ++i) {
                        uint objIdx = bvhPrims[firstOrRight + i];
                        float hitT = 0.0f;
                        float3 ln = float3(0.0f);
                        bool ff = true;
                        if (intersectCompiledObject(objects[objIdx], worldRay, tMin, result.t, hitT,
                                                    ln, ff)) {
                            if (hitT < result.t ||
                                (hitT == result.t && objIdx < result.objIndex)) {
                                result.hit = true;
                                result.t = hitT;
                                result.objIndex = objIdx;
                                bestLocalNormal = ln;
                                bestFrontFace = ff;
                            }
                        }
                    }
                } else {
                    uint leftIdx = nodeIdx + 1u;
                    uint rightIdx = firstOrRight;
                    const device GpuBvhNode& leftNode = bvhNodes[leftIdx];
                    const device GpuBvhNode& rightNode = bvhNodes[rightIdx];

                    float tLeft = 0.0f;
                    float tRight = 0.0f;
                    bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                                 leftNode.boundsMaxAndCount.xyz, tMin, result.t,
                                                 tLeft);
                    bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                                  rightNode.boundsMaxAndCount.xyz, tMin, result.t,
                                                  tRight);

                    if (hitLeft && hitRight) {
                        if (tLeft <= tRight) {
                            if (stackTop < 48) {
                                stackNode[stackTop] = rightIdx;
                                stackT[stackTop] = tRight;
                                ++stackTop;
                            }
                            nodeIdx = leftIdx;
                            continue;
                        } else {
                            if (stackTop < 48) {
                                stackNode[stackTop] = leftIdx;
                                stackT[stackTop] = tLeft;
                                ++stackTop;
                            }
                            nodeIdx = rightIdx;
                            continue;
                        }
                    } else if (hitLeft) {
                        nodeIdx = leftIdx;
                        continue;
                    } else if (hitRight) {
                        nodeIdx = rightIdx;
                        continue;
                    }
                }

                bool popped = false;
                while (stackTop > 0) {
                    --stackTop;
                    if (stackT[stackTop] <= result.t) {
                        nodeIdx = stackNode[stackTop];
                        popped = true;
                        break;
                    }
                }
                if (!popped) {
                    break;
                }
            }
        }
    } else {
        for (uint i = 0u; i < params.objectCount; ++i) {
            float tNear = 0.0f;
            if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, tMin, result.t,
                               tNear)) {
                continue;
            }
            float hitT = 0.0f;
            float3 ln = float3(0.0f);
            bool ff = true;
            if (intersectCompiledObject(objects[i], worldRay, tMin, result.t, hitT, ln, ff)) {
                if (hitT < result.t || (hitT == result.t && i < result.objIndex)) {
                    result.hit = true;
                    result.t = hitT;
                    result.objIndex = i;
                    bestLocalNormal = ln;
                    bestFrontFace = ff;
                }
            }
        }
    }

    if (!result.hit) {
        return result;
    }

    const device GpuObject& obj = objects[result.objIndex];
    float3 worldNormal = float3(dot(obj.normRow0.xyz, bestLocalNormal),
                                dot(obj.normRow1.xyz, bestLocalNormal),
                                dot(obj.normRow2.xyz, bestLocalNormal));
    float normalLenSq = dot(worldNormal, worldNormal);
    if (normalLenSq > kZeroNormalSqEps) {
        worldNormal *= rsqrt(normalLenSq);
    } else {
        worldNormal = -worldRay.dir;
    }
    if (dot(worldNormal, worldRay.dir) > 0.0f) {
        worldNormal = -worldNormal;
    }

    result.position = worldRay.origin + worldRay.dir * result.t;
    result.normal = worldNormal;
    result.frontFace = bestFrontFace;
    return result;
}

static inline float3 traceShadow(const device GpuObject* objects,
                                 const device GpuBvhNode* bvhNodes,
                                 const device uint* bvhPrims, constant GpuRenderParams& params,
                                 Ray shadowRay, float maxT, thread uint& rayCount) {
    ++rayCount;

    float3 transmittance = float3(1.0f);
    int glassHits = 0;
    RaySlabData slab = makeRaySlabData(shadowRay);

    if (params.useBvh != 0u) {
        uint stackNode[48];
        int stackTop = 0;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz,
                           kBaseRayBias, maxT, rootTNear)) {
            return float3(1.0f);
        }

        uint nodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = bvhNodes[nodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                for (uint i = 0u; i < primCount; ++i) {
                    uint objIdx = bvhPrims[firstOrRight + i];
                    float hitT = 0.0f;
                    float3 ln = float3(0.0f);
                    bool ff = true;
                    if (intersectCompiledObject(objects[objIdx], shadowRay, kBaseRayBias, maxT,
                                                hitT, ln, ff)) {
                        float trans = objects[objIdx].emissionTrans.w;
                        if (params.hasTransmissiveObjects == 0u || trans <= 1e-4f) {
                            return float3(0.0f);
                        }
                        if (ff) {
                            ++glassHits;
                            if (glassHits > kMaxGlassShadowInterfaces) {
                                return float3(0.0f);
                            }
                            float3 tint = clamp(objects[objIdx].albedoRefl.rgb, float3(0.08f),
                                                float3(1.0f));
                            transmittance *= trans * tint;
                            if (max(transmittance.r, max(transmittance.g, transmittance.b)) <
                                1e-3f) {
                                return float3(0.0f);
                            }
                        }
                    }
                }
            } else {
                uint leftIdx = nodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft = intersectAabb(slab, bvhNodes[leftIdx].boundsMinAndChild.xyz,
                                             bvhNodes[leftIdx].boundsMaxAndCount.xyz, kBaseRayBias,
                                             maxT, tDummy);
                bool hitRight = intersectAabb(slab, bvhNodes[rightIdx].boundsMinAndChild.xyz,
                                              bvhNodes[rightIdx].boundsMaxAndCount.xyz,
                                              kBaseRayBias, maxT, tDummy);
                if (hitLeft && hitRight) {
                    if (stackTop < 48) {
                        stackNode[stackTop++] = rightIdx;
                    }
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitLeft) {
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitRight) {
                    nodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            nodeIdx = stackNode[--stackTop];
        }
        return transmittance;
    }

    for (uint i = 0u; i < params.objectCount; ++i) {
        float tNear = 0.0f;
        if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, kBaseRayBias, maxT,
                           tNear)) {
            continue;
        }
        float hitT = 0.0f;
        float3 ln = float3(0.0f);
        bool ff = true;
        if (intersectCompiledObject(objects[i], shadowRay, kBaseRayBias, maxT, hitT, ln, ff)) {
            float trans = objects[i].emissionTrans.w;
            if (params.hasTransmissiveObjects == 0u || trans <= 1e-4f) {
                return float3(0.0f);
            }
            if (ff) {
                ++glassHits;
                if (glassHits > kMaxGlassShadowInterfaces) {
                    return float3(0.0f);
                }
                float3 tint = clamp(objects[i].albedoRefl.rgb, float3(0.08f), float3(1.0f));
                transmittance *= trans * tint;
                if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 1e-3f) {
                    return float3(0.0f);
                }
            }
        }
    }
    return transmittance;
}

// -----------------------------------------------------------------------------
// Sky Gradient, Iterative Whitted Shader, Tone Mapping, sRGB & Reconstruction
// -----------------------------------------------------------------------------

static inline float3 evaluateSky(float dirY, constant GpuRenderParams& params) {
    if (params.enableFog != 0u && params.fogDensity > 0.0f) {
        return params.fogColor.rgb;
    }
    if (params.useSkyGradient == 0u) {
        return params.backgroundColor.rgb;
    }

    float3 groundColor = params.backgroundColor.rgb;
    float3 horizonColor = mix(groundColor, float3(0.32f, 0.38f, 0.48f), 0.65f);
    float3 zenithColor = float3(0.06f, 0.13f, 0.28f);

    float y = clamp(dirY, -1.0f, 1.0f);
    float3 bg;
    if (y < 0.0f) {
        float t = clamp(-y * 3.0f, 0.0f, 1.0f);
        float smooth = t * t * (3.0f - 2.0f * t);
        bg = mix(horizonColor, groundColor, smooth);
    } else {
        float zenithT = pow(y, 0.55f);
        bg = mix(horizonColor, zenithColor, zenithT);
    }
    float horizonBand = exp(-abs(y) * 9.0f);
    return bg + float3(0.06f, 0.045f, 0.03f) * horizonBand;
}

struct RayWorkItem {
    float3 origin;
    float3 dir;
    float3 weight;
    uint depth;
    float throughput;
};

/// Iterative exact equivalent of recursive Whitted shading (reflections, Snell/Schlick refractions,
/// TIR, hybrid glass+mirror, transmissive shadows, and per-segment exponential distance fog).
static inline float3 shadeRayIterative(const device GpuObject* objects,
                                       const device GpuLight* lights,
                                       const device GpuBvhNode* bvhNodes,
                                       const device uint* bvhPrims,
                                       constant GpuRenderParams& params, Ray primaryRay,
                                       thread uint& rayCount) {
    RayWorkItem stack[16];
    int stackTop = 0;
    stack[stackTop++] = {primaryRay.origin, primaryRay.dir, float3(1.0f), 0u, 1.0f};

    float3 accumColor = float3(0.0f);
    bool fogActive = (params.enableFog != 0u && params.fogDensity > 0.0f);

    while (stackTop > 0) {
        RayWorkItem item = stack[--stackTop];
        if (item.throughput < kMinThroughput) {
            continue;
        }

        Ray ray{item.origin, item.dir};
        SceneHit hit = traceClosest(objects, bvhNodes, bvhPrims, params, ray, kBaseRayBias,
                                    INFINITY, rayCount);
        if (!hit.hit) {
            accumColor += item.weight * evaluateSky(ray.dir.y, params);
            continue;
        }

        const device GpuObject& obj = objects[hit.objIndex];
        float3 albedo = obj.albedoRefl.rgb;
        float reflectivity = obj.albedoRefl.w;
        float3 specularColor = obj.specShininess.rgb;
        float shininess = obj.specShininess.w;
        float3 emission = obj.emissionTrans.rgb;
        float transmission = obj.emissionTrans.w;
        float metallic = obj.matParams.x;
        float ior = obj.matParams.y;

        float3 N = hit.normal;
        float3 V = -ray.dir;
        float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);
        float3 offsetPosAbove = hit.position + N * rayBias;
        float3 offsetPosBelow = hit.position - N * rayBias;

        bool isDielectric = (params.enableRefractions != 0u && transmission > 1e-4f);
        bool isInternalDielectricExit = isDielectric && !hit.frontFace;
        float effectiveTransmission = isDielectric ? transmission : 0.0f;

        float fogFactor = 1.0f;
        if (fogActive) {
            fogFactor = clamp(exp(-max(0.0f, hit.t * params.fogDensity)), 0.0f, 1.0f);
            accumColor += item.weight * ((1.0f - fogFactor) * params.fogColor.rgb);
        }
        float3 segWeight = item.weight * fogFactor;

        float3 direct = float3(0.0f);
        if (!isInternalDielectricExit) {
            direct = albedo * max(params.ambientStrength, 0.0f) * (1.0f - effectiveTransmission);

            for (uint li = 0u; li < params.lightCount; ++li) {
                const device GpuLight& light = lights[li];
                float3 L;
                float atten = 1.0f;
                float shadowMaxT = INFINITY;

                if (light.posOrDir.w < 0.5f) {
                    // Point light
                    float3 toLight = light.posOrDir.xyz - hit.position;
                    float distSq = dot(toLight, toLight);
                    if (distSq < 1e-10f) {
                        continue;
                    }
                    float dist = sqrt(distSq);
                    L = toLight / dist;
                    atten = 1.0f / (1.0f + 0.09f * dist + 0.032f * distSq);
                    shadowMaxT = dist - rayBias;
                } else {
                    // Directional light
                    L = light.posOrDir.xyz;
                }

                float ndotl = dot(N, L);
                if (ndotl <= 0.0f) {
                    continue;
                }

                float3 shadow = float3(1.0f);
                if (params.enableShadows != 0u && shadowMaxT > kBaseRayBias) {
                    shadow = traceShadow(objects, bvhNodes, bvhPrims, params,
                                         Ray{offsetPosAbove, L}, shadowMaxT, rayCount);
                    if (max(shadow.r, max(shadow.g, shadow.b)) <= 0.0f) {
                        continue;
                    }
                }

                float3 radiance = light.radiance.rgb * (atten * shadow);
                float3 diffuse =
                    albedo * ndotl * (1.0f - effectiveTransmission) * (1.0f - 0.5f * metallic);

                float3 specular = float3(0.0f);
                float3 halfVec = L + V;
                float halfLenSq = dot(halfVec, halfVec);
                if (halfLenSq > 1e-10f) {
                    float3 H = halfVec * rsqrt(halfLenSq);
                    float ndoth = max(dot(N, H), 0.0f);
                    if (ndoth > 0.0f) {
                        specular = specularColor * pow(ndoth, shininess);
                    }
                }

                direct += (diffuse + specular) * radiance;
            }
        }

        // Direct + emission contribution algebraically matching recursive Whitted mix order:
        // 1) color = direct
        // 2) if (isDielectric) color = isInternal ? glassColor : mix(color, glassColor, effTrans)
        // 3) if (enableRefl && !isInternal && mirrorWeight > 1e-4) color = mix(color, refl, mirrorWeight)
        // 4) color += emission
        float mirrorWeight =
            (!isInternalDielectricExit && params.enableReflections != 0u &&
             item.depth < params.maxDepth)
                ? (reflectivity * (1.0f - effectiveTransmission))
                : 0.0f;
        bool hasMirror = (mirrorWeight > 1e-4f);
        float mirrorScale = hasMirror ? (1.0f - mirrorWeight) : 1.0f;

        float directScale =
            (isDielectric && item.depth < params.maxDepth)
                ? (isInternalDielectricExit ? 0.0f : (1.0f - effectiveTransmission))
                : 1.0f;
        accumColor += segWeight * (direct * (directScale * mirrorScale) + emission);

        if (item.depth < params.maxDepth) {
            float reflWeightTotal = hasMirror ? mirrorWeight : 0.0f;
            float reflThroughputWeight = hasMirror ? mirrorWeight : 0.0f;

            if (isDielectric) {
                float eta = hit.frontFace ? (1.0f / ior) : ior;
                float cosI = clamp(dot(V, N), 0.0f, 1.0f);
                float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
                float glassMixWeight =
                    (isInternalDielectricExit ? 1.0f : effectiveTransmission) * mirrorScale;

                if (sin2T > 1.0f) {
                    // Total Internal Reflection
                    if (params.enableReflections != 0u) {
                        reflWeightTotal += glassMixWeight;
                        reflThroughputWeight = max(reflThroughputWeight, 1.0f);
                    }
                } else {
                    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
                    float cosFresnel = hit.frontFace ? cosI : cosT;
                    float f0Root = (1.0f - ior) / (1.0f + ior);
                    float f0 = f0Root * f0Root;
                    float omc = 1.0f - cosFresnel;
                    float omc2 = omc * omc;
                    float fresnel = f0 + (1.0f - f0) * (omc2 * omc2 * omc);

                    float3 glassTint =
                        hit.frontFace ? mix(float3(1.0f), albedo, 0.25f) : float3(1.0f);
                    float refrFactor = (params.enableReflections != 0u) ? (1.0f - fresnel) : 1.0f;
                    float3 refrWeight = segWeight * (glassMixWeight * refrFactor) * glassTint;
                    float refrThroughput = item.throughput * (1.0f - fresnel);

                    if (refrThroughput >= kMinThroughput && stackTop < 16) {
                        float3 refractDir = eta * ray.dir + (eta * cosI - cosT) * N;
                        stack[stackTop++] = {offsetPosBelow, refractDir, refrWeight,
                                             item.depth + 1u, refrThroughput};
                    }

                    if (params.enableReflections != 0u) {
                        reflWeightTotal += glassMixWeight * fresnel;
                        reflThroughputWeight =
                            max(reflThroughputWeight, fresnel * effectiveTransmission);
                    }
                }
            }

            if (params.enableReflections != 0u && reflWeightTotal > 1e-6f && stackTop < 16) {
                float nextThroughput = item.throughput * reflThroughputWeight;
                if (nextThroughput >= kMinThroughput) {
                    float3 reflectDir = reflect(ray.dir, N);
                    stack[stackTop++] = {offsetPosAbove, reflectDir, segWeight * reflWeightTotal,
                                         item.depth + 1u, nextThroughput};
                }
            }
        }
    }

    return accumColor;
}

static inline float rec709Luminance(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

static inline float3 evaluateSampleHeatmap(float ratio) {
    float t = clamp(ratio, 0.0f, 1.0f);
    const float3 kNavy = float3(0.04f, 0.08f, 0.25f);
    const float3 kCyan = float3(0.05f, 0.55f, 0.75f);
    const float3 kGold = float3(0.95f, 0.75f, 0.10f);
    const float3 kCrimson = float3(0.95f, 0.15f, 0.12f);

    if (t <= 0.35f) {
        return mix(kNavy, kCyan, t / 0.35f);
    }
    if (t <= 0.70f) {
        return mix(kCyan, kGold, (t - 0.35f) / 0.35f);
    }
    return mix(kGold, kCrimson, (t - 0.70f) / 0.30f);
}

static inline float3 acesFilmic(float3 x) {
    float3 safe = min(max(x, float3(0.0f)), float3(1e6f));
    float3 num = safe * (2.51f * safe + 0.03f);
    float3 den = safe * (2.43f * safe + 0.59f) + 0.14f;
    return clamp(num / den, float3(0.0f), float3(1.0f));
}

static inline uchar linearToSrgb8(float v) {
    if (!isfinite(v) || v <= 0.0f) {
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    float srgb = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
    return uchar(clamp(rint(srgb * 255.0f), 0.0f, 255.0f));
}

static inline uchar4 encodeRgba8(float3 linearRgb, float exposure, uint aces) {
    float3 c = float3(isfinite(linearRgb.r) ? max(linearRgb.r, 0.0f) : 0.0f,
                      isfinite(linearRgb.g) ? max(linearRgb.g, 0.0f) : 0.0f,
                      isfinite(linearRgb.b) ? max(linearRgb.b, 0.0f) : 0.0f);
    c *= exposure;
    if (aces != 0u) {
        c = acesFilmic(c);
    }
    return uchar4(linearToSrgb8(c.r), linearToSrgb8(c.g), linearToSrgb8(c.b), 255);
}

static inline float evalFilter1D(uint filterType, float d, float radius) {
    float ad = abs(d);
    if (filterType == kFilterBox) {
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    }
    if (ad >= radius) {
        return 0.0f;
    }
    float t = ad / radius;
    if (filterType == kFilterTent) {
        return max(0.0f, 1.0f - t);
    }
    if (filterType == kFilterGaussian) {
        return max(0.0f, exp(-4.0f * t * t) - exp(-4.0f));
    }
    if (filterType == kFilterBlackmanHarris) {
        float w = 0.35875f + 0.48829f * cos(kPi * t) + 0.14128f * cos(2.0f * kPi * t) +
                  0.01168f * cos(3.0f * kPi * t);
        return max(0.0f, w);
    }
    // Mitchell-Netravali (B = 1/3, C = 1/3)
    const float kB = 1.0f / 3.0f;
    const float kC = 1.0f / 3.0f;
    float x = 2.0f * t;
    float x2 = x * x;
    float x3 = x2 * x;
    if (x < 1.0f) {
        return ((12.0f - 9.0f * kB - 6.0f * kC) * x3 +
                (-18.0f + 12.0f * kB + 6.0f * kC) * x2 + (6.0f - 2.0f * kB)) *
               (1.0f / 6.0f);
    }
    if (x < 2.0f) {
        return ((-kB - 6.0f * kC) * x3 + (6.0f * kB + 30.0f * kC) * x2 +
                (-12.0f * kB - 48.0f * kC) * x + (8.0f * kB + 24.0f * kC)) *
               (1.0f / 6.0f);
    }
    return 0.0f;
}

// -----------------------------------------------------------------------------
// Kernel 1: Primary Trace + Adaptive Sampling + Direct Preview/Resolve
// -----------------------------------------------------------------------------

kernel void whittedTraceKernel(
    const device GpuObject* objects [[buffer(0)]],
    const device GpuLight* lights [[buffer(1)]],
    const device GpuBvhNode* bvhNodes [[buffer(2)]],
    const device uint* bvhPrims [[buffer(3)]],
    constant GpuRenderParams& params [[buffer(4)]],
    device float4* hdrAccum [[buffer(5)]],
    device packed_float3* outLinear [[buffer(6)]],
    device uchar4* outRgba8 [[buffer(7)]],
    device GpuCounters* counters [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    uint localRays = 0u;
    uint localSamples = 0u;

    if (gid.x < params.width && gid.y < params.stripHeight) {
        uint px = gid.x;
        uint py = params.stripY + gid.y;

        uint pixelHash = pcgHash((px * 1973u) ^ (py * 9277u) ^ 0x9E3779B9u);
        uint hShift0 = pcgHash(pixelHash ^ 0x517CC1B7u);
        uint hShift1 = pcgHash(hShift0 ^ 0x2545F491u);
        float2 cpShift = float2(uintToUnitFloat(hShift0), uintToUnitFloat(hShift1));

        uint hLens0 = pcgHash(pixelHash ^ (kLensSeedOffset * 0x9E3779B9u));
        uint hLens1 = pcgHash(hLens0 ^ 0xB5297A4Du);
        float2 lensShift = float2(uintToUnitFloat(hLens0), uintToUnitFloat(hLens1));

        float3 colorSum = float3(0.0f);
        uint validSamples = 0u;
        uint samplesTaken = 0u;
        uint lumCount = 0u;
        float lumMean = 0.0f;
        float lumM2 = 0.0f;

        uint maxSpp = params.spp;
        for (uint s = 0u; s < maxSpp; ++s) {
            float2 sub =
                (maxSpp == 1u)
                    ? float2(0.5f, 0.5f)
                    : generatePixelSample(params.samplePattern, px, py, s, params.gridDim, cpShift,
                                          pixelHash);
            float sx = float(px) + sub.x;
            float sy = float(py) + sub.y;

            Ray primary;
            if (params.isPerspective != 0u) {
                primary.origin = params.camOrigin.xyz;
                primary.dir =
                    normalize(params.camTopLeft.xyz + sx * params.camStepU.xyz +
                              sy * params.camStepV.xyz);
            } else {
                primary.origin =
                    params.camTopLeft.xyz + sx * params.camStepU.xyz + sy * params.camStepV.xyz;
                primary.dir = params.camForward.xyz;
            }

            if (params.dofActive != 0u) {
                float2 lensU = r2Subpixel(s, lensShift);
                float2 disk = sampleConcentricDisk(lensU);
                float cosAngle = max(dot(primary.dir, params.camForward.xyz), 1e-4f);
                float3 focalPoint =
                    primary.origin + primary.dir * (params.focusDistance / cosAngle);
                float3 lensOffset =
                    (disk.x * params.camRight.xyz + disk.y * params.camUp.xyz) * params.aperture;
                float3 dofOrigin = primary.origin + lensOffset;
                primary.origin = dofOrigin;
                primary.dir = normalize(focalPoint - dofOrigin);
            }

            float3 sampleColor =
                shadeRayIterative(objects, lights, bvhNodes, bvhPrims, params, primary, localRays);
            ++samplesTaken;

            if (isfinite(sampleColor.r) && isfinite(sampleColor.g) && isfinite(sampleColor.b)) {
                float3 clamped = clamp(sampleColor, float3(0.0f), float3(kMaxSampleRadiance));
                colorSum += clamped;
                ++validSamples;

                if (params.adaptiveActive != 0u) {
                    float lum = rec709Luminance(clamped);
                    ++lumCount;
                    float delta = lum - lumMean;
                    lumMean += delta / float(lumCount);
                    float delta2 = lum - lumMean;
                    lumM2 += delta * delta2;
                }
            }

            if (params.adaptiveActive != 0u && samplesTaken >= params.minAdaptiveSamples &&
                samplesTaken < maxSpp &&
                ((samplesTaken - params.minAdaptiveSamples) % 4u) == 0u && lumCount >= 2u) {
                float variance = max(lumM2 / float(lumCount - 1u), 0.0f);
                float scaledThresh = params.adaptiveThreshold * max(lumMean, 0.05f);
                if (variance < scaledThresh * scaledThresh * float(lumCount)) {
                    break;
                }
            }
        }

        localSamples = samplesTaken;
        float3 finalLinear =
            (validSamples > 0u) ? (colorSum / float(validSamples)) : float3(0.0f);
        if (params.showSampleHeatmap != 0u) {
            finalLinear = evaluateSampleHeatmap(float(samplesTaken) / float(max(maxSpp, 1u)));
        }

        uint fullIdx = py * params.width + px;
        hdrAccum[fullIdx] = float4(finalLinear, float(samplesTaken));

        // Write strip output directly (final output if directResolve != 0, live preview otherwise).
        uint stripIdx = gid.y * params.width + px;
        outLinear[stripIdx] = packed_float3(finalLinear);
        outRgba8[stripIdx] = encodeRgba8(finalLinear, params.exposure, params.acesToneMap);
    }

    // Reduce ray & sample counters across the 32-wide Apple Silicon SIMD-group before 1 atomic add.
    uint groupRays = simd_sum(localRays);
    uint groupSamples = simd_sum(localSamples);
    if (simdLane == 0u) {
        if (groupRays > 0u) {
            atomic_fetch_add_explicit(&counters->stripRays, groupRays, memory_order_relaxed);
        }
        if (groupSamples > 0u) {
            atomic_fetch_add_explicit(&counters->stripSamples, groupSamples, memory_order_relaxed);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Full-Frame Separable 2D Reconstruction Filter Resolve (Zero Seams)
// -----------------------------------------------------------------------------

kernel void whittedFilterResolveKernel(
    const device float4* hdrAccum [[buffer(0)]],
    constant GpuRenderParams& params [[buffer(1)]],
    device packed_float3* outLinear [[buffer(2)]],
    device uchar4* outRgba8 [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {

    if (gid.x >= params.width || gid.y >= params.stripHeight) {
        return;
    }

    int px = int(gid.x);
    int py = int(params.stripY + gid.y);
    int w = int(params.width);
    int h = int(params.height);
    float radius = params.filterRadius;
    int rInt = min(int(ceil(radius)), 3);

    float3 sumRgb = float3(0.0f);
    float sumW = 0.0f;

    for (int dy = -rInt; dy <= rInt; ++dy) {
        int ny = py + dy;
        if (ny < 0 || ny >= h) {
            continue;
        }
        float wy = evalFilter1D(params.filterType, float(dy), radius);
        if (wy == 0.0f) {
            continue;
        }
        int rowOffset = ny * w;
        for (int dx = -rInt; dx <= rInt; ++dx) {
            int nx = px + dx;
            if (nx < 0 || nx >= w) {
                continue;
            }
            float wx = evalFilter1D(params.filterType, float(dx), radius);
            float weight = wx * wy;
            if (weight == 0.0f) {
                continue;
            }
            float3 sampleRgb = hdrAccum[rowOffset + nx].rgb;
            sumRgb += sampleRgb * weight;
            sumW += weight;
        }
    }

    float3 resolved = (sumW > 1e-6f) ? max(sumRgb / sumW, float3(0.0f))
                                     : hdrAccum[py * w + px].rgb;
    uint stripIdx = gid.y * params.width + gid.x;
    outLinear[stripIdx] = packed_float3(resolved);
    outRgba8[stripIdx] = encodeRgba8(resolved, params.exposure, params.acesToneMap);
}
