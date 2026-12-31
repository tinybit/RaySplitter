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
    float4 modelRow0;     // xyz = modelMatrix row 0 (for local->world tangent transform)
    float4 modelRow1;     // xyz = modelMatrix row 1
    float4 modelRow2;     // xyz = modelMatrix row 2
    float4 aabbMin;       // xyz = world AABB min
    float4 aabbMax;       // xyz = world AABB max
    float4 albedoRefl;    // rgb = albedo, w = reflectivity
    float4 specShininess; // rgb = specular, w = shininess
    float4 emissionTrans; // rgb = emission, w = transmission
    float4 matParams;     // x = metallic, y = ior, z = roughness, w = normalStrength
    int4 meshAndTex0;     // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int4 primAndTex1;     // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuObject) == 272, "GpuObject must match C++ layout (272 bytes)");

struct GpuLight {
    float4 posOrDir; // xyz = position (Point) or dirToLight (Directional), w = type (0=Point, 1=Dir)
    float4 radiance; // rgb = max(color, 0) * intensity
};
static_assert(sizeof(GpuLight) == 32, "GpuLight must match C++ layout (32 bytes)");

struct GpuBvhNode {
    float4 boundsMinAndChild; // xyz = boundsMin, w = as_type<float>(firstOrRightChild)
    float4 boundsMaxAndCount; // xyz = boundsMax, w = as_type<float>(primitiveCount)
};
static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode must match C++ layout (32 bytes)");

struct GpuMeshDesc {
    uint vertexOffset;
    uint indexOffset;
    uint triangleCount;
    uint blasNodeOffset;
    uint blasNodeCount;
    uint blasPrimOffset;
    uint flags; // bit 0 = hasTexCoords, bit 1 = hasTangents
    uint pad;
};
static_assert(sizeof(GpuMeshDesc) == 32, "GpuMeshDesc must match C++ layout (32 bytes)");

struct GpuMeshVertex {
    float4 posAndU;  // xyz = position, w = texCoord.x
    float4 normAndV; // xyz = normal, w = texCoord.y
    float4 tangent;  // xyz = tangent, w = handedness
};
static_assert(sizeof(GpuMeshVertex) == 48, "GpuMeshVertex must match C++ layout (48 bytes)");

struct GpuTextureDesc {
    uint width;
    uint height;
    uint pixelOffset; // Offset into texLdrPixels (uint) or texHdrPixels (float4)
    uint format;      // 0 = Srgb RGBA8, 1 = Linear RGBA8, 2 = HdrFloat float4
};
static_assert(sizeof(GpuTextureDesc) == 16, "GpuTextureDesc must match C++ layout (16 bytes)");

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

    int environmentTexIndex; // Index into texDescs (-1 = procedural sky / background)
    float environmentIntensity;
    float environmentRotationDeg;
    uint meshCount;

    uint textureCount;
    uint pad0;
    uint pad1;
    uint pad2;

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
static_assert(sizeof(GpuRenderParams) == 304, "GpuRenderParams must match C++ layout (304 bytes)");

struct GpuCounters {
    atomic_uint stripRays;
    atomic_uint stripSamples;
};

struct MeshBuffers {
    const device GpuMeshDesc* descs;
    const device GpuMeshVertex* vertices;
    const device uint* indices;
    const device GpuBvhNode* blasNodes;
    const device uint* blasPrims;
};

struct TextureBuffers {
    const device GpuTextureDesc* descs;
    const device uint* ldrPixels;
    const device float4* hdrPixels;
};

// -----------------------------------------------------------------------------
// Constants & Primitive IDs (matching rs::scene::PrimitiveType)
// -----------------------------------------------------------------------------

constant uint kPrimSphere = 0u;
constant uint kPrimBox = 1u;
constant uint kPrimCylinder = 2u;
constant uint kPrimCone = 3u;
constant uint kPrimPlane = 4u;
constant uint kPrimMesh = 5u;

constant uint kMeshFlagHasTexCoords = 1u;
constant uint kMeshFlagHasTangents = 2u;

constant uint kTexFormatSrgb = 0u;
constant uint kTexFormatLinear = 1u;
constant uint kTexFormatHdrFloat = 2u;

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
constant float kDetEps = 1e-10f;
constant float kBaryEps = 1e-6f;
constant float kMaxSampleRadiance = 1e6f;
constant float kMinThroughput = 1e-3f;
constant int kMaxGlassShadowInterfaces = 4;
constant uint kLensSeedOffset = 9973u;
constant float kPi = 3.14159265358979323846f;
constant float kTwoPi = 6.28318530717958647692f;
constant float kInvTwoPi = 1.0f / 6.28318530717958647692f;
constant float kInvPi = 1.0f / 3.14159265358979323846f;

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

    if (abs(ray.dir.x) < 1e-15f) {
        s.zeroAxisMask |= 1u;
        s.invDir.x = 0.0f;
    } else {
        s.invDir.x = 1.0f / ray.dir.x;
    }

    if (abs(ray.dir.y) < 1e-15f) {
        s.zeroAxisMask |= 2u;
        s.invDir.y = 0.0f;
    } else {
        s.invDir.y = 1.0f / ray.dir.y;
    }

    if (abs(ray.dir.z) < 1e-15f) {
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

// -----------------------------------------------------------------------------
// Vector / Tangent Helpers, Triangle Mesh BLAS Traversal & Object Intersectors
// -----------------------------------------------------------------------------

static inline float3 safeNormalize(float3 v, float3 fallback) {
    float lenSq = dot(v, v);
    if (lenSq > 1e-20f && isfinite(lenSq)) {
        return v * rsqrt(lenSq);
    }
    return fallback;
}

static inline float3 makeFallbackTangent(float3 n) {
    float3 ref = (abs(n.y) < 0.999f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    return safeNormalize(cross(ref, n), float3(1.0f, 0.0f, 0.0f));
}

struct LocalHitInfo {
    float t;
    float3 shadingNormal;
    float3 geometricNormal;
    float2 texCoord;
    float4 tangent; // xyz = local tangent, w = bitangent handedness
    bool frontFace;
    bool isMesh;
    bool hasTexCoords;
    bool hasTangents;
};

/// Watertight scalar Moller-Trumbore triangle intersection (supports unnormalized local rays).
static inline bool intersectTriangle(Ray ray, float3 v0, float3 v1, float3 v2, float tMin,
                                     float tMax, thread float& outT, thread float& outU,
                                     thread float& outV) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 pvec = cross(ray.dir, e2);
    float det = dot(e1, pvec);
    if (abs(det) <= kDetEps || !isfinite(det)) {
        return false;
    }

    float invDet = 1.0f / det;
    float3 tvec = ray.origin - v0;
    float u = dot(tvec, pvec) * invDet;
    if (u < -kBaryEps || u > 1.0f + kBaryEps) {
        return false;
    }

    float3 qvec = cross(tvec, e1);
    float v = dot(ray.dir, qvec) * invDet;
    if (v < -kBaryEps || u + v > 1.0f + kBaryEps) {
        return false;
    }

    float t = dot(e2, qvec) * invDet;
    if (t < tMin || t > tMax) {
        return false;
    }

    outT = t;
    outU = u;
    outV = v;
    return true;
}

static inline bool intersectMeshClosest(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                        Ray localRay, float tMin, float tMax,
                                        thread LocalHitInfo& outHit) {
    if (desc.triangleCount == 0u || desc.blasNodeCount == 0u || tMin > tMax) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(localRay);
    uint nodeBase = desc.blasNodeOffset;
    const device GpuBvhNode& root = meshes.blasNodes[nodeBase];
    float rootTNear = 0.0f;
    if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin, tMax,
                       rootTNear)) {
        return false;
    }

    uint stack[48];
    float stackT[48];
    int stackTop = 0;

    bool found = false;
    float bestT = tMax;
    uint bestTri = 0xFFFFFFFFu;
    float bestU = 0.0f;
    float bestV = 0.0f;

    uint localNodeIdx = 0u;
    for (;;) {
        const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
        uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
        uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

        if (primCount > 0u) {
            uint primBase = desc.blasPrimOffset + firstOrRight;
            for (uint i = 0u; i < primCount; ++i) {
                uint triIdx = meshes.blasPrims[primBase + i];
                uint idxBase = desc.indexOffset + triIdx * 3u;
                uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                float3 v0 = meshes.vertices[i0].posAndU.xyz;
                float3 v1 = meshes.vertices[i1].posAndU.xyz;
                float3 v2 = meshes.vertices[i2].posAndU.xyz;

                float hitT = 0.0f;
                float hitU = 0.0f;
                float hitV = 0.0f;
                if (intersectTriangle(localRay, v0, v1, v2, tMin, bestT, hitT, hitU, hitV)) {
                    if (!found || hitT < bestT || (hitT == bestT && triIdx < bestTri)) {
                        found = true;
                        bestT = hitT;
                        bestTri = triIdx;
                        bestU = hitU;
                        bestV = hitV;
                    }
                }
            }
        } else {
            uint leftIdx = localNodeIdx + 1u;
            uint rightIdx = firstOrRight;
            const device GpuBvhNode& leftNode = meshes.blasNodes[nodeBase + leftIdx];
            const device GpuBvhNode& rightNode = meshes.blasNodes[nodeBase + rightIdx];

            float tLeft = 0.0f;
            float tRight = 0.0f;
            bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                         leftNode.boundsMaxAndCount.xyz, tMin, bestT, tLeft);
            bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                          rightNode.boundsMaxAndCount.xyz, tMin, bestT, tRight);

            if (hitLeft && hitRight) {
                if (tLeft <= tRight) {
                    if (stackTop < 48) {
                        stack[stackTop] = rightIdx;
                        stackT[stackTop] = tRight;
                        ++stackTop;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else {
                    if (stackTop < 48) {
                        stack[stackTop] = leftIdx;
                        stackT[stackTop] = tLeft;
                        ++stackTop;
                    }
                    localNodeIdx = rightIdx;
                    continue;
                }
            } else if (hitLeft) {
                localNodeIdx = leftIdx;
                continue;
            } else if (hitRight) {
                localNodeIdx = rightIdx;
                continue;
            }
        }

        bool popped = false;
        while (stackTop > 0) {
            --stackTop;
            if (stackT[stackTop] <= bestT) {
                localNodeIdx = stack[stackTop];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }

    if (!found) {
        return false;
    }

    uint idxBase = desc.indexOffset + bestTri * 3u;
    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

    const device GpuMeshVertex& mv0 = meshes.vertices[i0];
    const device GpuMeshVertex& mv1 = meshes.vertices[i1];
    const device GpuMeshVertex& mv2 = meshes.vertices[i2];

    float u = clamp(bestU, 0.0f, 1.0f);
    float v = clamp(bestV, 0.0f, 1.0f - u);
    float w = 1.0f - u - v;

    float3 p0 = mv0.posAndU.xyz;
    float3 p1 = mv1.posAndU.xyz;
    float3 p2 = mv2.posAndU.xyz;

    float3 geomN = safeNormalize(cross(p1 - p0, p2 - p0), float3(0.0f, 1.0f, 0.0f));
    bool frontFace = dot(localRay.dir, geomN) < 0.0f;
    if (!frontFace) {
        geomN = -geomN;
    }

    float3 interpN = mv0.normAndV.xyz * w + mv1.normAndV.xyz * u + mv2.normAndV.xyz * v;
    float3 shadeN = geomN;
    float shadeLenSq = dot(interpN, interpN);
    if (shadeLenSq > 1e-20f && isfinite(shadeLenSq)) {
        shadeN = interpN * rsqrt(shadeLenSq);
        if (!frontFace) {
            shadeN = -shadeN;
        }
        if (dot(shadeN, localRay.dir) > 0.0f) {
            shadeN = -shadeN;
        }
    }

    float2 uv0 = float2(mv0.posAndU.w, mv0.normAndV.w);
    float2 uv1 = float2(mv1.posAndU.w, mv1.normAndV.w);
    float2 uv2 = float2(mv2.posAndU.w, mv2.normAndV.w);
    float2 texCoord = uv0 * w + uv1 * u + uv2 * v;

    float3 interpT = mv0.tangent.xyz * w + mv1.tangent.xyz * u + mv2.tangent.xyz * v;
    float3 orthoT = interpT - shadeN * dot(shadeN, interpT);
    float orthoLenSq = dot(orthoT, orthoT);
    float handedness =
        ((mv0.tangent.w * w + mv1.tangent.w * u + mv2.tangent.w * v) < 0.0f) ? -1.0f : 1.0f;
    float4 tangent;
    if (orthoLenSq > 1e-16f && isfinite(orthoLenSq)) {
        tangent = float4(orthoT * rsqrt(orthoLenSq), handedness);
    } else {
        tangent = float4(makeFallbackTangent(shadeN), handedness);
    }

    outHit.t = bestT;
    outHit.shadingNormal = shadeN;
    outHit.geometricNormal = geomN;
    outHit.texCoord = texCoord;
    outHit.tangent = tangent;
    outHit.frontFace = frontFace;
    outHit.isMesh = true;
    outHit.hasTexCoords = (desc.flags & kMeshFlagHasTexCoords) != 0u;
    outHit.hasTangents = (desc.flags & kMeshFlagHasTangents) != 0u;
    return true;
}

/// Per-mesh shadow traversal: early-exit any-hit when `!needClosest` (opaque mesh), or
/// closest-hit returning `outT` + `outFrontFace` when `needClosest` (transmissive mesh).
static inline bool intersectMeshShadow(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                       Ray localRay, float tMin, float tMax, bool needClosest,
                                       thread float& outT, thread bool& outFrontFace) {
    if (desc.triangleCount == 0u || desc.blasNodeCount == 0u || tMin > tMax) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(localRay);
    uint nodeBase = desc.blasNodeOffset;
    const device GpuBvhNode& root = meshes.blasNodes[nodeBase];
    float rootTNear = 0.0f;
    if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin, tMax,
                       rootTNear)) {
        return false;
    }

    if (!needClosest) {
        uint stack[48];
        int stackTop = 0;
        uint localNodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                uint primBase = desc.blasPrimOffset + firstOrRight;
                for (uint i = 0u; i < primCount; ++i) {
                    uint triIdx = meshes.blasPrims[primBase + i];
                    uint idxBase = desc.indexOffset + triIdx * 3u;
                    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                    float3 v0 = meshes.vertices[i0].posAndU.xyz;
                    float3 v1 = meshes.vertices[i1].posAndU.xyz;
                    float3 v2 = meshes.vertices[i2].posAndU.xyz;

                    float hitT = 0.0f;
                    float hitU = 0.0f;
                    float hitV = 0.0f;
                    if (intersectTriangle(localRay, v0, v1, v2, tMin, tMax, hitT, hitU, hitV)) {
                        outT = hitT;
                        outFrontFace = true;
                        return true;
                    }
                }
            } else {
                uint leftIdx = localNodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft = intersectAabb(slab, meshes.blasNodes[nodeBase + leftIdx].boundsMinAndChild.xyz,
                                             meshes.blasNodes[nodeBase + leftIdx].boundsMaxAndCount.xyz,
                                             tMin, tMax, tDummy);
                bool hitRight = intersectAabb(slab, meshes.blasNodes[nodeBase + rightIdx].boundsMinAndChild.xyz,
                                              meshes.blasNodes[nodeBase + rightIdx].boundsMaxAndCount.xyz,
                                              tMin, tMax, tDummy);
                if (hitLeft && hitRight) {
                    if (stackTop < 48) {
                        stack[stackTop++] = rightIdx;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else if (hitLeft) {
                    localNodeIdx = leftIdx;
                    continue;
                } else if (hitRight) {
                    localNodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            localNodeIdx = stack[--stackTop];
        }
        return false;
    }

    uint stack[48];
    float stackT[48];
    int stackTop = 0;

    bool found = false;
    float bestT = tMax;
    uint bestTri = 0xFFFFFFFFu;

    uint localNodeIdx = 0u;
    for (;;) {
        const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
        uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
        uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

        if (primCount > 0u) {
            uint primBase = desc.blasPrimOffset + firstOrRight;
            for (uint i = 0u; i < primCount; ++i) {
                uint triIdx = meshes.blasPrims[primBase + i];
                uint idxBase = desc.indexOffset + triIdx * 3u;
                uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                float3 v0 = meshes.vertices[i0].posAndU.xyz;
                float3 v1 = meshes.vertices[i1].posAndU.xyz;
                float3 v2 = meshes.vertices[i2].posAndU.xyz;

                float hitT = 0.0f;
                float hitU = 0.0f;
                float hitV = 0.0f;
                if (intersectTriangle(localRay, v0, v1, v2, tMin, bestT, hitT, hitU, hitV)) {
                    if (!found || hitT < bestT || (hitT == bestT && triIdx < bestTri)) {
                        found = true;
                        bestT = hitT;
                        bestTri = triIdx;
                    }
                }
            }
        } else {
            uint leftIdx = localNodeIdx + 1u;
            uint rightIdx = firstOrRight;
            const device GpuBvhNode& leftNode = meshes.blasNodes[nodeBase + leftIdx];
            const device GpuBvhNode& rightNode = meshes.blasNodes[nodeBase + rightIdx];

            float tLeft = 0.0f;
            float tRight = 0.0f;
            bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                         leftNode.boundsMaxAndCount.xyz, tMin, bestT, tLeft);
            bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                          rightNode.boundsMaxAndCount.xyz, tMin, bestT, tRight);

            if (hitLeft && hitRight) {
                if (tLeft <= tRight) {
                    if (stackTop < 48) {
                        stack[stackTop] = rightIdx;
                        stackT[stackTop] = tRight;
                        ++stackTop;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else {
                    if (stackTop < 48) {
                        stack[stackTop] = leftIdx;
                        stackT[stackTop] = tLeft;
                        ++stackTop;
                    }
                    localNodeIdx = rightIdx;
                    continue;
                }
            } else if (hitLeft) {
                localNodeIdx = leftIdx;
                continue;
            } else if (hitRight) {
                localNodeIdx = rightIdx;
                continue;
            }
        }

        bool popped = false;
        while (stackTop > 0) {
            --stackTop;
            if (stackT[stackTop] <= bestT) {
                localNodeIdx = stack[stackTop];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }

    if (!found) {
        return false;
    }

    uint idxBase = desc.indexOffset + bestTri * 3u;
    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];
    float3 geomCross = cross(meshes.vertices[i1].posAndU.xyz - meshes.vertices[i0].posAndU.xyz,
                             meshes.vertices[i2].posAndU.xyz - meshes.vertices[i0].posAndU.xyz);

    outT = bestT;
    outFrontFace = dot(localRay.dir, geomCross) < 0.0f;
    return true;
}

static inline bool intersectCompiledObject(const device GpuObject& obj, MeshBuffers meshes,
                                           uint meshCount, Ray worldRay, float tMin, float tMax,
                                           thread LocalHitInfo& outHit) {
    Ray localRay;
    localRay.origin = float3(dot(obj.invRow0.xyz, worldRay.origin) + obj.invRow0.w,
                             dot(obj.invRow1.xyz, worldRay.origin) + obj.invRow1.w,
                             dot(obj.invRow2.xyz, worldRay.origin) + obj.invRow2.w);
    localRay.dir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                          dot(obj.invRow1.xyz, worldRay.dir),
                          dot(obj.invRow2.xyz, worldRay.dir));

    uint prim = uint(obj.primAndTex1.y);
    if (prim == kPrimMesh) {
        int meshIdx = obj.meshAndTex0.x;
        if (meshIdx < 0 || uint(meshIdx) >= meshCount) {
            return false;
        }
        return intersectMeshClosest(meshes.descs[meshIdx], meshes, localRay, tMin, tMax, outHit);
    }

    float hitT = 0.0f;
    float3 ln = float3(0.0f, 1.0f, 0.0f);
    bool ff = true;
    bool hit = false;
    if (prim == kPrimSphere) {
        hit = intersectUnitSphere(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimBox) {
        hit = intersectUnitBox(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimCylinder) {
        hit = intersectUnitCylinder(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimCone) {
        hit = intersectUnitCone(localRay, tMin, tMax, hitT, ln, ff);
    } else {
        hit = intersectUnitPlane(localRay, tMin, tMax, hitT, ln, ff);
    }

    if (!hit) {
        return false;
    }

    outHit.t = hitT;
    outHit.shadingNormal = ln;
    outHit.geometricNormal = ln;
    outHit.texCoord = float2(0.0f);
    outHit.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    outHit.frontFace = ff;
    outHit.isMesh = false;
    outHit.hasTexCoords = false;
    outHit.hasTangents = false;
    return true;
}

static inline bool intersectCompiledObjectShadow(const device GpuObject& obj, MeshBuffers meshes,
                                                 uint meshCount, Ray worldRay, float tMin,
                                                 float tMax, bool needClosest, thread float& outT,
                                                 thread bool& outFrontFace) {
    Ray localRay;
    localRay.origin = float3(dot(obj.invRow0.xyz, worldRay.origin) + obj.invRow0.w,
                             dot(obj.invRow1.xyz, worldRay.origin) + obj.invRow1.w,
                             dot(obj.invRow2.xyz, worldRay.origin) + obj.invRow2.w);
    localRay.dir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                          dot(obj.invRow1.xyz, worldRay.dir),
                          dot(obj.invRow2.xyz, worldRay.dir));

    uint prim = uint(obj.primAndTex1.y);
    if (prim == kPrimMesh) {
        int meshIdx = obj.meshAndTex0.x;
        if (meshIdx < 0 || uint(meshIdx) >= meshCount) {
            return false;
        }
        return intersectMeshShadow(meshes.descs[meshIdx], meshes, localRay, tMin, tMax, needClosest,
                                   outT, outFrontFace);
    }

    float3 ln = float3(0.0f);
    if (prim == kPrimSphere) {
        return intersectUnitSphere(localRay, tMin, tMax, outT, ln, outFrontFace);
    }
    if (prim == kPrimBox) {
        return intersectUnitBox(localRay, tMin, tMax, outT, ln, outFrontFace);
    }
    if (prim == kPrimCylinder) {
        return intersectUnitCylinder(localRay, tMin, tMax, outT, ln, outFrontFace);
    }
    if (prim == kPrimCone) {
        return intersectUnitCone(localRay, tMin, tMax, outT, ln, outFrontFace);
    }
    return intersectUnitPlane(localRay, tMin, tMax, outT, ln, outFrontFace);
}

// -----------------------------------------------------------------------------
// Bilinear Texture Sampling & Equirectangular HDRI Environment Lookup
// -----------------------------------------------------------------------------

static inline float srgbToLinear(float c) {
    float s = clamp(c, 0.0f, 1.0f);
    return (s <= 0.04045f) ? (s * (1.0f / 12.92f)) : pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float wrapUnit(float x) {
    if (!isfinite(x)) {
        return 0.0f;
    }
    float wrapped = x - floor(x);
    if (wrapped >= 1.0f || wrapped < 0.0f) {
        wrapped = 0.0f;
    }
    return wrapped;
}

static inline uint wrapTexIndex(int idx, uint dim) {
    int d = int(dim);
    int r = idx % d;
    if (r < 0) {
        r += d;
    }
    return uint(r);
}

static inline float4 fetchTexel(const device GpuTextureDesc& desc, TextureBuffers textures, uint x,
                                uint y) {
    uint pixelIdx = y * desc.width + x;
    if (desc.format == kTexFormatHdrFloat) {
        float4 c = textures.hdrPixels[desc.pixelOffset + pixelIdx];
        return float4(c.rgb, 1.0f);
    }

    uint packed = textures.ldrPixels[desc.pixelOffset + pixelIdx];
    const float kInv255 = 1.0f / 255.0f;
    float r = float(packed & 0xFFu) * kInv255;
    float g = float((packed >> 8u) & 0xFFu) * kInv255;
    float b = float((packed >> 16u) & 0xFFu) * kInv255;
    float a = float((packed >> 24u) & 0xFFu) * kInv255;
    if (desc.format == kTexFormatSrgb) {
        return float4(srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a);
    }
    return float4(r, g, b, a);
}

static inline float4 sampleTextureBilinear(int texIndex, float2 uv, TextureBuffers textures,
                                           uint textureCount) {
    if (texIndex < 0 || uint(texIndex) >= textureCount) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    const device GpuTextureDesc& desc = textures.descs[texIndex];
    if (desc.width == 0u || desc.height == 0u) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float u = wrapUnit(uv.x);
    float v = wrapUnit(uv.y);

    float fx = u * float(desc.width) - 0.5f;
    float fy = v * float(desc.height) - 0.5f;

    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = clamp(fx - float(ix0), 0.0f, 1.0f);
    float ty = clamp(fy - float(iy0), 0.0f, 1.0f);

    uint ux0 = wrapTexIndex(ix0, desc.width);
    uint ux1 = wrapTexIndex(ix0 + 1, desc.width);
    uint uy0 = wrapTexIndex(iy0, desc.height);
    uint uy1 = wrapTexIndex(iy0 + 1, desc.height);

    float4 c00 = fetchTexel(desc, textures, ux0, uy0);
    float4 c10 = fetchTexel(desc, textures, ux1, uy0);
    float4 c01 = fetchTexel(desc, textures, ux0, uy1);
    float4 c11 = fetchTexel(desc, textures, ux1, uy1);

    float4 top = mix(c00, c10, tx);
    float4 bottom = mix(c01, c11, tx);
    return mix(top, bottom, ty);
}

static inline float3 sampleEnvironmentMap(float3 worldDir, float rotationDeg, int envTexIndex,
                                          float envIntensity, TextureBuffers textures,
                                          uint textureCount) {
    if (envTexIndex < 0 || uint(envTexIndex) >= textureCount) {
        return float3(0.0f);
    }
    const device GpuTextureDesc& desc = textures.descs[envTexIndex];
    if (desc.width == 0u || desc.height == 0u) {
        return float3(0.0f);
    }

    float lenSq = dot(worldDir, worldDir);
    float3 d = float3(0.0f, 1.0f, 0.0f);
    if (lenSq > 1e-20f && isfinite(lenSq)) {
        d = worldDir * rsqrt(lenSq);
    }
    if (!isfinite(d.x) || !isfinite(d.y) || !isfinite(d.z)) {
        d = float3(0.0f, 1.0f, 0.0f);
    }

    float rotOffset = isfinite(rotationDeg) ? (rotationDeg * (1.0f / 360.0f)) : 0.0f;
    float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : atan2(d.z, d.x);
    float u = wrapUnit(azimuth * kInvTwoPi + 0.5f + rotOffset);
    float v = clamp(acos(clamp(d.y, -1.0f, 1.0f)) * kInvPi, 0.0f, 1.0f);

    float fx = u * float(desc.width) - 0.5f;
    float fy = v * float(desc.height) - 0.5f;

    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = clamp(fx - float(ix0), 0.0f, 1.0f);
    float ty = clamp(fy - float(iy0), 0.0f, 1.0f);

    uint ux0 = wrapTexIndex(ix0, desc.width);
    uint ux1 = wrapTexIndex(ix0 + 1, desc.width);
    int maxY = int(desc.height) - 1;
    uint uy0 = uint(clamp(iy0, 0, maxY));
    uint uy1 = uint(clamp(iy0 + 1, 0, maxY));

    float3 c00 = fetchTexel(desc, textures, ux0, uy0).rgb;
    float3 c10 = fetchTexel(desc, textures, ux1, uy0).rgb;
    float3 c01 = fetchTexel(desc, textures, ux0, uy1).rgb;
    float3 c11 = fetchTexel(desc, textures, ux1, uy1).rgb;

    float3 top = mix(c00, c10, tx);
    float3 bottom = mix(c01, c11, tx);
    float3 sampled = max(mix(top, bottom, ty), float3(0.0f));
    return sampled * max(envIntensity, 0.0f);
}

// -----------------------------------------------------------------------------
// Scene Traversal (Two-Level SAH BVH TLAS + Per-Mesh BLAS / Linear Small-Scene Scan)
// -----------------------------------------------------------------------------

struct SceneHit {
    bool hit;
    float t;
    float3 position;
    float3 normal;
    float3 geometricNormal;
    float2 texCoord;
    float4 tangent;
    bool frontFace;
    bool hasTexCoords;
    bool hasTangents;
    uint objIndex;
};

static inline SceneHit traceClosest(const device GpuObject* objects,
                                    const device GpuBvhNode* bvhNodes,
                                    const device uint* bvhPrims, MeshBuffers meshes,
                                    constant GpuRenderParams& params, Ray worldRay, float tMin,
                                    float tMax, thread uint& rayCount) {
    ++rayCount;

    SceneHit result;
    result.hit = false;
    result.t = tMax;
    result.objIndex = 0xFFFFFFFFu;
    result.hasTexCoords = false;
    result.hasTangents = false;

    LocalHitInfo bestLocal;
    bestLocal.t = tMax;
    bestLocal.shadingNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.geometricNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.texCoord = float2(0.0f);
    bestLocal.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    bestLocal.frontFace = true;
    bestLocal.isMesh = false;
    bestLocal.hasTexCoords = false;
    bestLocal.hasTangents = false;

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
                        LocalHitInfo candidate;
                        if (intersectCompiledObject(objects[objIdx], meshes, params.meshCount,
                                                    worldRay, tMin, result.t, candidate)) {
                            if (candidate.t < result.t ||
                                (candidate.t == result.t && objIdx < result.objIndex)) {
                                result.hit = true;
                                result.t = candidate.t;
                                result.objIndex = objIdx;
                                bestLocal = candidate;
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
            LocalHitInfo candidate;
            if (intersectCompiledObject(objects[i], meshes, params.meshCount, worldRay, tMin,
                                        result.t, candidate)) {
                if (candidate.t < result.t || (candidate.t == result.t && i < result.objIndex)) {
                    result.hit = true;
                    result.t = candidate.t;
                    result.objIndex = i;
                    bestLocal = candidate;
                }
            }
        }
    }

    if (!result.hit) {
        return result;
    }

    const device GpuObject& obj = objects[result.objIndex];
    float3 worldPos = worldRay.origin + worldRay.dir * result.t;

    float3 worldNormal = float3(dot(obj.normRow0.xyz, bestLocal.shadingNormal),
                                dot(obj.normRow1.xyz, bestLocal.shadingNormal),
                                dot(obj.normRow2.xyz, bestLocal.shadingNormal));
    float normalLenSq = dot(worldNormal, worldNormal);
    if (normalLenSq > kZeroNormalSqEps && isfinite(normalLenSq)) {
        worldNormal *= rsqrt(normalLenSq);
    } else {
        worldNormal = -worldRay.dir;
    }
    if (dot(worldNormal, worldRay.dir) > 0.0f) {
        worldNormal = -worldNormal;
    }

    result.position = worldPos;
    result.normal = worldNormal;
    result.frontFace = bestLocal.frontFace;
    result.texCoord = float2(0.0f);
    result.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    result.hasTexCoords = false;
    result.hasTangents = false;

    if (bestLocal.isMesh) {
        float3 worldGeomN = float3(dot(obj.normRow0.xyz, bestLocal.geometricNormal),
                                   dot(obj.normRow1.xyz, bestLocal.geometricNormal),
                                   dot(obj.normRow2.xyz, bestLocal.geometricNormal));
        float geomLenSq = dot(worldGeomN, worldGeomN);
        if (geomLenSq > kZeroNormalSqEps && isfinite(geomLenSq)) {
            worldGeomN *= rsqrt(geomLenSq);
        } else {
            worldGeomN = worldNormal;
        }
        if (dot(worldGeomN, worldRay.dir) > 0.0f) {
            worldGeomN = -worldGeomN;
        }
        result.geometricNormal = worldGeomN;
        result.texCoord = bestLocal.texCoord;
        result.hasTexCoords = bestLocal.hasTexCoords;

        if (bestLocal.hasTangents) {
            float3 worldT = float3(dot(obj.modelRow0.xyz, bestLocal.tangent.xyz),
                                   dot(obj.modelRow1.xyz, bestLocal.tangent.xyz),
                                   dot(obj.modelRow2.xyz, bestLocal.tangent.xyz));
            worldT -= worldNormal * dot(worldNormal, worldT);
            float tanLenSq = dot(worldT, worldT);
            if (tanLenSq > kZeroNormalSqEps && isfinite(tanLenSq)) {
                worldT *= rsqrt(tanLenSq);
                float detM = dot(cross(obj.modelRow0.xyz, obj.modelRow1.xyz), obj.modelRow2.xyz);
                float handedness = (bestLocal.tangent.w < 0.0f) ? -1.0f : 1.0f;
                if (detM < 0.0f) {
                    handedness = -handedness;
                }
                result.tangent = float4(worldT, handedness);
                result.hasTangents = true;
            }
        }
    } else {
        result.geometricNormal = worldNormal;
    }

    return result;
}

static inline float3 traceShadow(const device GpuObject* objects,
                                 const device GpuBvhNode* bvhNodes,
                                 const device uint* bvhPrims, MeshBuffers meshes,
                                 constant GpuRenderParams& params, Ray shadowRay, float maxT,
                                 thread uint& rayCount) {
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
                    float trans = objects[objIdx].emissionTrans.w;
                    bool isTransmissive = (params.hasTransmissiveObjects != 0u && trans > 1e-4f);
                    float hitT = 0.0f;
                    bool ff = true;
                    if (intersectCompiledObjectShadow(objects[objIdx], meshes, params.meshCount,
                                                      shadowRay, kBaseRayBias, maxT, isTransmissive,
                                                      hitT, ff)) {
                        if (!isTransmissive) {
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
        float trans = objects[i].emissionTrans.w;
        bool isTransmissive = (params.hasTransmissiveObjects != 0u && trans > 1e-4f);
        float hitT = 0.0f;
        bool ff = true;
        if (intersectCompiledObjectShadow(objects[i], meshes, params.meshCount, shadowRay,
                                          kBaseRayBias, maxT, isTransmissive, hitT, ff)) {
            if (!isTransmissive) {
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
// Sky / Environment Map, Iterative Whitted Shader, Tone Mapping, sRGB & Reconstruction
// -----------------------------------------------------------------------------

static inline float3 evaluateSky(float3 rayDir, constant GpuRenderParams& params,
                                 TextureBuffers textures) {
    if (params.enableFog != 0u && params.fogDensity > 0.0f) {
        return params.fogColor.rgb;
    }
    if (params.environmentTexIndex >= 0 && uint(params.environmentTexIndex) < params.textureCount) {
        return sampleEnvironmentMap(rayDir, params.environmentRotationDeg,
                                    params.environmentTexIndex, params.environmentIntensity,
                                    textures, params.textureCount);
    }
    if (params.useSkyGradient == 0u) {
        return params.backgroundColor.rgb;
    }

    float3 groundColor = params.backgroundColor.rgb;
    float3 horizonColor = mix(groundColor, float3(0.32f, 0.38f, 0.48f), 0.65f);
    float3 zenithColor = float3(0.06f, 0.13f, 0.28f);

    float y = clamp(rayDir.y, -1.0f, 1.0f);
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

static inline float3 offsetOriginForDir(float3 pos, float3 geomN, float rayBias, float3 dir,
                                        bool preferPositive) {
    float d = dot(dir, geomN);
    bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
    return positive ? (pos + geomN * rayBias) : (pos - geomN * rayBias);
}

struct RayWorkItem {
    float3 origin;
    float3 dir;
    float3 weight;
    uint depth;
    float throughput;
};

/// Iterative exact equivalent of recursive Whitted shading (meshes + BLAS, surface textures,
/// tangent-space normal mapping, HDRI environment maps, reflections, Snell/Schlick refractions,
/// TIR, hybrid glass+mirror, transmissive shadows, and per-segment exponential distance fog).
static inline float3 shadeRayIterative(const device GpuObject* objects,
                                       const device GpuLight* lights,
                                       const device GpuBvhNode* bvhNodes,
                                       const device uint* bvhPrims, MeshBuffers meshes,
                                       TextureBuffers textures, constant GpuRenderParams& params,
                                       Ray primaryRay, thread uint& rayCount) {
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
        SceneHit hit = traceClosest(objects, bvhNodes, bvhPrims, meshes, params, ray, kBaseRayBias,
                                    INFINITY, rayCount);
        if (!hit.hit) {
            accumColor += item.weight * evaluateSky(ray.dir, params, textures);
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
        float roughness = obj.matParams.z;
        float normalStrength = obj.matParams.w;

        int albedoTexIdx = obj.meshAndTex0.y;
        int normalTexIdx = obj.meshAndTex0.z;
        int mrTexIdx = obj.meshAndTex0.w;
        int emissiveTexIdx = obj.primAndTex1.x;

        float3 geomN = hit.geometricNormal;
        float3 N = hit.normal;
        float3 V = -ray.dir;

        if (hit.hasTexCoords) {
            if (albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                float4 albedoSample =
                    sampleTextureBilinear(albedoTexIdx, hit.texCoord, textures, params.textureCount);
                albedo *= max(albedoSample.rgb, float3(0.0f));
            }
            if (emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
                float4 emissiveSample = sampleTextureBilinear(emissiveTexIdx, hit.texCoord,
                                                              textures, params.textureCount);
                emission *= max(emissiveSample.rgb, float3(0.0f));
            }
            if (mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
                // glTF 2.0 metallic-roughness packing: G = roughness, B = metallic.
                float4 mr =
                    sampleTextureBilinear(mrTexIdx, hit.texCoord, textures, params.textureCount);
                float effRoughness = clamp(roughness * mr.g, 0.04f, 1.0f);
                float effMetallic = clamp(metallic * mr.b, 0.0f, 1.0f);
                float r2 = effRoughness * effRoughness;
                float r4 = r2 * r2;
                shininess = clamp(2.0f / max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
                metallic = effMetallic;
                reflectivity = max(reflectivity, effMetallic * (1.0f - effRoughness) * 0.85f);
            }
            if (normalTexIdx >= 0 && hit.hasTangents &&
                uint(normalTexIdx) < params.textureCount) {
                float3 nTex =
                    sampleTextureBilinear(normalTexIdx, hit.texCoord, textures, params.textureCount)
                        .rgb;
                float3 tsN = nTex * 2.0f - float3(1.0f);
                tsN.x *= normalStrength;
                tsN.y *= normalStrength;
                float tsLenSq = dot(tsN, tsN);
                if (tsLenSq > kZeroNormalSqEps && isfinite(tsLenSq)) {
                    tsN *= rsqrt(tsLenSq);
                    float3 T = hit.tangent.xyz;
                    float3 B = cross(N, T) * hit.tangent.w;
                    float3 perturbed = T * tsN.x + B * tsN.y + N * tsN.z;
                    float pLenSq = dot(perturbed, perturbed);
                    if (pLenSq > kZeroNormalSqEps && isfinite(pLenSq)) {
                        perturbed *= rsqrt(pLenSq);
                        float dotGeom = dot(perturbed, geomN);
                        if (dotGeom < 0.05f) {
                            float3 safeRef = (dot(hit.normal, geomN) >= 0.05f) ? hit.normal : geomN;
                            float refDot = dot(safeRef, geomN);
                            float denom = refDot - dotGeom;
                            float alpha =
                                (denom > 1e-5f) ? clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed = mix(perturbed, safeRef, alpha);
                            float blendLenSq = dot(perturbed, perturbed);
                            perturbed = (blendLenSq > kZeroNormalSqEps)
                                            ? (perturbed * rsqrt(blendLenSq))
                                            : safeRef;
                        }
                        float dotRay = dot(perturbed, ray.dir);
                        if (dotRay > 0.0f) {
                            float refDotRay = dot(hit.normal, ray.dir);
                            float denom = dotRay - refDotRay;
                            float alpha =
                                (denom > 1e-5f) ? clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed = mix(perturbed, hit.normal, alpha);
                            float blendLenSq = dot(perturbed, perturbed);
                            perturbed = (blendLenSq > kZeroNormalSqEps)
                                            ? (perturbed * rsqrt(blendLenSq))
                                            : hit.normal;
                        }
                        N = perturbed;
                    }
                }
            }
        }

        // Bias secondary ray origins strictly along the geometric normal matching ray hemisphere.
        float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);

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
            float ambStrength = max(params.ambientStrength, 0.0f);
            if (params.environmentTexIndex >= 0 &&
                uint(params.environmentTexIndex) < params.textureCount) {
                float3 envAmbient = sampleEnvironmentMap(N, params.environmentRotationDeg,
                                                         params.environmentTexIndex,
                                                         params.environmentIntensity, textures,
                                                         params.textureCount);
                direct = albedo * envAmbient * ambStrength * (1.0f - effectiveTransmission);
            } else {
                direct = albedo * ambStrength * (1.0f - effectiveTransmission);
            }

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
                    float3 shadowOrigin = offsetOriginForDir(hit.position, geomN, rayBias, L, true);
                    shadow = traceShadow(objects, bvhNodes, bvhPrims, meshes, params,
                                         Ray{shadowOrigin, L}, shadowMaxT, rayCount);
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
        // 4) if (!isInternal) color += emission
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
        float3 surfEmission = isInternalDielectricExit ? float3(0.0f) : emission;
        accumColor += segWeight * (direct * (directScale * mirrorScale) + surfEmission);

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
                        float3 refrOrigin =
                            offsetOriginForDir(hit.position, geomN, rayBias, refractDir, false);
                        stack[stackTop++] = {refrOrigin, refractDir, refrWeight, item.depth + 1u,
                                             refrThroughput};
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
                    float3 reflOrigin =
                        offsetOriginForDir(hit.position, geomN, rayBias, reflectDir, true);
                    stack[stackTop++] = {reflOrigin, reflectDir, segWeight * reflWeightTotal,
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
    const device GpuMeshDesc* meshDescs [[buffer(9)]],
    const device GpuMeshVertex* meshVertices [[buffer(10)]],
    const device uint* meshIndices [[buffer(11)]],
    const device GpuBvhNode* blasNodes [[buffer(12)]],
    const device uint* blasPrims [[buffer(13)]],
    const device GpuTextureDesc* texDescs [[buffer(14)]],
    const device uint* texLdrPixels [[buffer(15)]],
    const device float4* texHdrPixels [[buffer(16)]],
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    MeshBuffers meshes{meshDescs, meshVertices, meshIndices, blasNodes, blasPrims};
    TextureBuffers textures{texDescs, texLdrPixels, texHdrPixels};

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
                shadeRayIterative(objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
                                  primary, localRays);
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
