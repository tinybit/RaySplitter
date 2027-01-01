#include <metal_stdlib>
using namespace metal;

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
#include <metal_raytracing>
using namespace metal::raytracing;
#define RS_HWRT_PARAMS , instance_acceleration_structure hwTlas, const device uint* hwInstanceToObj
#define RS_HWRT_ARGS , hwTlas, hwInstanceToObj
#else
#define RS_HWRT_PARAMS
#define RS_HWRT_ARGS
#endif

// -----------------------------------------------------------------------------
// Shared Host <-> GPU Packed Structures (strictly 16-byte aligned, verified parity)
// -----------------------------------------------------------------------------

struct GpuPtObject {
    float4 invRow0;           // xyz = invLinear row 0, w = invTranslation.x
    float4 invRow1;           // xyz = invLinear row 1, w = invTranslation.y
    float4 invRow2;           // xyz = invLinear row 2, w = invTranslation.z
    float4 normRow0;          // xyz = normalMatrix row 0
    float4 normRow1;          // xyz = normalMatrix row 1
    float4 normRow2;          // xyz = normalMatrix row 2
    float4 modelRow0;         // xyz = modelMatrix row 0 (for local->world tangent transform)
    float4 modelRow1;         // xyz = modelMatrix row 1
    float4 modelRow2;         // xyz = modelMatrix row 2
    float4 aabbMin;           // xyz = world AABB min
    float4 aabbMax;           // xyz = world AABB max
    float4 albedoMetallic;    // rgb = albedo, w = metallic
    float4 emissionRoughness; // rgb = emission, w = roughness
    float4 pbrParams;         // x = transmission, y = ior, z = anisotropy, w = anisotropyRotRad
    float4 coatParams;        // x = clearcoat, y = clearcoatRoughness, z = normalStrength, w = emissiveStrength
    float4 volumeParams;      // rgb = volumeAttenuationColor, w = volumeAttenuationDistance
    int4 meshAndTex0;         // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int4 primAndTex1;         // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuPtObject) == 288, "GpuPtObject must match C++ layout (288 bytes)");

struct GpuPtLight {
    float4 posAndType;       // xyz = position, w = type (0 = Point, 1 = Directional, 2 = Area)
    float4 dirAndRadius;     // xyz = dirToLight (Dir) / emitNormal (Area), w = radius (Point) / angularRadiusRad (Dir)
    float4 axisUAndWidth;    // xyz = axisU (Area), w = width (Area)
    float4 axisVAndHeight;   // xyz = axisV (Area), w = height (Area)
    float4 radianceAndFlags; // rgb = radiance, w = doubleSided ? 1.0 : 0.0
};
static_assert(sizeof(GpuPtLight) == 80, "GpuPtLight must match C++ layout (80 bytes)");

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

struct GpuPtRenderParams {
    uint width;
    uint height;
    uint stripY;
    uint stripHeight;

    uint sampleOffset;
    uint samplesPerPass;
    uint totalSpp;
    uint maxBounces;

    uint russianRouletteDepth;
    float fireflyClamp;
    uint enableNee;
    uint enableHdriImportance;

    uint samplePattern; // 0=R2, 1=Stratified, 2=UniformGrid, 3=Random
    uint gridDim;
    uint isPerspective;
    uint dofActive;

    float aperture;
    float focusDistance;
    uint useSkyGradient;
    uint enableShadows;

    uint enableReflections;
    uint enableRefractions;
    uint enableFog;
    uint acesToneMap;

    float fogDensity;
    float exposure;
    uint objectCount;
    uint lightCount;

    uint useBvh;
    uint hasAreaLights;
    uint meshCount;
    uint textureCount;

    int environmentTexIndex; // Index into texDescs (-1 = procedural sky / background)
    float environmentIntensity;
    float environmentRotationDeg;
    uint hdriCdfWidth;

    uint hdriCdfHeight;
    uint hdriCdfValid;
    uint hasTransmissiveObjects;
    uint bvhNodeCount;

    uint enableAuxAov;
    uint useHwRt;
    uint hwInstanceCount;
    uint padHw;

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
static_assert(sizeof(GpuPtRenderParams) == 320,
              "GpuPtRenderParams must match C++ layout (320 bytes)");
static_assert(sizeof(GpuPtRenderParams) % 16 == 0, "GpuPtRenderParams must be 16-byte aligned");

struct GpuPtCounters {
    atomic_uint passRays;
    atomic_uint passSamples;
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

struct HdriCdfBuffers {
    const device float* marginalCdf;
    const device float* conditionalCdf;
    const device float* pixelPdf;
};

// -----------------------------------------------------------------------------
// Constants & Enums
// -----------------------------------------------------------------------------

constant uint kPrimSphere = 0u;
constant uint kPrimBox = 1u;
constant uint kPrimCylinder = 2u;
constant uint kPrimCone = 3u;
constant uint kPrimPlane = 4u;
constant uint kPrimMesh = 5u;

constant uint kLightPoint = 0u;
constant uint kLightDirectional = 1u;
constant uint kLightArea = 2u;

constant uint kMeshFlagHasTexCoords = 1u;
constant uint kMeshFlagHasTangents = 2u;

constant uint kTexFormatSrgb = 0u;
constant uint kTexFormatLinear = 1u;
constant uint kTexFormatHdrFloat = 2u;

constant uint kPatternR2 = 0u;
constant uint kPatternStratified = 1u;
constant uint kPatternUniformGrid = 2u;
constant uint kPatternRandom = 3u;

constant float kBaseRayBias = 1e-4f;
constant float kZeroNormalSqEps = 1e-12f;
constant float kUnitBoxSlabEps = 1e-4f;
constant float kRobustExitPad = 1.00000024f;
constant float kDetEps = 1e-10f;
constant float kBaryEps = 1e-6f;
constant float kMaxSampleRadiance = 1e6f;
constant uint kLensSeedOffset = 9973u;
constant uint kMaxDirectLoopLights = 8u;

constant float kPi = 3.14159265358979323846f;
constant float kTwoPi = 6.28318530717958647692f;
constant float kInvTwoPi = 1.0f / 6.28318530717958647692f;
constant float kInvPi = 1.0f / 3.14159265358979323846f;
constant float kTwoPiSq = 2.0f * 3.14159265358979323846f * 3.14159265358979323846f;

// -----------------------------------------------------------------------------
// Bit-Exact Finite Guards (safe even under MTLMathModeFast)
// -----------------------------------------------------------------------------

static inline bool isFiniteFloat(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

static inline bool isFiniteVec3(float3 v) {
    return isFiniteFloat(v.x) && isFiniteFloat(v.y) && isFiniteFloat(v.z);
}

// -----------------------------------------------------------------------------
// Deterministic PCG-32 Per-Pixel Per-Sample RNG & Subpixel Sampling
// -----------------------------------------------------------------------------

struct PcgRng {
    uint state;
};

static inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float uintToUnitFloat(uint h) {
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

static inline PcgRng makeRng(uint px, uint py, uint sampleIdx) {
    uint seed = pcgHash(px + pcgHash(py + pcgHash(sampleIdx ^ 0x9E3779B9u)));
    PcgRng rng;
    rng.state = seed;
    return rng;
}

static inline uint rngNextU32(thread PcgRng& rng) {
    uint oldState = rng.state;
    rng.state = oldState * 747796405u + 2891336453u;
    uint word = ((oldState >> ((oldState >> 28u) + 4u)) ^ oldState) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float rngNextFloat(thread PcgRng& rng) {
    return float(rngNextU32(rng) >> 8u) * (1.0f / 16777216.0f);
}

static inline float2 r2Subpixel(uint index, float2 pixelShift) {
    const float kAlpha1 = 0.7548776662466927f;
    const float kAlpha2 = 0.5698402909980532f;
    float idx = float(index + 1u);
    float u = fract(pixelShift.x + idx * kAlpha1);
    float v = fract(pixelShift.y + idx * kAlpha2);
    return float2(u, v);
}

static inline float2 generatePixelSample(uint pattern, uint sampleIdx, uint gridDim, float2 cpShift,
                                         uint pixelHash) {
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

static inline float3 sampleCosineHemisphere(float u1, float u2) {
    float2 d = sampleConcentricDisk(float2(u1, u2));
    float z = sqrt(max(0.0f, 1.0f - d.x * d.x - d.y * d.y));
    return float3(d.x, d.y, z);
}

// -----------------------------------------------------------------------------
// Ray + Watertight AABB Slab Helper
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
// Canonical Unit Primitive Intersectors (Scale-Invariant Unnormalized Ray)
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
    const float k2 = 0.25f;
    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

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
            float candidates[2] = {tShift + (-bHalf - sqrtDisc) / a,
                                   tShift + (-bHalf + sqrtDisc) / a};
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
                bestOutward =
                    (r > 1e-6f)
                        ? float3(x * (0.89442719f / r), 0.44721360f, z * (0.89442719f / r))
                        : float3(0.0f, 1.0f, 0.0f);
            }
        }
    }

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
// Vector / Basis Helpers, Watertight Triangle Mesh BLAS & Object Intersectors
// -----------------------------------------------------------------------------

static inline float3 safeNormalize(float3 v, float3 fallback) {
    float lenSq = dot(v, v);
    if (lenSq > 1e-20f && isFiniteFloat(lenSq)) {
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

static inline bool intersectTriangle(Ray ray, float3 v0, float3 v1, float3 v2, float tMin,
                                     float tMax, thread float& outT, thread float& outU,
                                     thread float& outV) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 pvec = cross(ray.dir, e2);
    float det = dot(e1, pvec);
    if (abs(det) <= kDetEps || !isFiniteFloat(det)) {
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

static inline void fillMeshLocalHit(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                    uint triIdx, float bestT, float bestU, float bestV,
                                    float3 localRayDir, thread LocalHitInfo& outHit) {
    uint idxBase = desc.indexOffset + triIdx * 3u;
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
    bool frontFace = dot(localRayDir, geomN) < 0.0f;
    if (!frontFace) {
        geomN = -geomN;
    }

    float3 interpN = mv0.normAndV.xyz * w + mv1.normAndV.xyz * u + mv2.normAndV.xyz * v;
    float3 shadeN = geomN;
    float shadeLenSq = dot(interpN, interpN);
    if (shadeLenSq > 1e-20f && isFiniteFloat(shadeLenSq)) {
        shadeN = interpN * rsqrt(shadeLenSq);
        if (!frontFace) {
            shadeN = -shadeN;
        }
        if (dot(shadeN, localRayDir) > 0.0f) {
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
    if (orthoLenSq > 1e-16f && isFiniteFloat(orthoLenSq)) {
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

    fillMeshLocalHit(desc, meshes, bestTri, bestT, bestU, bestV, localRay.dir, outHit);
    return true;
}

static inline bool intersectMeshAnyHit(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                       Ray localRay, float tMin, float tMax) {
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

static inline bool intersectCompiledObject(const device GpuPtObject& obj, MeshBuffers meshes,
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

static inline bool intersectCompiledObjectAnyHit(const device GpuPtObject& obj, MeshBuffers meshes,
                                                 uint meshCount, Ray worldRay, float tMin,
                                                 float tMax) {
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
        return intersectMeshAnyHit(meshes.descs[meshIdx], meshes, localRay, tMin, tMax);
    }

    float hitT = 0.0f;
    float3 ln = float3(0.0f);
    bool ff = true;
    if (prim == kPrimSphere) {
        return intersectUnitSphere(localRay, tMin, tMax, hitT, ln, ff);
    }
    if (prim == kPrimBox) {
        return intersectUnitBox(localRay, tMin, tMax, hitT, ln, ff);
    }
    if (prim == kPrimCylinder) {
        return intersectUnitCylinder(localRay, tMin, tMax, hitT, ln, ff);
    }
    if (prim == kPrimCone) {
        return intersectUnitCone(localRay, tMin, tMax, hitT, ln, ff);
    }
    return intersectUnitPlane(localRay, tMin, tMax, hitT, ln, ff);
}

// -----------------------------------------------------------------------------
// Bilinear Texture Sampling, Equirectangular HDRI & 2D CDF Importance Sampling
// -----------------------------------------------------------------------------

static inline float srgbToLinear(float c) {
    float s = clamp(c, 0.0f, 1.0f);
    return (s <= 0.04045f) ? (s * (1.0f / 12.92f)) : pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float wrapUnit(float x) {
    if (!isFiniteFloat(x)) {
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

    float3 d = safeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f));
    float rotOffset = isFiniteFloat(rotationDeg) ? (rotationDeg * (1.0f / 360.0f)) : 0.0f;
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

static inline uint binarySearchCdf(const device float* cdf, uint offset, uint count, float u) {
    float uc = clamp(u, 0.0f, 0.99999994f);
    uint lo = 0u;
    uint hi = count;
    while (lo + 1u < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if (cdf[offset + mid] <= uc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return min(lo, count - 1u);
}

static inline float evalHdriPdf(float3 worldDir, constant GpuPtRenderParams& params,
                                HdriCdfBuffers hdri) {
    if (params.hdriCdfValid == 0u || params.hdriCdfWidth == 0u || params.hdriCdfHeight == 0u) {
        return 0.0f;
    }
    float3 d = safeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f));
    float rotOffset = isFiniteFloat(params.environmentRotationDeg)
                          ? (params.environmentRotationDeg * (1.0f / 360.0f))
                          : 0.0f;
    float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : atan2(d.z, d.x);
    float u = wrapUnit(azimuth * kInvTwoPi + 0.5f + rotOffset);
    float theta = acos(clamp(d.y, -1.0f, 1.0f));
    float sinTheta = sin(theta);
    if (sinTheta < 1e-5f) {
        return 0.0f;
    }
    float v = clamp(theta * kInvPi, 0.0f, 1.0f);

    uint w = params.hdriCdfWidth;
    uint h = params.hdriCdfHeight;
    uint x = min(uint(u * float(w)), w - 1u);
    uint y = min(uint(v * float(h)), h - 1u);
    float pDiscrete = hdri.pixelPdf[y * w + x];
    return (pDiscrete * float(w) * float(h)) / (kTwoPiSq * sinTheta);
}

static inline bool sampleHdriDirection(float r1, float r2, constant GpuPtRenderParams& params,
                                       HdriCdfBuffers hdri, TextureBuffers textures,
                                       thread float3& outDir, thread float3& outRadiance,
                                       thread float& outPdf) {
    if (params.hdriCdfValid == 0u || params.hdriCdfWidth == 0u || params.hdriCdfHeight == 0u ||
        params.environmentTexIndex < 0) {
        return false;
    }

    uint w = params.hdriCdfWidth;
    uint h = params.hdriCdfHeight;

    uint y = binarySearchCdf(hdri.marginalCdf, 0u, h, r1);
    float y0 = hdri.marginalCdf[y];
    float y1 = hdri.marginalCdf[y + 1u];
    float dy = y1 - y0;
    float vFrac = (dy > 1e-12f) ? clamp((r1 - y0) / dy, 0.0f, 0.99999994f) : 0.5f;
    float v = (float(y) + vFrac) / float(h);

    uint rowOffset = y * (w + 1u);
    uint x = binarySearchCdf(hdri.conditionalCdf, rowOffset, w, r2);
    float x0 = hdri.conditionalCdf[rowOffset + x];
    float x1 = hdri.conditionalCdf[rowOffset + x + 1u];
    float dx = x1 - x0;
    float uFrac = (dx > 1e-12f) ? clamp((r2 - x0) / dx, 0.0f, 0.99999994f) : 0.5f;
    float u = (float(x) + uFrac) / float(w);

    float theta = v * kPi;
    float sinTheta = sin(theta);
    if (sinTheta < 1e-5f) {
        return false;
    }
    float rotOffset = isFiniteFloat(params.environmentRotationDeg)
                          ? (params.environmentRotationDeg * (1.0f / 360.0f))
                          : 0.0f;
    float phi = (u - 0.5f - rotOffset) * kTwoPi;

    float3 dir = float3(sinTheta * cos(phi), cos(theta), sinTheta * sin(phi));
    float pDiscrete = hdri.pixelPdf[y * w + x];
    float pdf = (pDiscrete * float(w) * float(h)) / (kTwoPiSq * sinTheta);
    if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
        return false;
    }

    outDir = dir;
    outPdf = pdf;
    outRadiance = sampleEnvironmentMap(dir, params.environmentRotationDeg,
                                       params.environmentTexIndex, params.environmentIntensity,
                                       textures, params.textureCount);
    return true;
}

static inline float3 evaluateSky(float3 rayDir, constant GpuPtRenderParams& params,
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

// -----------------------------------------------------------------------------
// Scene Traversal (Hardware RT TLAS + Hybrid Analytic BVH + Area Light Direct Hit)
// -----------------------------------------------------------------------------

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
static inline bool intersectHwMeshClosest(instance_acceleration_structure hwTlas,
                                          const device uint* hwInstanceToObj,
                                          const device GpuPtObject* objects, MeshBuffers meshes,
                                          constant GpuPtRenderParams& params, Ray worldRay,
                                          float tMin, float tMax, thread uint& outObjIndex,
                                          thread LocalHitInfo& outLocal) {
    if (params.hwInstanceCount == 0u || tMin > tMax) {
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    metal::raytracing::ray r(worldRay.origin, worldRay.dir, tMin, tMax);
    auto res = inter.intersect(r, hwTlas, 0xFFu);
    if (res.type != intersection_type::triangle) {
        return false;
    }

    uint instId = res.instance_id;
    if (instId >= params.hwInstanceCount) {
        return false;
    }
    uint objIdx = hwInstanceToObj[instId];
    if (objIdx >= params.objectCount) {
        return false;
    }

    const device GpuPtObject& obj = objects[objIdx];
    int meshIdx = obj.meshAndTex0.x;
    if (meshIdx < 0 || uint(meshIdx) >= params.meshCount) {
        return false;
    }

    const device GpuMeshDesc& desc = meshes.descs[meshIdx];
    uint bestTri = res.primitive_id;
    if (bestTri >= desc.triangleCount || !isFiniteFloat(res.distance) || res.distance < tMin ||
        res.distance > tMax) {
        return false;
    }

    float3 localRayDir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                                dot(obj.invRow1.xyz, worldRay.dir),
                                dot(obj.invRow2.xyz, worldRay.dir));
    fillMeshLocalHit(desc, meshes, bestTri, res.distance, res.triangle_barycentric_coord.x,
                     res.triangle_barycentric_coord.y, localRayDir, outLocal);
    outObjIndex = objIdx;
    return true;
}

static inline bool intersectHwMeshAnyHit(instance_acceleration_structure hwTlas,
                                         constant GpuPtRenderParams& params, Ray worldRay,
                                         float tMin, float tMax) {
    if (params.hwInstanceCount == 0u || tMin > tMax) {
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(true);

    metal::raytracing::ray r(worldRay.origin, worldRay.dir, tMin, tMax);
    auto res = inter.intersect(r, hwTlas, 0xFFu);
    return (res.type != intersection_type::none);
}
#endif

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

static inline SceneHit traceClosest(const device GpuPtObject* objects,
                                    const device GpuBvhNode* bvhNodes,
                                    const device uint* bvhPrims, MeshBuffers meshes,
                                    constant GpuPtRenderParams& params, Ray worldRay, float tMin,
                                    float tMax, thread uint& rayCount RS_HWRT_PARAMS) {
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

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u) {
        uint hwObjIdx = 0xFFFFFFFFu;
        LocalHitInfo hwLocal;
        if (intersectHwMeshClosest(hwTlas, hwInstanceToObj, objects, meshes, params, worldRay, tMin,
                                   result.t, hwObjIdx, hwLocal)) {
            result.hit = true;
            result.t = hwLocal.t;
            result.objIndex = hwObjIdx;
            bestLocal = hwLocal;
        }
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(worldRay);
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
    } else if (params.useHwRt == 0u) {
        RaySlabData slab = makeRaySlabData(worldRay);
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

    const device GpuPtObject& obj = objects[result.objIndex];
    float3 worldPos = worldRay.origin + worldRay.dir * result.t;

    float3 worldNormal = float3(dot(obj.normRow0.xyz, bestLocal.shadingNormal),
                                dot(obj.normRow1.xyz, bestLocal.shadingNormal),
                                dot(obj.normRow2.xyz, bestLocal.shadingNormal));
    float normalLenSq = dot(worldNormal, worldNormal);
    if (normalLenSq > kZeroNormalSqEps && isFiniteFloat(normalLenSq)) {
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
        if (geomLenSq > kZeroNormalSqEps && isFiniteFloat(geomLenSq)) {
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
            if (tanLenSq > kZeroNormalSqEps && isFiniteFloat(tanLenSq)) {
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

static inline bool traceOccluded(const device GpuPtObject* objects,
                                 const device GpuBvhNode* bvhNodes,
                                 const device uint* bvhPrims, MeshBuffers meshes,
                                 constant GpuPtRenderParams& params, Ray shadowRay, float maxT,
                                 thread uint& rayCount RS_HWRT_PARAMS) {
    ++rayCount;
    if (maxT <= kBaseRayBias) {
        return false;
    }

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u &&
        intersectHwMeshAnyHit(hwTlas, params, shadowRay, kBaseRayBias, maxT)) {
        return true;
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(shadowRay);
        uint stackNode[48];
        int stackTop = 0;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz,
                           kBaseRayBias, maxT, rootTNear)) {
            return false;
        }

        uint nodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = bvhNodes[nodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                for (uint i = 0u; i < primCount; ++i) {
                    uint objIdx = bvhPrims[firstOrRight + i];
                    if (intersectCompiledObjectAnyHit(objects[objIdx], meshes, params.meshCount,
                                                      shadowRay, kBaseRayBias, maxT)) {
                        return true;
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
        return false;
    }

    if (params.useHwRt != 0u) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(shadowRay);
    for (uint i = 0u; i < params.objectCount; ++i) {
        float tNear = 0.0f;
        if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, kBaseRayBias, maxT,
                           tNear)) {
            continue;
        }
        if (intersectCompiledObjectAnyHit(objects[i], meshes, params.meshCount, shadowRay,
                                          kBaseRayBias, maxT)) {
            return true;
        }
    }
    return false;
}

struct AreaLightHit {
    bool hit;
    float t;
    float cosLight;
    uint lightIndex;
};

static inline AreaLightHit intersectAreaLights(const device GpuPtLight* lights, uint lightCount,
                                               Ray ray, float tMin, float tMax) {
    AreaLightHit res;
    res.hit = false;
    res.t = tMax;
    res.cosLight = 0.0f;
    res.lightIndex = 0xFFFFFFFFu;

    for (uint li = 0u; li < lightCount; ++li) {
        const device GpuPtLight& light = lights[li];
        uint ltype = uint(light.posAndType.w + 0.5f);
        if (ltype != kLightArea) {
            continue;
        }

        float3 emitN = light.dirAndRadius.xyz;
        float denom = dot(ray.dir, emitN);
        if (abs(denom) < 1e-7f) {
            continue;
        }

        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float rawCosLight = -denom; // dot(emitN, -ray.dir)
        if (!doubleSided && rawCosLight <= 1e-6f) {
            continue;
        }

        float t = dot(light.posAndType.xyz - ray.origin, emitN) / denom;
        if (t < tMin || t >= res.t) {
            continue;
        }

        float3 rel = (ray.origin + ray.dir * t) - light.posAndType.xyz;
        float u = dot(rel, light.axisUAndWidth.xyz);
        float v = dot(rel, light.axisVAndHeight.xyz);
        float halfW = 0.5f * light.axisUAndWidth.w;
        float halfH = 0.5f * light.axisVAndHeight.w;
        if (abs(u) <= halfW && abs(v) <= halfH) {
            res.hit = true;
            res.t = t;
            res.cosLight = abs(rawCosLight);
            res.lightIndex = li;
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Principled Monte Carlo BSDF (Anisotropic GGX VNDF, Clearcoat, Dielectric Glass)
// -----------------------------------------------------------------------------

static inline float powerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    float denom = a2 + b2;
    return (denom > 1e-24f) ? (a2 / denom) : 0.0f;
}

static inline float3 fresnelSchlick(float cosTheta, float3 f0) {
    float omc = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float omc2 = omc * omc;
    return f0 + (float3(1.0f) - f0) * (omc2 * omc2 * omc);
}

static inline float fresnelSchlickScalar(float cosTheta, float f0) {
    float omc = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float omc2 = omc * omc;
    return f0 + (1.0f - f0) * (omc2 * omc2 * omc);
}

static inline float fresnelDielectric(float cosThetaI, float etaI, float etaT) {
    float ci = clamp(cosThetaI, 0.0f, 1.0f);
    float sin2I = max(0.0f, 1.0f - ci * ci);
    float eta = etaI / etaT;
    float sin2T = eta * eta * sin2I;
    if (sin2T >= 1.0f) {
        return 1.0f; // Total Internal Reflection
    }
    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    float rPar = (etaT * ci - etaI * ct) / max(etaT * ci + etaI * ct, 1e-12f);
    float rPerp = (etaI * ci - etaT * ct) / max(etaI * ci + etaT * ct, 1e-12f);
    return clamp(0.5f * (rPar * rPar + rPerp * rPerp), 0.0f, 1.0f);
}

static inline float ggxAnisoD(float3 wm, float ax, float ay) {
    if (wm.z <= 0.0f) {
        return 0.0f;
    }
    float mx = wm.x / ax;
    float my = wm.y / ay;
    float denom = mx * mx + my * my + wm.z * wm.z;
    return 1.0f / max(kPi * ax * ay * denom * denom, 1e-20f);
}

static inline float ggxAnisoSlopeTerm(float3 w, float ax, float ay) {
    return sqrt(w.z * w.z + ax * ax * w.x * w.x + ay * ay * w.y * w.y);
}

static inline float ggxAnisoG1(float3 w, float ax, float ay) {
    float absZ = abs(w.z);
    if (absZ < 1e-7f) {
        return 0.0f;
    }
    return (2.0f * absZ) / max(absZ + ggxAnisoSlopeTerm(w, ax, ay), 1e-20f);
}

static inline float ggxAnisoG2(float3 wo, float3 wi, float ax, float ay) {
    float absZo = abs(wo.z);
    float absZi = abs(wi.z);
    if (absZo < 1e-7f || absZi < 1e-7f) {
        return 0.0f;
    }
    float so = ggxAnisoSlopeTerm(wo, ax, ay);
    float si = ggxAnisoSlopeTerm(wi, ax, ay);
    return (2.0f * absZo * absZi) / max(absZi * so + absZo * si, 1e-20f);
}

/// Heitz (2018) JCGT VNDF sampling of anisotropic GGX microfacet normals in local space.
static inline float3 sampleGgxVndfAniso(float3 ve, float ax, float ay, float u1, float u2) {
    float3 vh = normalize(float3(ax * ve.x, ay * ve.y, max(ve.z, 1e-6f)));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 =
        (lensq > 1e-12f) ? (float3(-vh.y, vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 t2 = cross(vh, t1);

    float r = sqrt(clamp(u1, 0.0f, 0.99999994f));
    float phi = kTwoPi * u2;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - p1 * p1)) + s * p2;

    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0f, 1.0f - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(ax * nh.x, ay * nh.y, max(0.0f, nh.z)));
}

static inline float ggxAnisoVndfReflPdf(float3 wo, float3 h, float ax, float ay) {
    if (wo.z <= 0.0f || h.z <= 0.0f) {
        return 0.0f;
    }
    float D = ggxAnisoD(h, ax, ay);
    float so = ggxAnisoSlopeTerm(wo, ax, ay);
    return D / max(2.0f * (wo.z + so), 1e-20f);
}

struct BsdfMaterial {
    float3 albedo;
    float metallic;
    float roughness;
    float transmission;
    float ior;
    float ax;
    float ay;
    float clearcoat;
    float coatAlpha;
    bool enableSpecular;
};

struct LobeProbs {
    float pCoat;
    float pSpec;
    float pDiff;
    float pTrans;
};

static inline LobeProbs computeLobeProbs(BsdfMaterial mat, float3 wo) {
    float cosV = max(wo.z, 1e-4f);
    float fCoatV = fresnelSchlickScalar(cosV, 0.04f);
    float coatAtten = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                          ? max(1.0f - mat.clearcoat * fCoatV, 0.0f)
                          : 1.0f;

    float wCoat = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                      ? max(mat.clearcoat * fCoatV, 0.05f * mat.clearcoat)
                      : 0.0f;

    float fDielV = fresnelDielectric(cosV, 1.0f, mat.ior);
    float3 fBaseV = mix(float3(fDielV), fresnelSchlick(cosV, mat.albedo), mat.metallic);
    float fBaseMax = max(fBaseV.r, max(fBaseV.g, fBaseV.b));

    float wSpec = 0.0f;
    if (mat.enableSpecular) {
        float specBase =
            (mat.transmission > 1e-4f && mat.metallic < 0.01f) ? fDielV : max(fBaseMax, 0.04f);
        wSpec = coatAtten * specBase;
    }

    float albedoMax = max(mat.albedo.r, max(mat.albedo.g, mat.albedo.b));
    float wDiff = coatAtten * (1.0f - mat.metallic) * (1.0f - mat.transmission) *
                  max(1.0f - fDielV, 0.0f) * albedoMax;

    float transTerm =
        (mat.roughness <= 0.05f) ? max(1.0f - fDielV, 0.0f) : max(1.0f - fDielV, 0.05f);
    float wTrans = coatAtten * (1.0f - mat.metallic) * mat.transmission * transTerm;

    float sum = wCoat + wSpec + wDiff + wTrans;
    if (sum <= 1e-8f) {
        return mat.enableSpecular ? LobeProbs{0.0f, 1.0f, 0.0f, 0.0f}
                                  : LobeProbs{0.0f, 0.0f, 1.0f, 0.0f};
    }
    float invSum = 1.0f / sum;
    return LobeProbs{wCoat * invSum, wSpec * invSum, wDiff * invSum, wTrans * invSum};
}

static inline float3 evalReflectionBsdf(BsdfMaterial mat, float3 wo, float3 wi,
                                        thread float& outPdf) {
    outPdf = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return float3(0.0f);
    }

    float3 hVec = wo + wi;
    float hLenSq = dot(hVec, hVec);
    if (hLenSq <= 1e-12f) {
        return float3(0.0f);
    }
    float3 h = hVec * rsqrt(hLenSq);
    if (h.z <= 0.0f) {
        h = -h;
    }
    float voh = clamp(dot(wo, h), 0.0f, 1.0f);

    LobeProbs lp = computeLobeProbs(mat, wo);

    float3 result = float3(0.0f);
    float pdf = 0.0f;

    // 1. Top Clearcoat GGX lobe (dielectric lacquer IOR = 1.5, F0 = 0.04)
    float coatAtten = 1.0f;
    if (mat.enableSpecular && mat.clearcoat > 1e-4f) {
        float fc = mat.clearcoat * fresnelSchlickScalar(voh, 0.04f);
        coatAtten = max(1.0f - fc, 0.0f);

        float Dc = ggxAnisoD(h, mat.coatAlpha, mat.coatAlpha);
        float soc = ggxAnisoSlopeTerm(wo, mat.coatAlpha, mat.coatAlpha);
        float sic = ggxAnisoSlopeTerm(wi, mat.coatAlpha, mat.coatAlpha);
        float specCoat = (fc * Dc) / max(2.0f * (wi.z * soc + wo.z * sic), 1e-20f);
        result += float3(specCoat);
        pdf += lp.pCoat * ggxAnisoVndfReflPdf(wo, h, mat.coatAlpha, mat.coatAlpha);
    }

    // 2. Base Anisotropic GGX Specular lobe
    float fDielH = fresnelDielectric(voh, 1.0f, mat.ior);
    float3 fBase = mix(float3(fDielH), fresnelSchlick(voh, mat.albedo), mat.metallic);

    if (mat.enableSpecular) {
        float Db = ggxAnisoD(h, mat.ax, mat.ay);
        float sob = ggxAnisoSlopeTerm(wo, mat.ax, mat.ay);
        float sib = ggxAnisoSlopeTerm(wi, mat.ax, mat.ay);
        float3 specBase = (coatAtten * Db / max(2.0f * (wi.z * sob + wo.z * sib), 1e-20f)) * fBase;
        result += specBase;
        pdf += lp.pSpec * ggxAnisoVndfReflPdf(wo, h, mat.ax, mat.ay);
    }

    // 3. Diffuse Lambertian lobe
    float diffScale = (1.0f - mat.metallic) * (1.0f - mat.transmission);
    if (diffScale > 1e-5f) {
        float3 kd = coatAtten * diffScale * (1.0f - fDielH) * mat.albedo;
        result += kd * kInvPi;
        pdf += lp.pDiff * (wi.z * kInvPi);
    }

    outPdf = pdf;
    return result;
}

struct BsdfSample {
    bool valid;
    bool isDelta;
    bool isTransmission;
    float3 wi;
    float3 weight; // throughput multiplier: f * |cosTheta| / pdf
    float pdf;
};

static inline BsdfSample sampleFrontBsdf(BsdfMaterial mat, float3 wo, thread PcgRng& rng) {
    BsdfSample out;
    out.valid = false;
    out.isDelta = false;
    out.isTransmission = false;
    out.wi = float3(0.0f, 0.0f, 1.0f);
    out.weight = float3(0.0f);
    out.pdf = 0.0f;

    if (wo.z <= 1e-6f) {
        return out;
    }

    LobeProbs lp = computeLobeProbs(mat, wo);
    float uSelect = rngNextFloat(rng);
    float u1 = rngNextFloat(rng);
    float u2 = rngNextFloat(rng);

    // Branch 1: Clearcoat VNDF reflection
    if (uSelect < lp.pCoat) {
        float3 h = sampleGgxVndfAniso(wo, mat.coatAlpha, mat.coatAlpha, u1, u2);
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        return out;
    }

    // Branch 2: Base Anisotropic GGX VNDF reflection
    if (uSelect < lp.pCoat + lp.pSpec) {
        float3 h = sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        return out;
    }

    // Branch 3: Cosine-weighted Lambertian diffuse reflection
    if (uSelect < lp.pCoat + lp.pSpec + lp.pDiff) {
        float3 wi = sampleCosineHemisphere(u1, u2);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        return out;
    }

    // Branch 4: Dielectric Glass Transmission (smooth Snell or rough Walter VNDF)
    if (lp.pTrans <= 1e-8f) {
        return out;
    }

    bool smoothGlass = (mat.roughness <= 0.05f);
    float3 h = smoothGlass ? float3(0.0f, 0.0f, 1.0f)
                           : sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
    float cosI = clamp(dot(wo, h), 0.0f, 1.0f);
    float eta = 1.0f / mat.ior;
    float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        return out;
    }
    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
    float3 wi = normalize(-eta * wo + (eta * cosI - cosT) * h);
    if (wi.z >= -1e-6f) {
        return out;
    }

    float fDiel = fresnelDielectric(cosI, 1.0f, mat.ior);
    float coatAtten = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                          ? max(1.0f - mat.clearcoat * fresnelSchlickScalar(cosI, 0.04f), 0.0f)
                          : 1.0f;
    float gRatio = smoothGlass ? 1.0f
                               : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                  max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
    float transEnergy =
        coatAtten * (1.0f - mat.metallic) * mat.transmission * max(1.0f - fDiel, 0.0f);

    out.valid = true;
    out.isDelta = true;
    out.isTransmission = true;
    out.wi = wi;
    out.pdf = 0.0f;
    out.weight = mat.albedo * ((transEnergy * gRatio) / max(lp.pTrans, 1e-6f));
    return out;
}

/// Internal dielectric exit interface (ray traveling inside glass hitting boundary back to air).
static inline BsdfSample sampleInternalDielectric(BsdfMaterial mat, float3 wo, thread PcgRng& rng) {
    BsdfSample out;
    out.valid = false;
    out.isDelta = true;
    out.isTransmission = false;
    out.wi = float3(0.0f, 0.0f, 1.0f);
    out.weight = float3(1.0f);
    out.pdf = 0.0f;

    if (wo.z <= 1e-6f) {
        return out;
    }

    bool smoothGlass = (mat.roughness <= 0.05f);
    float u1 = rngNextFloat(rng);
    float u2 = rngNextFloat(rng);
    float3 h = smoothGlass ? float3(0.0f, 0.0f, 1.0f)
                           : sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
    float cosI = clamp(dot(wo, h), 0.0f, 1.0f);
    float f = fresnelDielectric(cosI, mat.ior, 1.0f);

    if (rngNextFloat(rng) < f) {
        // Internal reflection / Total Internal Reflection
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float gRatio = smoothGlass ? 1.0f
                                   : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                      max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
        out.valid = true;
        out.isDelta = true;
        out.isTransmission = false;
        out.wi = wi;
        out.weight = float3(gRatio);
        return out;
    }

    // Refract back out into air (eta = ior / 1.0)
    float eta = mat.ior;
    float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        // Fallback TIR reflection
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        out.valid = true;
        out.isDelta = true;
        out.isTransmission = false;
        out.wi = wi;
        out.weight = float3(1.0f);
        return out;
    }

    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
    float3 wi = normalize(-eta * wo + (eta * cosI - cosT) * h);
    if (wi.z >= -1e-6f) {
        return out;
    }
    float gRatio = smoothGlass ? 1.0f
                               : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                  max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
    out.valid = true;
    out.isDelta = true;
    out.isTransmission = true;
    out.wi = wi;
    out.weight = float3(gRatio);
    return out;
}

// -----------------------------------------------------------------------------
// Next-Event Estimation (Point, Directional, Area + MIS, 2D-CDF HDRI + MIS)
// -----------------------------------------------------------------------------

static inline float3 offsetOriginForDir(float3 pos, float3 geomN, float rayBias, float3 dir,
                                        bool preferPositive) {
    float d = dot(dir, geomN);
    bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
    return positive ? (pos + geomN * rayBias) : (pos - geomN * rayBias);
}

static inline float3 clampIndirectRadiance(float3 c, float maxVal) {
    if (maxVal <= 0.0f) {
        return c;
    }
    float peak = max(c.r, max(c.g, c.b));
    if (peak > maxVal) {
        return c * (maxVal / peak);
    }
    return c;
}

static inline float3 evaluateSingleLightNee(const device GpuPtLight& light, float pSelect,
                                            float3 hitPos, float3 geomN, float3 T, float3 B,
                                            float3 N, float3 woLocal, BsdfMaterial mat,
                                            float rayBias, const device GpuPtObject* objects,
                                            const device GpuBvhNode* bvhNodes,
                                            const device uint* bvhPrims, MeshBuffers meshes,
                                            constant GpuPtRenderParams& params, thread PcgRng& rng,
                                            thread uint& rayCount RS_HWRT_PARAMS) {
    uint ltype = uint(light.posAndType.w + 0.5f);
    float3 lightRadiance = light.radianceAndFlags.rgb;
    if (max(lightRadiance.r, max(lightRadiance.g, lightRadiance.b)) <= 1e-9f) {
        return float3(0.0f);
    }

    float3 L = float3(0.0f, 1.0f, 0.0f);
    float shadowMaxT = INFINITY;
    float3 effectiveLi = float3(0.0f);
    float pdfLight = 0.0f;
    bool useMis = false;

    if (ltype == kLightPoint) {
        float3 lightPos = light.posAndType.xyz;
        float lightRadius = light.dirAndRadius.w;
        float3 samplePos = lightPos;
        if (lightRadius > 1e-5f) {
            float3 toCenter = lightPos - hitPos;
            float centerDistSq = dot(toCenter, toCenter);
            if (centerDistSq > lightRadius * lightRadius) {
                float3 diskN = -toCenter * rsqrt(centerDistSq);
                float3 dT = makeFallbackTangent(diskN);
                float3 dB = cross(diskN, dT);
                float2 disk =
                    sampleConcentricDisk(float2(rngNextFloat(rng), rngNextFloat(rng))) * lightRadius;
                samplePos = lightPos + dT * disk.x + dB * disk.y;
            }
        }
        float3 toLight = samplePos - hitPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        L = toLight / dist;
        float atten = 1.0f / (1.0f + 0.09f * dist + 0.032f * distSq);
        effectiveLi = lightRadiance * (atten / pSelect);
        shadowMaxT = max(dist - rayBias, 0.0f);
    } else if (ltype == kLightDirectional) {
        float3 dirToLight = safeNormalize(light.dirAndRadius.xyz, float3(0.0f, 1.0f, 0.0f));
        float angRad = light.dirAndRadius.w;
        if (angRad > 1e-5f) {
            float cosMax = cos(angRad);
            float cosTheta = mix(cosMax, 1.0f, rngNextFloat(rng));
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
            float phi = kTwoPi * rngNextFloat(rng);
            float3 dT = makeFallbackTangent(dirToLight);
            float3 dB = cross(dirToLight, dT);
            L = normalize(sinTheta * (cos(phi) * dT + sin(phi) * dB) + cosTheta * dirToLight);
        } else {
            L = dirToLight;
        }
        effectiveLi = lightRadiance / pSelect;
        shadowMaxT = INFINITY;
    } else {
        // Rectangular Area light (exact solid-angle PDF + Power-Heuristic MIS)
        float width = max(light.axisUAndWidth.w, 1e-4f);
        float height = max(light.axisVAndHeight.w, 1e-4f);
        float area = width * height;
        float su = (rngNextFloat(rng) - 0.5f) * width;
        float sv = (rngNextFloat(rng) - 0.5f) * height;
        float3 samplePos =
            light.posAndType.xyz + light.axisUAndWidth.xyz * su + light.axisVAndHeight.xyz * sv;

        float3 toLight = samplePos - hitPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        L = toLight / dist;

        float rawCosLight = dot(light.dirAndRadius.xyz, -L);
        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float cosLight = doubleSided ? abs(rawCosLight) : rawCosLight;
        if (cosLight <= 1e-6f) {
            return float3(0.0f);
        }

        pdfLight = pSelect * distSq / max(area * cosLight, 1e-12f);
        if (pdfLight <= 1e-12f || !isFiniteFloat(pdfLight)) {
            return float3(0.0f);
        }
        effectiveLi = lightRadiance / pdfLight;
        shadowMaxT = max(dist - rayBias, 0.0f);
        useMis = true;
    }

    float ndotl = dot(N, L);
    if (ndotl <= 1e-6f || dot(geomN, L) <= 1e-6f) {
        return float3(0.0f);
    }

    float3 wiLocal = float3(dot(L, T), dot(L, B), ndotl);
    float pdfBsdf = 0.0f;
    float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pdfBsdf);
    if (max(f.r, max(f.g, f.b)) <= 1e-12f) {
        return float3(0.0f);
    }

    if (params.enableShadows != 0u) {
        float3 shadowOrigin = offsetOriginForDir(hitPos, geomN, rayBias, L, true);
        if (traceOccluded(objects, bvhNodes, bvhPrims, meshes, params, Ray{shadowOrigin, L},
                          shadowMaxT, rayCount RS_HWRT_ARGS)) {
            return float3(0.0f);
        }
    }

    float misW = useMis ? powerHeuristic(pdfLight, pdfBsdf) : 1.0f;
    return effectiveLi * f * (ndotl * misW);
}

static inline float3 evaluateDirectLighting(
    float3 hitPos, float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    float rayBias, const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, HdriCdfBuffers hdri, constant GpuPtRenderParams& params,
    bool hdriNeeActive, thread PcgRng& rng, thread uint& rayCount RS_HWRT_PARAMS) {

    float3 direct = float3(0.0f);

    // 1. Explicit scene lights (all lights when <= 8 for zero selection variance; stochastic above)
    if (params.lightCount > 0u) {
        if (params.lightCount <= kMaxDirectLoopLights) {
            for (uint li = 0u; li < params.lightCount; ++li) {
                direct += evaluateSingleLightNee(lights[li], 1.0f, hitPos, geomN, T, B, N, woLocal,
                                                 mat, rayBias, objects, bvhNodes, bvhPrims, meshes,
                                                 params, rng, rayCount RS_HWRT_ARGS);
            }
        } else {
            uint li = min(uint(rngNextFloat(rng) * float(params.lightCount)),
                          params.lightCount - 1u);
            float pSelect = 1.0f / float(params.lightCount);
            direct += evaluateSingleLightNee(lights[li], pSelect, hitPos, geomN, T, B, N, woLocal,
                                             mat, rayBias, objects, bvhNodes, bvhPrims, meshes,
                                             params, rng, rayCount RS_HWRT_ARGS);
        }
    }

    // 2. 2D CDF HDRI Environment Importance Sampling + Power-Heuristic MIS
    if (hdriNeeActive) {
        float3 envDir = float3(0.0f, 1.0f, 0.0f);
        float3 envRad = float3(0.0f);
        float pdfEnv = 0.0f;
        float r1 = rngNextFloat(rng);
        float r2 = rngNextFloat(rng);
        if (sampleHdriDirection(r1, r2, params, hdri, textures, envDir, envRad, pdfEnv)) {
            float ndotl = dot(N, envDir);
            if (ndotl > 1e-6f && dot(geomN, envDir) > 1e-6f &&
                max(envRad.r, max(envRad.g, envRad.b)) > 1e-9f) {
                float3 wiLocal = float3(dot(envDir, T), dot(envDir, B), ndotl);
                float pdfBsdf = 0.0f;
                float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pdfBsdf);
                if (max(f.r, max(f.g, f.b)) > 1e-12f) {
                    bool blocked = false;
                    if (params.enableShadows != 0u) {
                        float3 shadowOrigin =
                            offsetOriginForDir(hitPos, geomN, rayBias, envDir, true);
                        blocked = traceOccluded(objects, bvhNodes, bvhPrims, meshes, params,
                                                Ray{shadowOrigin, envDir}, INFINITY,
                                                rayCount RS_HWRT_ARGS);
                        if (!blocked && params.hasAreaLights != 0u) {
                            AreaLightHit ah = intersectAreaLights(
                                lights, params.lightCount, Ray{shadowOrigin, envDir}, kBaseRayBias,
                                INFINITY);
                            blocked = ah.hit;
                        }
                    }
                    if (!blocked) {
                        float misW = powerHeuristic(pdfEnv, pdfBsdf);
                        direct += envRad * f * ((ndotl * misW) / pdfEnv);
                    }
                }
            }
        }
    }

    return direct;
}

// -----------------------------------------------------------------------------
// Unidirectional Monte Carlo Path Integrator (Full PBR + MIS + Volume + RR)
// -----------------------------------------------------------------------------

struct PrimaryAov {
    float3 albedo;
    float3 normal;
};

static inline float3 tracePath(const device GpuPtObject* objects, const device GpuPtLight* lights,
                               const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
                               MeshBuffers meshes, TextureBuffers textures, HdriCdfBuffers hdri,
                               constant GpuPtRenderParams& params, Ray ray, thread PcgRng& rng,
                               thread uint& rayCount, thread PrimaryAov& outAov RS_HWRT_PARAMS) {
    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    outAov.albedo = float3(0.0f);
    outAov.normal = float3(0.0f);
    bool aovCaptured = (params.enableAuxAov == 0u);

    bool prevWasDelta = true;
    float prevBsdfPdf = 0.0f;
    // Path-space roughness regularization (Filter Glossy, Kaplanyan & Dachsbacher 2013):
    // floors indirect GGX roughness after diffuse/rough bounces to eliminate SDS fireflies while
    // keeping primary camera reflections and crystal-clear glass refractions 100% sharp.
    float pathMinRoughness = 0.0f;

    bool fogActive = (params.enableFog != 0u && params.fogDensity > 0.0f);
    bool hdriNeeActive = (params.enableNee != 0u && params.enableHdriImportance != 0u &&
                          params.hdriCdfValid != 0u && params.environmentTexIndex >= 0 && !fogActive);
    float pSelectArea = (params.lightCount <= kMaxDirectLoopLights)
                            ? 1.0f
                            : (1.0f / float(max(params.lightCount, 1u)));

    for (uint bounce = 0u; bounce <= params.maxBounces; ++bounce) {
        SceneHit hit = traceClosest(objects, bvhNodes, bvhPrims, meshes, params, ray, kBaseRayBias,
                                    INFINITY, rayCount RS_HWRT_ARGS);

        // Check direct intersection against rectangular Area lights in front of closest geometry
        if (params.hasAreaLights != 0u) {
            float areaMaxT = hit.hit ? hit.t : INFINITY;
            AreaLightHit areaHit =
                intersectAreaLights(lights, params.lightCount, ray, kBaseRayBias, areaMaxT);
            if (areaHit.hit) {
                const device GpuPtLight& light = lights[areaHit.lightIndex];
                if (!aovCaptured) {
                    float3 safeRad = isFiniteVec3(light.radianceAndFlags.rgb)
                                         ? light.radianceAndFlags.rgb
                                         : float3(0.0f);
                    outAov.albedo = clamp(safeRad, float3(0.0f), float3(1.0f));
                    float3 emitN = safeNormalize(light.dirAndRadius.xyz, -ray.dir);
                    outAov.normal = (dot(emitN, ray.dir) < 0.0f) ? emitN : -emitN;
                    aovCaptured = true;
                }
                float3 emitRad = light.radianceAndFlags.rgb;
                if (fogActive) {
                    float fogFactor =
                        clamp(exp(-max(0.0f, areaHit.t * params.fogDensity)), 0.0f, 1.0f);
                    float3 fogContrib = throughput * ((1.0f - fogFactor) * params.fogColor.rgb);
                    radiance += (bounce > 0u)
                                    ? clampIndirectRadiance(fogContrib, params.fireflyClamp)
                                    : fogContrib;
                    throughput *= fogFactor;
                }
                float misW = 1.0f;
                if (bounce > 0u && !prevWasDelta && params.enableNee != 0u) {
                    float area = max(light.axisUAndWidth.w * light.axisVAndHeight.w, 1e-6f);
                    float pdfLight =
                        pSelectArea * (areaHit.t * areaHit.t) / max(area * areaHit.cosLight, 1e-12f);
                    misW = powerHeuristic(prevBsdfPdf, pdfLight);
                }
                float3 contrib = throughput * emitRad * misW;
                if (bounce > 0u) {
                    contrib = clampIndirectRadiance(contrib, params.fireflyClamp);
                }
                radiance += contrib;
                break;
            }
        }

        // Missed all geometry & area lights -> evaluate sky / HDRI environment with MIS
        if (!hit.hit) {
            float3 envRad = evaluateSky(ray.dir, params, textures);
            if (!aovCaptured) {
                if (bounce == 0u) {
                    outAov.albedo = float3(0.0f);
                    outAov.normal = float3(0.0f);
                } else {
                    float3 safeEnv = isFiniteVec3(envRad) ? envRad : float3(0.0f);
                    outAov.albedo = clamp(safeEnv, float3(0.0f), float3(1.0f));
                    outAov.normal = -ray.dir;
                }
                aovCaptured = true;
            }
            float misW = 1.0f;
            if (bounce > 0u && !prevWasDelta && hdriNeeActive) {
                float pdfEnv = evalHdriPdf(ray.dir, params, hdri);
                misW = powerHeuristic(prevBsdfPdf, pdfEnv);
            }
            float3 contrib = throughput * envRad * misW;
            if (bounce > 0u) {
                contrib = clampIndirectRadiance(contrib, params.fireflyClamp);
            }
            radiance += contrib;
            break;
        }

        const device GpuPtObject& obj = objects[hit.objIndex];

        // Distance fog along path segment
        if (fogActive) {
            float fogFactor = clamp(exp(-max(0.0f, hit.t * params.fogDensity)), 0.0f, 1.0f);
            float3 fogContrib = throughput * ((1.0f - fogFactor) * params.fogColor.rgb);
            radiance +=
                (bounce > 0u) ? clampIndirectRadiance(fogContrib, params.fireflyClamp) : fogContrib;
            throughput *= fogFactor;
        }

        // Unpack material parameters
        float3 albedo = max(obj.albedoMetallic.rgb, float3(0.0f));
        float metallic = clamp(obj.albedoMetallic.w, 0.0f, 1.0f);
        float3 emission = max(obj.emissionRoughness.rgb, float3(0.0f));
        float roughness = clamp(obj.emissionRoughness.w, 0.0f, 1.0f);

        float transmission =
            (params.enableRefractions != 0u) ? clamp(obj.pbrParams.x, 0.0f, 1.0f) : 0.0f;
        float ior = max(obj.pbrParams.y, 1.0001f);
        float anisotropy = clamp(obj.pbrParams.z, 0.0f, 1.0f);
        float anisoRotRad = obj.pbrParams.w;

        float clearcoat = clamp(obj.coatParams.x, 0.0f, 1.0f);
        float clearcoatRoughness = clamp(obj.coatParams.y, 0.01f, 1.0f);
        float normalStrength = clamp(obj.coatParams.z, 0.0f, 4.0f);
        float emissiveStrength = max(obj.coatParams.w, 0.0f);

        float3 volumeColor = clamp(obj.volumeParams.rgb, float3(1e-4f), float3(1.0f));
        float volumeDist = obj.volumeParams.w;

        int albedoTexIdx = obj.meshAndTex0.y;
        int normalTexIdx = obj.meshAndTex0.z;
        int mrTexIdx = obj.meshAndTex0.w;
        int emissiveTexIdx = obj.primAndTex1.x;

        // Beer-Lambert volumetric absorption when traversing inside a transmissive dielectric
        bool isDielectric = (transmission > 1e-4f);
        bool isInternalExit = isDielectric && !hit.frontFace;
        if (isInternalExit && volumeDist > 1e-6f) {
            float3 sigmaA = -log(volumeColor) / volumeDist;
            throughput *= exp(-sigmaA * max(hit.t, 0.0f));
        }

        // Surface texture modulation + tangent-space normal mapping
        float3 geomN = hit.geometricNormal;
        float3 N = hit.normal;
        float3 V = -ray.dir;

        if (hit.hasTexCoords) {
            if (albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                float4 s = sampleTextureBilinear(albedoTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                albedo *= max(s.rgb, float3(0.0f));
            }
            if (emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
                float4 s = sampleTextureBilinear(emissiveTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                emission *= max(s.rgb, float3(0.0f));
            }
            if (mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
                // glTF 2.0 metallic-roughness packing: G = roughness, B = metallic
                float4 mr =
                    sampleTextureBilinear(mrTexIdx, hit.texCoord, textures, params.textureCount);
                roughness = clamp(roughness * mr.g, 0.0f, 1.0f);
                metallic = clamp(metallic * mr.b, 0.0f, 1.0f);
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
                if (tsLenSq > kZeroNormalSqEps && isFiniteFloat(tsLenSq)) {
                    tsN *= rsqrt(tsLenSq);
                    float3 mT = hit.tangent.xyz;
                    float3 mB = cross(N, mT) * hit.tangent.w;
                    float3 perturbed = mT * tsN.x + mB * tsN.y + N * tsN.z;
                    float pLenSq = dot(perturbed, perturbed);
                    if (pLenSq > kZeroNormalSqEps && isFiniteFloat(pLenSq)) {
                        perturbed *= rsqrt(pLenSq);
                        float dotGeom = dot(perturbed, geomN);
                        if (dotGeom < 0.05f) {
                            float3 safeRef = (dot(hit.normal, geomN) >= 0.05f) ? hit.normal : geomN;
                            float refDot = dot(safeRef, geomN);
                            float denom = refDot - dotGeom;
                            float alpha =
                                (denom > 1e-5f) ? clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed = safeNormalize(mix(perturbed, safeRef, alpha), safeRef);
                        }
                        float dotRay = dot(perturbed, ray.dir);
                        if (dotRay > 0.0f) {
                            float refDotRay = dot(hit.normal, ray.dir);
                            float denom = dotRay - refDotRay;
                            float alpha =
                                (denom > 1e-5f) ? clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed = safeNormalize(mix(perturbed, hit.normal, alpha), hit.normal);
                        }
                        N = perturbed;
                    }
                }
            }
        }

        // Specular-chain AOV follow-through: capture the first rough/diffuse surface right after
        // texture & tangent-space normal maps (or let smooth glass/mirrors continue to the surface
        // visible through/reflected in them).
        float3 aovAlb = float3(0.0f);
        if (!aovCaptured) {
            // Capture noise-free deterministic first-hit AOVs (avoiding stochastic Fresnel
            // reflection/refraction guide noise on glass/mirrors at low SPP; SVGF per-pixel
            // variance guidance protects converged internal lens details at high SPP).
            aovAlb = isFiniteVec3(albedo) ? clamp(albedo, float3(0.0f), float3(1.0f))
                                          : float3(0.0f);
            float3 surfEm = emission * emissiveStrength;
            if (isFiniteVec3(surfEm) && max(surfEm.r, max(surfEm.g, surfEm.b)) > 0.0f) {
                aovAlb = max(aovAlb, clamp(surfEm, float3(0.0f), float3(1.0f)));
            }
            outAov.albedo = aovAlb;
            outAov.normal = N;
            aovCaptured = true;
        }

        // Emissive surface contribution
        if (!isInternalExit) {
            float3 surfEmission = emission * emissiveStrength;
            if (max(surfEmission.r, max(surfEmission.g, surfEmission.b)) > 0.0f) {
                float3 emitContrib = throughput * surfEmission;
                if (bounce > 0u) {
                    emitContrib = clampIndirectRadiance(emitContrib, params.fireflyClamp);
                }
                radiance += emitContrib;
            }
        }

        // Stop tracing further bounces after hitting maxBounces
        if (bounce >= params.maxBounces) {
            break;
        }

        // Construct strictly right-handed orthonormal shading frame (T, B, N) + anisotropy rotation
        float3 T;
        if (hit.hasTangents) {
            float3 projT = hit.tangent.xyz - N * dot(N, hit.tangent.xyz);
            T = (dot(projT, projT) > 1e-12f) ? normalize(projT) : makeFallbackTangent(N);
        } else {
            T = makeFallbackTangent(N);
        }
        float3 B = cross(N, T);
        if (abs(anisoRotRad) > 1e-6f && anisotropy > 1e-4f) {
            float ca = cos(anisoRotRad);
            float sa = sin(anisoRotRad);
            float3 rotT = T * ca + B * sa;
            float3 rotB = -T * sa + B * ca;
            T = rotT;
            B = rotB;
        }

        float3 woLocal = float3(dot(V, T), dot(V, B), dot(V, N));
        if (woLocal.z <= 1e-6f) {
            if (!aovCaptured) {
                outAov.albedo = aovAlb;
                outAov.normal = N;
                aovCaptured = true;
            }
            break;
        }

        // Apply path-space roughness regularization strictly on indirect bounces after a rough hit.
        float regRoughness = (bounce > 0u) ? max(roughness, pathMinRoughness) : roughness;
        float regCoatRoughness =
            (bounce > 0u) ? max(clearcoatRoughness, pathMinRoughness) : clearcoatRoughness;
        float alpha = max(regRoughness * regRoughness, 0.002f);
        BsdfMaterial mat;
        mat.albedo = albedo;
        mat.metallic = metallic;
        mat.roughness = regRoughness;
        mat.transmission = transmission;
        mat.ior = ior;
        mat.ax = max(alpha * (1.0f + anisotropy), 0.002f);
        mat.ay = max(alpha * (1.0f - anisotropy), 0.002f);
        mat.clearcoat = clearcoat;
        mat.coatAlpha = max(regCoatRoughness * regCoatRoughness, 0.002f);
        mat.enableSpecular = (params.enableReflections != 0u);

        float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);

        // Next-Event Estimation on exterior non-internal surfaces
        if (!isInternalExit && params.enableNee != 0u) {
            float3 direct = evaluateDirectLighting(
                hit.position, geomN, T, B, N, woLocal, mat, rayBias, objects, lights, bvhNodes,
                bvhPrims, meshes, textures, hdri, params, hdriNeeActive, rng,
                rayCount RS_HWRT_ARGS);
            float3 directContrib = throughput * direct;
            if (bounce > 0u) {
                directContrib = clampIndirectRadiance(directContrib, params.fireflyClamp);
            }
            if (isFiniteVec3(directContrib)) {
                radiance += max(directContrib, float3(0.0f));
            }
        }

        // Sample next path direction from Principled BSDF
        BsdfSample bsdf = isInternalExit ? sampleInternalDielectric(mat, woLocal, rng)
                                         : sampleFrontBsdf(mat, woLocal, rng);
        if (!bsdf.valid || !isFiniteVec3(bsdf.weight)) {
            if (!aovCaptured) {
                outAov.albedo = aovAlb;
                outAov.normal = N;
                aovCaptured = true;
            }
            break;
        }

        float3 nextDir = safeNormalize(bsdf.wi.x * T + bsdf.wi.y * B + bsdf.wi.z * N, N);
        float geomDot = dot(nextDir, geomN);
        bool validGeomHemisphere = bsdf.isTransmission ? (geomDot < -1e-6f) : (geomDot > 1e-6f);
        if (!validGeomHemisphere) {
            if (!aovCaptured) {
                outAov.albedo = aovAlb;
                outAov.normal = N;
                aovCaptured = true;
            }
            break;
        }

        throughput *= max(bsdf.weight, float3(0.0f));
        float maxTp = max(throughput.r, max(throughput.g, throughput.b));
        if (maxTp < 1e-5f || !isFiniteFloat(maxTp)) {
            if (!aovCaptured) {
                outAov.albedo = aovAlb;
                outAov.normal = N;
                aovCaptured = true;
            }
            break;
        }

        // Unbiased Russian Roulette path termination
        if (bounce >= params.russianRouletteDepth) {
            float pSurvive = clamp(maxTp, 0.05f, 0.95f);
            if (rngNextFloat(rng) >= pSurvive) {
                if (!aovCaptured) {
                    outAov.albedo = aovAlb;
                    outAov.normal = N;
                    aovCaptured = true;
                }
                break;
            }
            throughput /= pSurvive;
        }

        prevWasDelta = bsdf.isDelta;
        prevBsdfPdf = bsdf.pdf;
        if (!bsdf.isDelta) {
            pathMinRoughness = max(pathMinRoughness, clamp(regRoughness * 0.70f, 0.30f, 0.65f));
        }

        ray.origin =
            offsetOriginForDir(hit.position, geomN, rayBias, nextDir, !bsdf.isTransmission);
        ray.dir = nextDir;
    }

    return radiance;
}

// -----------------------------------------------------------------------------
// Narkowicz ACES Tone Mapping & IEC 61966-2-1 Linear -> sRGB8 Encoding
// -----------------------------------------------------------------------------

static inline float3 acesFilmic(float3 x) {
    float3 safe = min(max(x, float3(0.0f)), float3(1e6f));
    float3 num = safe * (2.51f * safe + 0.03f);
    float3 den = safe * (2.43f * safe + 0.59f) + 0.14f;
    return clamp(num / den, float3(0.0f), float3(1.0f));
}

static inline uchar linearToSrgb8(float v) {
    if (!isFiniteFloat(v) || v <= 0.0f) {
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    float srgb = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
    return uchar(clamp(rint(srgb * 255.0f), 0.0f, 255.0f));
}

static inline uchar4 encodeRgba8(float3 linearRgb, float exposure, uint aces) {
    float3 c = float3(isFiniteFloat(linearRgb.r) ? max(linearRgb.r, 0.0f) : 0.0f,
                      isFiniteFloat(linearRgb.g) ? max(linearRgb.g, 0.0f) : 0.0f,
                      isFiniteFloat(linearRgb.b) ? max(linearRgb.b, 0.0f) : 0.0f);
    c *= exposure;
    if (aces != 0u) {
        c = acesFilmic(c);
    }
    return uchar4(linearToSrgb8(c.r), linearToSrgb8(c.g), linearToSrgb8(c.b), 255);
}

// -----------------------------------------------------------------------------
// Main Progressive Path-Tracing + Inline Resolve Kernel (23..25 Buffer Bindings)
// -----------------------------------------------------------------------------

kernel void pathtracePassKernel(
    const device GpuPtObject* objects [[buffer(0)]],
    const device GpuPtLight* lights [[buffer(1)]],
    const device GpuBvhNode* bvhNodes [[buffer(2)]],
    const device uint* bvhPrims [[buffer(3)]],
    constant GpuPtRenderParams& params [[buffer(4)]],
    device float4* accumBuf [[buffer(5)]],
    device packed_float3* linearOutBuf [[buffer(6)]],
    device uchar4* rgba8OutBuf [[buffer(7)]],
    device GpuPtCounters* counters [[buffer(8)]],
    const device GpuMeshDesc* meshDescs [[buffer(9)]],
    const device GpuMeshVertex* meshVertices [[buffer(10)]],
    const device uint* meshIndices [[buffer(11)]],
    const device GpuBvhNode* blasNodes [[buffer(12)]],
    const device uint* blasPrims [[buffer(13)]],
    const device GpuTextureDesc* texDescs [[buffer(14)]],
    const device uint* texLdrPixels [[buffer(15)]],
    const device float4* texHdrPixels [[buffer(16)]],
    const device float* hdriMarginalCdf [[buffer(17)]],
    const device float* hdriConditionalCdf [[buffer(18)]],
    const device float* hdriPixelPdf [[buffer(19)]],
    device float4* auxAlbedoAccumBuf [[buffer(20)]],
    device float4* auxNormalAccumBuf [[buffer(21)]],
#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    instance_acceleration_structure hwTlas [[buffer(22)]],
    const device uint* hwInstanceToObj [[buffer(23)]],
#endif
    device float2* auxMomentBuf [[buffer(24)]],
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    MeshBuffers meshes{meshDescs, meshVertices, meshIndices, blasNodes, blasPrims};
    TextureBuffers textures{texDescs, texLdrPixels, texHdrPixels};
    HdriCdfBuffers hdri{hdriMarginalCdf, hdriConditionalCdf, hdriPixelPdf};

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

        float3 passSum = float3(0.0f);
        float passValid = 0.0f;
        float3 passAlbedoSum = float3(0.0f);
        float3 passNormalSum = float3(0.0f);
        float passAovValid = 0.0f;
        float passSumY = 0.0f;
        float passSumY2 = 0.0f;

        uint batchCount = params.samplesPerPass;
        for (uint s = 0u; s < batchCount; ++s) {
            uint globalS = params.sampleOffset + s;
            PcgRng rng = makeRng(px, py, globalS);

            float2 sub = (params.totalSpp == 1u)
                             ? float2(0.5f, 0.5f)
                             : generatePixelSample(params.samplePattern, globalS, params.gridDim,
                                                   cpShift, pixelHash);
            float sx = float(px) + sub.x;
            float sy = float(py) + sub.y;

            Ray primary;
            if (params.isPerspective != 0u) {
                primary.origin = params.camOrigin.xyz;
                primary.dir = normalize(params.camTopLeft.xyz + sx * params.camStepU.xyz +
                                        sy * params.camStepV.xyz);
            } else {
                primary.origin =
                    params.camTopLeft.xyz + sx * params.camStepU.xyz + sy * params.camStepV.xyz;
                primary.dir = params.camForward.xyz;
            }

            if (params.dofActive != 0u) {
                float2 lensU = r2Subpixel(globalS, lensShift);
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

            PrimaryAov sampleAov{float3(0.0f), float3(0.0f)};
            float3 sampleColor = tracePath(objects, lights, bvhNodes, bvhPrims, meshes, textures,
                                           hdri, params, primary, rng, localRays,
                                           sampleAov RS_HWRT_ARGS);
            ++localSamples;

            if (isFiniteVec3(sampleColor)) {
                float3 clampedColor = clamp(sampleColor, float3(0.0f), float3(kMaxSampleRadiance));
                passSum += clampedColor;
                passValid += 1.0f;
                if (params.enableAuxAov != 0u) {
                    float lum = 0.2126f * clampedColor.r + 0.7152f * clampedColor.g +
                                0.0722f * clampedColor.b;
                    float y = sqrt(lum / (1.0f + lum));
                    passSumY += y;
                    passSumY2 += y * y;
                }
            }
            if (params.enableAuxAov != 0u && isFiniteVec3(sampleAov.albedo) &&
                isFiniteVec3(sampleAov.normal)) {
                passAlbedoSum += sampleAov.albedo;
                passNormalSum += sampleAov.normal;
                passAovValid += 1.0f;
            }
        }

        uint fullIdx = py * params.width + px;
        float4 prev = (params.sampleOffset == 0u) ? float4(0.0f) : accumBuf[fullIdx];
        float3 newSum = prev.rgb + passSum;
        float newCount = prev.w + passValid;
        accumBuf[fullIdx] = float4(newSum, newCount);

        if (params.enableAuxAov != 0u) {
            float4 prevAlb =
                (params.sampleOffset == 0u) ? float4(0.0f) : auxAlbedoAccumBuf[fullIdx];
            float4 prevNrm =
                (params.sampleOffset == 0u) ? float4(0.0f) : auxNormalAccumBuf[fullIdx];
            float2 prevM = (params.sampleOffset == 0u) ? float2(0.0f) : auxMomentBuf[fullIdx];
            auxAlbedoAccumBuf[fullIdx] = float4(prevAlb.rgb + passAlbedoSum,
                                                prevAlb.w + passAovValid);
            // Store exact valid-radiance sample count (`newCount`) in `auxNormalAccumBuf.w` so
            // the host can resolve exact `auxMomentBuf` variance without reading private `accumBuf`
            // (`auxAlbedoAccumBuf.w` holds the shared valid AOV count for both albedo and normal).
            auxNormalAccumBuf[fullIdx] = float4(prevNrm.rgb + passNormalSum, newCount);
            auxMomentBuf[fullIdx] = prevM + float2(passSumY, passSumY2);
        }

        float3 avgLinear = (newCount > 0.0f) ? (newSum / newCount) : float3(0.0f);
        uint stripIdx = gid.y * params.width + px;
        linearOutBuf[stripIdx] = packed_float3(avgLinear);
        rgba8OutBuf[stripIdx] = encodeRgba8(avgLinear, params.exposure, params.acesToneMap);
    }

    // Reduce ray & sample counters across the 32-wide Apple Silicon SIMD-group before 1 atomic add.
    uint groupRays = simd_sum(localRays);
    uint groupSamples = simd_sum(localSamples);
    if (simdLane == 0u) {
        if (groupRays > 0u) {
            atomic_fetch_add_explicit(&counters->passRays, groupRays, memory_order_relaxed);
        }
        if (groupSamples > 0u) {
            atomic_fetch_add_explicit(&counters->passSamples, groupSamples, memory_order_relaxed);
        }
    }
}
