#include "script/lua_engine.hpp"

#include "core/log.hpp"
#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "render/diagnostics.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <lua.hpp>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace rs::script {

namespace {

constexpr const char* kRsVersion = "0.1.0";
constexpr const char* kImageMetatableName = "rs.Image";
constexpr uint32_t kDefaultRenderWidth = 320u;
constexpr uint32_t kDefaultRenderHeight = 240u;
constexpr uint32_t kMaxLuaRenderDim = 8192u;

struct RsImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
    std::optional<render::ImageQualityStats> hdrStats;
};

[[nodiscard]] std::string toLowerAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

void pushVec3Table(lua_State* L, const glm::vec3& v) {
    lua_createtable(L, 3, 0);
    lua_pushnumber(L, static_cast<lua_Number>(v.x));
    lua_rawseti(L, -2, 1);
    lua_pushnumber(L, static_cast<lua_Number>(v.y));
    lua_rawseti(L, -2, 2);
    lua_pushnumber(L, static_cast<lua_Number>(v.z));
    lua_rawseti(L, -2, 3);
}

void pushDVec3Table(lua_State* L, const glm::dvec3& v) {
    lua_createtable(L, 3, 0);
    lua_pushnumber(L, static_cast<lua_Number>(v.x));
    lua_rawseti(L, -2, 1);
    lua_pushnumber(L, static_cast<lua_Number>(v.y));
    lua_rawseti(L, -2, 2);
    lua_pushnumber(L, static_cast<lua_Number>(v.z));
    lua_rawseti(L, -2, 3);
}

void setBoolField(lua_State* L, const char* key, bool value) {
    lua_pushboolean(L, value ? 1 : 0);
    lua_setfield(L, -2, key);
}

void setIntField(lua_State* L, const char* key, lua_Integer value) {
    lua_pushinteger(L, value);
    lua_setfield(L, -2, key);
}

void setNumberField(lua_State* L, const char* key, double value) {
    lua_pushnumber(L, static_cast<lua_Number>(value));
    lua_setfield(L, -2, key);
}

void setStringField(lua_State* L, const char* key, std::string_view value) {
    lua_pushlstring(L, value.data(), value.size());
    lua_setfield(L, -2, key);
}

void setVec3Field(lua_State* L, const char* key, const glm::vec3& v) {
    pushVec3Table(L, v);
    lua_setfield(L, -2, key);
}

void setDVec3Field(lua_State* L, const char* key, const glm::dvec3& v) {
    pushDVec3Table(L, v);
    lua_setfield(L, -2, key);
}

[[nodiscard]] bool readVec3At(lua_State* L, int idx, glm::vec3& out, std::string& err,
                              std::string_view label) {
    const int absIdx = lua_absindex(L, idx);
    if (!lua_istable(L, absIdx)) {
        err = std::string(label) + ": expected 3-element array table {x, y, z}";
        return false;
    }

    auto readComp = [&](lua_Integer arrayIdx, const char* namedA, const char* namedB,
                        float& dst) -> bool {
        lua_rawgeti(L, absIdx, arrayIdx);
        if (lua_isnil(L, -1)) {
            lua_pop(L, 1);
            lua_getfield(L, absIdx, namedA);
        }
        if (lua_isnil(L, -1) && namedB != nullptr) {
            lua_pop(L, 1);
            lua_getfield(L, absIdx, namedB);
        }
        int isNum = 0;
        const lua_Number val = lua_tonumberx(L, -1, &isNum);
        lua_pop(L, 1);
        if (isNum == 0 || !std::isfinite(static_cast<double>(val))) {
            err = std::string(label) + ": expected 3 finite numeric components";
            return false;
        }
        dst = static_cast<float>(val);
        return true;
    };

    glm::vec3 parsed{0.0f};
    if (!readComp(1, "x", "r", parsed.x) || !readComp(2, "y", "g", parsed.y) ||
        !readComp(3, "z", "b", parsed.z)) {
        return false;
    }
    out = parsed;
    return true;
}

[[nodiscard]] bool readOptionalVec3Field(lua_State* L, int tableIdx, const char* key,
                                         glm::vec3& inOut, std::string& err,
                                         bool allowUniformScalar = false) {
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    if (allowUniformScalar && lua_type(L, -1) == LUA_TNUMBER) {
        const double s = static_cast<double>(lua_tonumber(L, -1));
        lua_pop(L, 1);
        if (!std::isfinite(s)) {
            err = std::string("field '") + key + "' must be finite";
            return false;
        }
        inOut = glm::vec3{static_cast<float>(s)};
        return true;
    }
    const bool ok = readVec3At(L, -1, inOut, err, key);
    lua_pop(L, 1);
    return ok;
}

[[nodiscard]] bool readOptionalFloatField(lua_State* L, int tableIdx, const char* key, float& inOut,
                                          std::string& err, float minVal = -1e30f,
                                          float maxVal = 1e30f) {
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isNum = 0;
    const double val = static_cast<double>(lua_tonumberx(L, -1, &isNum));
    lua_pop(L, 1);
    if (isNum == 0 || !std::isfinite(val)) {
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    if (val < static_cast<double>(minVal) || val > static_cast<double>(maxVal)) {
        err = std::string("field '") + key + "' is out of range";
        return false;
    }
    inOut = static_cast<float>(val);
    return true;
}

[[nodiscard]] bool readOptionalUintField(lua_State* L, int tableIdx, const char* key,
                                         uint32_t& inOut, std::string& err, uint32_t minVal = 0u,
                                         uint32_t maxVal = std::numeric_limits<uint32_t>::max()) {
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isInt = 0;
    const lua_Integer val = lua_tointegerx(L, -1, &isInt);
    lua_pop(L, 1);
    if (isInt == 0 || val < static_cast<lua_Integer>(minVal) ||
        static_cast<uint64_t>(val) > static_cast<uint64_t>(maxVal)) {
        err = std::string("field '") + key + "' must be an integer in range [" +
              std::to_string(minVal) + ", " + std::to_string(maxVal) + "]";
        return false;
    }
    inOut = static_cast<uint32_t>(val);
    return true;
}

[[nodiscard]] bool readOptionalUint64Field(lua_State* L, int tableIdx, const char* key,
                                           uint64_t& inOut, bool& wasSet, std::string& err) {
    wasSet = false;
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isInt = 0;
    const lua_Integer val = lua_tointegerx(L, -1, &isInt);
    lua_pop(L, 1);
    if (isInt == 0 || val <= 0) {
        err = std::string("field '") + key + "' must be a positive integer";
        return false;
    }
    inOut = static_cast<uint64_t>(val);
    wasSet = true;
    return true;
}

[[nodiscard]] bool readOptionalBoolFieldStrict(lua_State* L, int tableIdx, const char* key,
                                               bool& inOut, std::string& err) {
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    if (!lua_isboolean(L, -1)) {
        lua_pop(L, 1);
        err = std::string("field '") + key + "' must be a boolean";
        return false;
    }
    inOut = lua_toboolean(L, -1) != 0;
    lua_pop(L, 1);
    return true;
}

[[nodiscard]] bool readOptionalStringField(lua_State* L, int tableIdx, const char* key,
                                           std::string& inOut, bool& wasSet, std::string& err) {
    wasSet = false;
    const int absIdx = lua_absindex(L, tableIdx);
    lua_getfield(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    if (lua_type(L, -1) != LUA_TSTRING) {
        lua_pop(L, 1);
        err = std::string("field '") + key + "' must be a string";
        return false;
    }
    size_t len = 0;
    const char* str = lua_tolstring(L, -1, &len);
    inOut.assign(str != nullptr ? str : "", len);
    wasSet = true;
    lua_pop(L, 1);
    return true;
}

[[nodiscard]] bool parsePrimitiveType(std::string_view raw, scene::PrimitiveType& outType) {
    const std::string lower = toLowerAscii(raw);
    if (lower == "sphere") {
        outType = scene::PrimitiveType::Sphere;
        return true;
    }
    if (lower == "box" || lower == "cube") {
        outType = scene::PrimitiveType::Box;
        return true;
    }
    if (lower == "cylinder") {
        outType = scene::PrimitiveType::Cylinder;
        return true;
    }
    if (lower == "cone") {
        outType = scene::PrimitiveType::Cone;
        return true;
    }
    if (lower == "plane") {
        outType = scene::PrimitiveType::Plane;
        return true;
    }
    return false;
}

[[nodiscard]] bool parseLightType(std::string_view raw, scene::LightType& outType) {
    const std::string lower = toLowerAscii(raw);
    if (lower == "point") {
        outType = scene::LightType::Point;
        return true;
    }
    if (lower == "directional" || lower == "sun") {
        outType = scene::LightType::Directional;
        return true;
    }
    if (lower == "area" || lower == "rect") {
        outType = scene::LightType::Area;
        return true;
    }
    return false;
}

void pushImageStatsTable(lua_State* L, const render::ImageQualityStats& st) {
    lua_newtable(L);
    setIntField(L, "width", static_cast<lua_Integer>(st.width));
    setIntField(L, "height", static_cast<lua_Integer>(st.height));
    setIntField(L, "pixelCount", static_cast<lua_Integer>(st.pixelCount));
    setIntField(L, "nanInfPixels", static_cast<lua_Integer>(st.nanInfPixels));
    setIntField(L, "clippedWhitePixels", static_cast<lua_Integer>(st.clippedWhitePixels));
    setNumberField(L, "clippedWhitePct", st.clippedWhitePct);
    setNumberField(L, "minLuminance", st.minLuminance);
    setNumberField(L, "meanLuminance", st.meanLuminance);
    setNumberField(L, "p50Luminance", st.p50Luminance);
    setNumberField(L, "p95Luminance", st.p95Luminance);
    setNumberField(L, "maxLuminance", st.maxLuminance);
    setDVec3Field(L, "meanRgb", st.meanRgb);
    setIntField(L, "fireflySpeckleCount", static_cast<lua_Integer>(st.fireflySpeckleCount));
    setNumberField(L, "laplacianSharpness", st.laplacianSharpness);
}

void pushAabbTable(lua_State* L, const core::Aabb& box) {
    lua_newtable(L);
    setBoolField(L, "valid", box.valid());
    setVec3Field(L, "min", box.valid() ? box.min : glm::vec3{0.0f});
    setVec3Field(L, "max", box.valid() ? box.max : glm::vec3{0.0f});
}

RsImage* pushNewImage(lua_State* L, uint32_t width, uint32_t height, std::vector<uint8_t> rgba8,
                      std::optional<render::ImageQualityStats> hdrStats = std::nullopt) {
    void* mem = lua_newuserdatauv(L, sizeof(RsImage), 0);
    auto* img = new (mem) RsImage{};
    img->width = width;
    img->height = height;
    img->rgba8 = std::move(rgba8);
    img->hdrStats = std::move(hdrStats);
    luaL_setmetatable(L, kImageMetatableName);
    return img;
}

RsImage* checkImageArg(lua_State* L, int idx) {
    return static_cast<RsImage*>(luaL_checkudata(L, idx, kImageMetatableName));
}

int luaImageGc(lua_State* L) {
    auto* img = static_cast<RsImage*>(luaL_checkudata(L, 1, kImageMetatableName));
    if (img != nullptr) {
        img->~RsImage();
    }
    return 0;
}

int luaImageWidth(lua_State* L) {
    const RsImage* img = checkImageArg(L, 1);
    lua_pushinteger(L, static_cast<lua_Integer>(img->width));
    return 1;
}

int luaImageHeight(lua_State* L) {
    const RsImage* img = checkImageArg(L, 1);
    lua_pushinteger(L, static_cast<lua_Integer>(img->height));
    return 1;
}

int luaImagePixel(lua_State* L) {
    const RsImage* img = checkImageArg(L, 1);
    const lua_Integer x = luaL_checkinteger(L, 2);
    const lua_Integer y = luaL_checkinteger(L, 3);
    if (x < 0 || static_cast<uint64_t>(x) >= static_cast<uint64_t>(img->width)) {
        return luaL_argerror(L, 2, "pixel x coordinate out of bounds");
    }
    if (y < 0 || static_cast<uint64_t>(y) >= static_cast<uint64_t>(img->height)) {
        return luaL_argerror(L, 3, "pixel y coordinate out of bounds");
    }
    const size_t offset =
        (static_cast<size_t>(y) * static_cast<size_t>(img->width) + static_cast<size_t>(x)) * 4u;
    if (offset + 3u >= img->rgba8.size()) {
        return luaL_error(L, "RsImage: backing pixel buffer is truncated");
    }
    lua_pushinteger(L, static_cast<lua_Integer>(img->rgba8[offset + 0u]));
    lua_pushinteger(L, static_cast<lua_Integer>(img->rgba8[offset + 1u]));
    lua_pushinteger(L, static_cast<lua_Integer>(img->rgba8[offset + 2u]));
    lua_pushinteger(L, static_cast<lua_Integer>(img->rgba8[offset + 3u]));
    return 4;
}

int luaImageSave(lua_State* L) {
    const RsImage* img = checkImageArg(L, 1);
    size_t pathLen = 0;
    const char* pathRaw = luaL_checklstring(L, 2, &pathLen);
    if (pathLen == 0u) {
        return luaL_argerror(L, 2, "output path cannot be empty");
    }

    bool failed = false;
    {
        std::string err;
        try {
            const std::filesystem::path outPath =
                io::utf8ToPathSafe(std::string_view{pathRaw, pathLen});
            std::error_code dirEc;
            if (outPath.has_parent_path() && !outPath.parent_path().empty()) {
                std::filesystem::create_directories(outPath.parent_path(), dirEc);
            }
            const auto res = io::saveRgba8ToPng(img->width, img->height, img->rgba8, outPath);
            if (res.isErr()) {
                err = "RsImage:save failed: " + res.error();
                failed = true;
            }
        } catch (const std::exception& ex) {
            err = std::string("RsImage:save failed: ") + ex.what();
            failed = true;
        } catch (...) {
            err = "RsImage:save failed: unknown C++ exception";
            failed = true;
        }
        if (failed) {
            lua_pushlstring(L, err.data(), err.size());
        }
    }
    if (failed) {
        return lua_error(L);
    }
    return 0;
}

int luaImageStats(lua_State* L) {
    const RsImage* img = checkImageArg(L, 1);
    bool failed = false;
    {
        std::string err;
        try {
            const render::ImageQualityStats st =
                img->hdrStats.has_value()
                    ? *img->hdrStats
                    : render::computeRgba8Stats(img->rgba8, img->width, img->height);
            pushImageStatsTable(L, st);
        } catch (const std::exception& ex) {
            err = std::string("RsImage:stats failed: ") + ex.what();
            failed = true;
        } catch (...) {
            err = "RsImage:stats failed: unknown C++ exception";
            failed = true;
        }
        if (failed) {
            lua_pushlstring(L, err.data(), err.size());
        }
    }
    if (failed) {
        return lua_error(L);
    }
    return 1;
}

int luaImageLoad(lua_State* L) {
    size_t pathLen = 0;
    const char* pathRaw = luaL_checklstring(L, 1, &pathLen);
    if (pathLen == 0u) {
        return luaL_argerror(L, 1, "image path cannot be empty");
    }

    bool failed = false;
    {
        std::string err;
        try {
            const std::filesystem::path inPath =
                io::utf8ToPathSafe(std::string_view{pathRaw, pathLen});
            auto texRes = io::loadTextureFromFile(inPath, scene::TextureColorSpace::Srgb);
            if (texRes.isErr()) {
                err = "rs.image.load failed: " + texRes.error();
                failed = true;
            } else {
                scene::Texture tex = std::move(texRes.value());
                const uint64_t expectedBytes =
                    static_cast<uint64_t>(tex.width) * static_cast<uint64_t>(tex.height) * 4u;
                if (tex.width == 0u || tex.height == 0u || tex.rgba8.size() != expectedBytes) {
                    err = "rs.image.load: loaded image did not contain valid RGBA8 data";
                    failed = true;
                } else {
                    pushNewImage(L, tex.width, tex.height, std::move(tex.rgba8));
                }
            }
        } catch (const std::exception& ex) {
            err = std::string("rs.image.load failed: ") + ex.what();
            failed = true;
        } catch (...) {
            err = "rs.image.load failed: unknown C++ exception";
            failed = true;
        }
        if (failed) {
            lua_pushlstring(L, err.data(), err.size());
        }
    }
    if (failed) {
        return lua_error(L);
    }
    return 1;
}

int luaImageDiff(lua_State* L) {
    const RsImage* imgA = checkImageArg(L, 1);
    const RsImage* imgB = checkImageArg(L, 2);
    if (!lua_isnoneornil(L, 3)) {
        luaL_checktype(L, 3, LUA_TTABLE);
    }
    if (imgA->width != imgB->width || imgA->height != imgB->height) {
        return luaL_error(L, "rs.image.diff: image dimensions mismatch (%ux%u vs %ux%u)",
                          imgA->width, imgA->height, imgB->width, imgB->height);
    }
    if (imgA->width == 0u || imgA->height == 0u) {
        return luaL_error(L, "rs.image.diff: cannot diff empty images");
    }

    bool failed = false;
    {
        std::string err;
        try {
            float amplify = 8.0f;
            std::string outputPathStr;
            bool hasOutputPath = false;

            if (!lua_isnoneornil(L, 3)) {
                if (!readOptionalFloatField(L, 3, "amplify", amplify, err, 0.0f, 1024.0f) ||
                    !readOptionalStringField(L, 3, "output", outputPathStr, hasOutputPath, err)) {
                    failed = true;
                }
            }

            if (!failed) {
                std::vector<uint8_t> heatmapRgba8;
                const render::ImageDiffStats diff = render::computeRgba8Diff(
                    imgA->rgba8, imgB->rgba8, imgA->width, imgA->height, amplify, &heatmapRgba8);

                if (hasOutputPath && !outputPathStr.empty()) {
                    const std::filesystem::path outPath = io::utf8ToPathSafe(outputPathStr);
                    std::error_code dirEc;
                    if (outPath.has_parent_path() && !outPath.parent_path().empty()) {
                        std::filesystem::create_directories(outPath.parent_path(), dirEc);
                    }
                    const auto saveRes =
                        io::saveRgba8ToPng(imgA->width, imgA->height, heatmapRgba8, outPath);
                    if (saveRes.isErr()) {
                        err = "rs.image.diff: failed to save heatmap: " + saveRes.error();
                        failed = true;
                    }
                }

                if (!failed) {
                    lua_newtable(L);
                    setIntField(L, "width", static_cast<lua_Integer>(diff.width));
                    setIntField(L, "height", static_cast<lua_Integer>(diff.height));
                    setNumberField(L, "mae", diff.mae);
                    setNumberField(L, "rmse", diff.rmse);
                    setNumberField(L, "psnrDb", diff.psnrDb);
                    setNumberField(L, "maxChannelDelta", diff.maxChannelDelta);
                    setNumberField(L, "meanLumRatio", diff.meanLumRatio);
                    setIntField(L, "differentPixels",
                                static_cast<lua_Integer>(diff.differentPixels));

                    pushNewImage(L, imgA->width, imgA->height, std::move(heatmapRgba8));
                }
            }
        } catch (const std::exception& ex) {
            err = std::string("rs.image.diff failed: ") + ex.what();
            failed = true;
        } catch (...) {
            err = "rs.image.diff failed: unknown C++ exception";
            failed = true;
        }
        if (failed) {
            lua_pushlstring(L, err.data(), err.size());
        }
    }
    if (failed) {
        return lua_error(L);
    }
    return 2;
}

int luaTracebackHandler(lua_State* L) {
    const char* msg = lua_tostring(L, 1);
    if (msg == nullptr) {
        if (luaL_callmeta(L, 1, "__tostring") && lua_type(L, -1) == LUA_TSTRING) {
            return 1;
        }
        msg = lua_pushfstring(L, "(error object is a %s value)", luaL_typename(L, 1));
    }
    luaL_traceback(L, L, msg, 1);
    return 1;
}

} // namespace

struct LuaEngine::Impl {
    scene::Scene& scene;
    lua_State* L = nullptr;
    lua_State* co = nullptr;
    int coroutineRef = LUA_NOREF;

    explicit Impl(scene::Scene& targetScene) : scene(targetScene) {
        L = luaL_newstate();
        if (L == nullptr) {
            throw std::runtime_error("Failed to allocate Lua 5.4 state");
        }
        luaL_openlibs(L);
        registerImageMetatable();
        registerCoreModules();
    }

    ~Impl() {
        clearCoroutine();
        if (L != nullptr) {
            lua_close(L);
            L = nullptr;
        }
    }

    void clearCoroutine() noexcept {
        if (L != nullptr && coroutineRef != LUA_NOREF) {
            luaL_unref(L, LUA_REGISTRYINDEX, coroutineRef);
        }
        coroutineRef = LUA_NOREF;
        co = nullptr;
    }

    static Impl* fromUpvalue(lua_State* state) noexcept {
        return static_cast<Impl*>(lua_touserdata(state, lua_upvalueindex(1)));
    }

    void registerImageMetatable() {
        if (luaL_newmetatable(L, kImageMetatableName) != 0) {
            lua_pushcfunction(L, &luaImageGc);
            lua_setfield(L, -2, "__gc");

            lua_newtable(L);
            lua_pushcfunction(L, &luaImageWidth);
            lua_setfield(L, -2, "width");
            lua_pushcfunction(L, &luaImageHeight);
            lua_setfield(L, -2, "height");
            lua_pushcfunction(L, &luaImagePixel);
            lua_setfield(L, -2, "pixel");
            lua_pushcfunction(L, &luaImageSave);
            lua_setfield(L, -2, "save");
            lua_pushcfunction(L, &luaImageStats);
            lua_setfield(L, -2, "stats");
            lua_setfield(L, -2, "__index");
        }
        lua_pop(L, 1);
    }

    // ==================== rs.scene ====================

    static int luaSceneReset(lua_State* L) {
        auto* self = fromUpvalue(L);
        bool failed = false;
        {
            std::string err;
            try {
                self->scene = scene::Scene::createDefaultScene();
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.reset: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.reset: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSceneClear(lua_State* L) {
        auto* self = fromUpvalue(L);
        bool failed = false;
        {
            std::string err;
            try {
                self->scene = scene::Scene{};
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.clear: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.clear: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSceneLoad(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        if (len == 0u) {
            return luaL_argerror(L, 1, "scene path cannot be empty");
        }

        bool failed = false;
        {
            std::string err;
            try {
                const std::filesystem::path p = io::utf8ToPathSafe(std::string_view{raw, len});
                auto res = io::loadProjectFromFile(p);
                if (res.isErr()) {
                    err = "rs.scene.load failed: " + res.error();
                    failed = true;
                } else {
                    self->scene = std::move(res.value());
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.load: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.load: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSceneSave(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        if (len == 0u) {
            return luaL_argerror(L, 1, "scene path cannot be empty");
        }

        bool failed = false;
        {
            std::string err;
            try {
                const std::filesystem::path p = io::utf8ToPathSafe(std::string_view{raw, len});
                std::error_code dirEc;
                if (p.has_parent_path() && !p.parent_path().empty()) {
                    std::filesystem::create_directories(p.parent_path(), dirEc);
                }
                const auto res = io::saveProjectToFile(self->scene, p);
                if (res.isErr()) {
                    err = "rs.scene.save failed: " + res.error();
                    failed = true;
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.save: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.save: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSceneImportModel(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        if (len == 0u) {
            return luaL_argerror(L, 1, "model path cannot be empty");
        }
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                io::MeshImportOptions opts{};
                if (!lua_isnoneornil(L, 2)) {
                    if (!readOptionalBoolFieldStrict(L, 2, "normalizeScale", opts.normalizeScale,
                                                     err) ||
                        !readOptionalFloatField(L, 2, "targetMaxExtent", opts.targetMaxExtent, err,
                                                1e-3f, 1e5f) ||
                        !readOptionalBoolFieldStrict(L, 2, "placeOnGroundPlane",
                                                     opts.placeOnGroundPlane, err) ||
                        !readOptionalBoolFieldStrict(L, 2, "centerXZ", opts.centerXZ, err)) {
                        failed = true;
                    }
                }
                if (!failed) {
                    const std::filesystem::path p = io::utf8ToPathSafe(std::string_view{raw, len});
                    auto res = io::importModelIntoScene(p, self->scene, opts);
                    if (res.isErr()) {
                        err = "rs.scene.importModel failed: " + res.error();
                        failed = true;
                    } else {
                        const io::MeshImportSummary& s = res.value();
                        lua_newtable(L);

                        lua_createtable(L, static_cast<int>(s.addedObjects.size()), 0);
                        for (size_t i = 0; i < s.addedObjects.size(); ++i) {
                            lua_pushinteger(L, static_cast<lua_Integer>(s.addedObjects[i].value));
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "objectIds");

                        lua_createtable(L, static_cast<int>(s.addedMeshes.size()), 0);
                        for (size_t i = 0; i < s.addedMeshes.size(); ++i) {
                            lua_pushinteger(L, static_cast<lua_Integer>(s.addedMeshes[i].value));
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "meshIds");

                        lua_createtable(L, static_cast<int>(s.addedMaterials.size()), 0);
                        for (size_t i = 0; i < s.addedMaterials.size(); ++i) {
                            lua_pushinteger(L, static_cast<lua_Integer>(s.addedMaterials[i].value));
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "materialIds");

                        lua_createtable(L, static_cast<int>(s.addedTextures.size()), 0);
                        for (size_t i = 0; i < s.addedTextures.size(); ++i) {
                            lua_pushinteger(L, static_cast<lua_Integer>(s.addedTextures[i].value));
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "textureIds");

                        setIntField(L, "totalVertices", static_cast<lua_Integer>(s.totalVertices));
                        setIntField(L, "totalTriangles",
                                    static_cast<lua_Integer>(s.totalTriangles));

                        lua_createtable(L, static_cast<int>(s.warnings.size()), 0);
                        for (size_t i = 0; i < s.warnings.size(); ++i) {
                            lua_pushlstring(L, s.warnings[i].data(), s.warnings[i].size());
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "warnings");
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.importModel: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.importModel: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaSceneLoadHdri(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        if (len == 0u) {
            return luaL_argerror(L, 1, "HDRI path cannot be empty");
        }

        bool failed = false;
        {
            std::string err;
            try {
                const std::filesystem::path p = io::utf8ToPathSafe(std::string_view{raw, len});
                auto texRes = io::loadEnvironmentMapFromFile(p);
                if (texRes.isErr()) {
                    err = "rs.scene.loadHdri failed: " + texRes.error();
                    failed = true;
                } else {
                    const core::TextureId texId = self->scene.addTexture(std::move(texRes.value()));
                    self->scene.renderSettings().environmentTextureId = texId;
                    lua_pushinteger(L, static_cast<lua_Integer>(texId.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.loadHdri: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.loadHdri: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaSceneAddMaterial(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (!lua_isnoneornil(L, 1)) {
            luaL_checktype(L, 1, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                scene::Material mat{};
                if (!lua_isnoneornil(L, 1)) {
                    bool nameSet = false;
                    if (!readOptionalStringField(L, 1, "name", mat.name, nameSet, err) ||
                        !readOptionalVec3Field(L, 1, "albedo", mat.albedo, err) ||
                        !readOptionalVec3Field(L, 1, "specular", mat.specular, err) ||
                        !readOptionalFloatField(L, 1, "shininess", mat.shininess, err, 1.0f,
                                                4096.0f) ||
                        !readOptionalFloatField(L, 1, "metallic", mat.metallic, err, 0.0f, 1.0f) ||
                        !readOptionalFloatField(L, 1, "roughness", mat.roughness, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "reflectivity", mat.reflectivity, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "transmission", mat.transmission, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "ior", mat.ior, err, 1.0f, 5.0f) ||
                        !readOptionalVec3Field(L, 1, "emission", mat.emission, err) ||
                        !readOptionalFloatField(L, 1, "emissiveStrength", mat.emissiveStrength, err,
                                                0.0f, 1e6f) ||
                        !readOptionalFloatField(L, 1, "clearcoat", mat.clearcoat, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "clearcoatRoughness", mat.clearcoatRoughness,
                                                err, 0.0f, 1.0f) ||
                        !readOptionalFloatField(L, 1, "anisotropy", mat.anisotropy, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "anisotropyRotationDeg",
                                                mat.anisotropyRotationDeg, err, -360.0f, 360.0f) ||
                        !readOptionalVec3Field(L, 1, "volumeAttenuationColor",
                                               mat.volumeAttenuationColor, err) ||
                        !readOptionalFloatField(L, 1, "volumeAttenuationDistance",
                                                mat.volumeAttenuationDistance, err, 0.0f, 1e6f)) {
                        failed = true;
                    }
                }
                if (!failed) {
                    const core::MaterialId id = self->scene.addMaterial(std::move(mat));
                    lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addMaterial: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.addMaterial: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaSceneAddObject(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t primLen = 0;
        const char* primRaw = luaL_checklstring(L, 1, &primLen);
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                scene::PrimitiveType prim = scene::PrimitiveType::Sphere;
                if (!parsePrimitiveType(std::string_view{primRaw, primLen}, prim)) {
                    err = "rs.scene.addObject: unknown primitive '" +
                          std::string(primRaw, primLen) +
                          "' (expected sphere, box, cylinder, cone, or plane)";
                    failed = true;
                } else {
                    std::string name;
                    bool nameSet = false;
                    core::Transform xf{};
                    uint64_t matIdRaw = 0;
                    bool matIdSet = false;
                    bool visible = true;

                    if (!lua_isnoneornil(L, 2)) {
                        if (!readOptionalStringField(L, 2, "name", name, nameSet, err) ||
                            !readOptionalVec3Field(L, 2, "position", xf.position, err) ||
                            !readOptionalVec3Field(L, 2, "rotation", xf.rotationDeg, err) ||
                            !readOptionalVec3Field(L, 2, "scale", xf.scale, err, true) ||
                            !readOptionalUint64Field(L, 2, "materialId", matIdRaw, matIdSet, err) ||
                            !readOptionalBoolFieldStrict(L, 2, "visible", visible, err)) {
                            failed = true;
                        }
                    }

                    core::MaterialId matId{};
                    if (!failed && matIdSet) {
                        matId = core::MaterialId{matIdRaw};
                        if (self->scene.findMaterial(matId) == nullptr) {
                            err = "rs.scene.addObject: unknown materialId " +
                                  std::to_string(matIdRaw);
                            failed = true;
                        }
                    }

                    if (!failed) {
                        const core::ObjectId id =
                            self->scene.addObject(prim, nameSet ? name : std::string{}, xf, matId);
                        if (auto* obj = self->scene.findObject(id)) {
                            obj->visible = visible;
                        }
                        lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addObject: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.addObject: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaSceneUpdateObject(lua_State* L) {
        auto* self = fromUpvalue(L);
        const lua_Integer idArg = luaL_checkinteger(L, 1);
        if (idArg <= 0) {
            return luaL_argerror(L, 1, "object id must be a positive integer");
        }
        luaL_checktype(L, 2, LUA_TTABLE);

        bool failed = false;
        {
            std::string err;
            try {
                scene::SceneObject* obj =
                    self->scene.findObject(core::ObjectId{static_cast<uint64_t>(idArg)});
                if (obj == nullptr) {
                    err = "rs.scene.updateObject: no object with id " + std::to_string(idArg);
                    failed = true;
                } else {
                    scene::SceneObject patched = *obj;
                    bool nameSet = false;
                    uint64_t matIdRaw = 0;
                    bool matIdSet = false;

                    if (!readOptionalStringField(L, 2, "name", patched.name, nameSet, err) ||
                        !readOptionalVec3Field(L, 2, "position", patched.transform.position, err) ||
                        !readOptionalVec3Field(L, 2, "rotation", patched.transform.rotationDeg,
                                               err) ||
                        !readOptionalVec3Field(L, 2, "scale", patched.transform.scale, err, true) ||
                        !readOptionalUint64Field(L, 2, "materialId", matIdRaw, matIdSet, err) ||
                        !readOptionalBoolFieldStrict(L, 2, "visible", patched.visible, err)) {
                        failed = true;
                    }
                    if (!failed && matIdSet) {
                        const core::MaterialId mid{matIdRaw};
                        if (self->scene.findMaterial(mid) == nullptr) {
                            err = "rs.scene.updateObject: unknown materialId " +
                                  std::to_string(matIdRaw);
                            failed = true;
                        } else {
                            patched.materialId = mid;
                        }
                    }
                    if (!failed) {
                        *obj = std::move(patched);
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.updateObject: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.updateObject: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSceneRemoveObject(lua_State* L) {
        auto* self = fromUpvalue(L);
        const lua_Integer idArg = luaL_checkinteger(L, 1);
        if (idArg <= 0) {
            return luaL_argerror(L, 1, "object id must be a positive integer");
        }
        const bool removed = self->scene.removeObject(core::ObjectId{static_cast<uint64_t>(idArg)});
        lua_pushboolean(L, removed ? 1 : 0);
        return 1;
    }

    static int luaSceneObjects(lua_State* L) {
        auto* self = fromUpvalue(L);
        const auto& objs = self->scene.objects();
        lua_createtable(L, static_cast<int>(objs.size()), 0);
        for (size_t i = 0; i < objs.size(); ++i) {
            const scene::SceneObject& obj = objs[i];
            lua_newtable(L);
            setIntField(L, "id", static_cast<lua_Integer>(obj.id.value));
            setStringField(L, "name", obj.name);
            setStringField(L, "primitive", scene::primitiveTypeName(obj.primitive));
            setIntField(L, "materialId", static_cast<lua_Integer>(obj.materialId.value));
            setBoolField(L, "visible", obj.visible);
            setVec3Field(L, "position", obj.transform.position);
            setVec3Field(L, "rotation", obj.transform.rotationDeg);
            setVec3Field(L, "scale", obj.transform.scale);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
        }
        return 1;
    }

    static int luaSceneAddLight(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t typeLen = 0;
        const char* typeRaw = luaL_checklstring(L, 1, &typeLen);
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                scene::LightType lt = scene::LightType::Point;
                if (!parseLightType(std::string_view{typeRaw, typeLen}, lt)) {
                    err = "rs.scene.addLight: unknown light type '" +
                          std::string(typeRaw, typeLen) +
                          "' (expected point, directional, or area)";
                    failed = true;
                } else {
                    std::string name;
                    bool nameSet = false;
                    core::Transform xf{};
                    glm::vec3 color{1.0f, 0.98f, 0.95f};
                    float intensity = 2.0f;
                    float radius = 0.0f;
                    float angularRadiusDeg = 0.0f;
                    float width = 2.0f;
                    float height = 2.0f;
                    bool doubleSided = false;
                    bool enabled = true;

                    if (!lua_isnoneornil(L, 2)) {
                        if (!readOptionalStringField(L, 2, "name", name, nameSet, err) ||
                            !readOptionalVec3Field(L, 2, "position", xf.position, err) ||
                            !readOptionalVec3Field(L, 2, "rotation", xf.rotationDeg, err) ||
                            !readOptionalVec3Field(L, 2, "color", color, err) ||
                            !readOptionalFloatField(L, 2, "intensity", intensity, err, 0.0f,
                                                    1e7f) ||
                            !readOptionalFloatField(L, 2, "radius", radius, err, 0.0f, 1e4f) ||
                            !readOptionalFloatField(L, 2, "angularRadiusDeg", angularRadiusDeg, err,
                                                    0.0f, 89.0f) ||
                            !readOptionalFloatField(L, 2, "width", width, err, 1e-4f, 1e4f) ||
                            !readOptionalFloatField(L, 2, "height", height, err, 1e-4f, 1e4f) ||
                            !readOptionalBoolFieldStrict(L, 2, "doubleSided", doubleSided, err) ||
                            !readOptionalBoolFieldStrict(L, 2, "enabled", enabled, err)) {
                            failed = true;
                        }
                    }

                    if (!failed) {
                        const core::LightId id =
                            self->scene.addLight(lt, nameSet ? name : std::string{}, xf);
                        if (auto* light = self->scene.findLight(id)) {
                            light->color = color;
                            light->intensity = intensity;
                            light->radius = radius;
                            light->angularRadiusDeg = angularRadiusDeg;
                            light->width = width;
                            light->height = height;
                            light->doubleSided = doubleSided;
                            light->enabled = enabled;
                        }
                        lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addLight: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.addLight: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaSceneRemoveLight(lua_State* L) {
        auto* self = fromUpvalue(L);
        const lua_Integer idArg = luaL_checkinteger(L, 1);
        if (idArg <= 0) {
            return luaL_argerror(L, 1, "light id must be a positive integer");
        }
        const bool removed = self->scene.removeLight(core::LightId{static_cast<uint64_t>(idArg)});
        lua_pushboolean(L, removed ? 1 : 0);
        return 1;
    }

    static int luaSceneLights(lua_State* L) {
        auto* self = fromUpvalue(L);
        const auto& lights = self->scene.lights();
        lua_createtable(L, static_cast<int>(lights.size()), 0);
        for (size_t i = 0; i < lights.size(); ++i) {
            const scene::Light& l = lights[i];
            lua_newtable(L);
            setIntField(L, "id", static_cast<lua_Integer>(l.id.value));
            setStringField(L, "name", l.name);
            setStringField(L, "type", scene::lightTypeName(l.type));
            setBoolField(L, "enabled", l.enabled);
            setVec3Field(L, "position", l.transform.position);
            setVec3Field(L, "rotation", l.transform.rotationDeg);
            setVec3Field(L, "color", l.color);
            setNumberField(L, "intensity", static_cast<double>(l.intensity));
            setNumberField(L, "radius", static_cast<double>(l.radius));
            setNumberField(L, "angularRadiusDeg", static_cast<double>(l.angularRadiusDeg));
            setNumberField(L, "width", static_cast<double>(l.width));
            setNumberField(L, "height", static_cast<double>(l.height));
            setBoolField(L, "doubleSided", l.doubleSided);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
        }
        return 1;
    }

    static int luaSceneHealth(lua_State* L) {
        auto* self = fromUpvalue(L);
        bool failed = false;
        {
            std::string err;
            try {
                const render::SceneHealthReport rep = render::inspectSceneHealth(self->scene);
                lua_newtable(L);
                setIntField(L, "objectCount", static_cast<lua_Integer>(rep.objectCount));
                setIntField(L, "visibleObjectCount",
                            static_cast<lua_Integer>(rep.visibleObjectCount));
                setIntField(L, "materialCount", static_cast<lua_Integer>(rep.materialCount));
                setIntField(L, "lightCount", static_cast<lua_Integer>(rep.lightCount));
                setIntField(L, "meshCount", static_cast<lua_Integer>(rep.meshCount));
                setIntField(L, "textureCount", static_cast<lua_Integer>(rep.textureCount));

                pushAabbTable(L, rep.sceneBounds);
                lua_setfield(L, -2, "bounds");

                lua_createtable(L, static_cast<int>(rep.objects.size()), 0);
                for (size_t i = 0; i < rep.objects.size(); ++i) {
                    const render::ObjectHealthInfo& o = rep.objects[i];
                    lua_newtable(L);
                    setIntField(L, "id", static_cast<lua_Integer>(o.id));
                    setStringField(L, "name", o.name);
                    setStringField(L, "primitive", o.primitive);
                    setIntField(L, "materialId", static_cast<lua_Integer>(o.materialId));
                    setStringField(L, "materialName", o.materialName);
                    setBoolField(L, "visible", o.visible);
                    pushAabbTable(L, o.worldBounds);
                    lua_setfield(L, -2, "worldBounds");
                    setIntField(L, "triangleCount", static_cast<lua_Integer>(o.triangleCount));
                    setIntField(L, "vertexCount", static_cast<lua_Integer>(o.vertexCount));
                    setIntField(L, "tiltedNormalVertices",
                                static_cast<lua_Integer>(o.tiltedNormalVertices));
                    setNumberField(L, "tiltedNormalPct", o.tiltedNormalPct);
                    setIntField(L, "nonFiniteVertices",
                                static_cast<lua_Integer>(o.nonFiniteVertices));
                    setBoolField(L, "missingMesh", o.missingMesh);
                    setBoolField(L, "missingMaterial", o.missingMaterial);
                    lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                }
                lua_setfield(L, -2, "objects");

                lua_createtable(L, static_cast<int>(rep.warnings.size()), 0);
                for (size_t i = 0; i < rep.warnings.size(); ++i) {
                    lua_pushlstring(L, rep.warnings[i].data(), rep.warnings[i].size());
                    lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                }
                lua_setfield(L, -2, "warnings");
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.health: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.scene.health: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    // ==================== rs.camera ====================

    static int luaCameraGet(lua_State* L) {
        auto* self = fromUpvalue(L);
        const scene::Camera& cam = self->scene.renderCamera();
        lua_newtable(L);
        setVec3Field(L, "position", cam.position);
        setVec3Field(L, "target", cam.target);
        setVec3Field(L, "up", cam.up);
        setNumberField(L, "fovYDeg", static_cast<double>(cam.fovYDeg));
        setNumberField(L, "nearPlane", static_cast<double>(cam.nearPlane));
        setNumberField(L, "farPlane", static_cast<double>(cam.farPlane));
        setStringField(L, "projection",
                       cam.projection == scene::ProjectionType::Orthographic ? "orthographic"
                                                                             : "perspective");
        setNumberField(L, "orthoHalfHeight", static_cast<double>(cam.orthoHalfHeight));
        return 1;
    }

    static int luaCameraSet(lua_State* L) {
        auto* self = fromUpvalue(L);
        luaL_checktype(L, 1, LUA_TTABLE);

        bool failed = false;
        {
            std::string err;
            try {
                scene::Camera cam = self->scene.renderCamera();
                std::string projStr;
                bool projSet = false;
                if (!readOptionalVec3Field(L, 1, "position", cam.position, err) ||
                    !readOptionalVec3Field(L, 1, "target", cam.target, err) ||
                    !readOptionalVec3Field(L, 1, "up", cam.up, err) ||
                    !readOptionalFloatField(L, 1, "fovYDeg", cam.fovYDeg, err, 1.0f, 175.0f) ||
                    !readOptionalFloatField(L, 1, "nearPlane", cam.nearPlane, err, 1e-5f, 1e5f) ||
                    !readOptionalFloatField(L, 1, "farPlane", cam.farPlane, err, 1e-4f, 1e7f) ||
                    !readOptionalFloatField(L, 1, "orthoHalfHeight", cam.orthoHalfHeight, err,
                                            1e-3f, 1e6f) ||
                    !readOptionalStringField(L, 1, "projection", projStr, projSet, err)) {
                    failed = true;
                }
                if (!failed && projSet) {
                    const std::string lower = toLowerAscii(projStr);
                    if (lower == "perspective") {
                        cam.projection = scene::ProjectionType::Perspective;
                    } else if (lower == "orthographic" || lower == "ortho") {
                        cam.projection = scene::ProjectionType::Orthographic;
                    } else {
                        err = "rs.camera.set: unknown projection '" + projStr +
                              "' (expected 'perspective' or 'orthographic')";
                        failed = true;
                    }
                }
                if (!failed && cam.farPlane <= cam.nearPlane) {
                    err = "rs.camera.set: farPlane must be greater than nearPlane";
                    failed = true;
                }
                if (!failed && glm::length(cam.up) < 1e-6f) {
                    err = "rs.camera.set: up vector cannot be zero-length";
                    failed = true;
                }
                if (!failed) {
                    self->scene.renderCamera() = cam;
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.camera.set: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.camera.set: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaCameraLookAt(lua_State* L) {
        auto* self = fromUpvalue(L);
        luaL_checktype(L, 1, LUA_TTABLE);
        luaL_checktype(L, 2, LUA_TTABLE);
        if (!lua_isnoneornil(L, 3)) {
            luaL_checktype(L, 3, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                glm::vec3 pos{0.0f};
                glm::vec3 target{0.0f};
                glm::vec3 up{0.0f, 1.0f, 0.0f};
                if (!readVec3At(L, 1, pos, err, "pos") ||
                    !readVec3At(L, 2, target, err, "target") ||
                    (!lua_isnoneornil(L, 3) && !readVec3At(L, 3, up, err, "up"))) {
                    failed = true;
                } else if (glm::length(target - pos) < 1e-6f) {
                    err = "rs.camera.lookAt: pos and target cannot coincide";
                    failed = true;
                } else if (glm::length(up) < 1e-6f) {
                    err = "rs.camera.lookAt: up vector cannot be zero-length";
                    failed = true;
                } else {
                    scene::Camera& cam = self->scene.renderCamera();
                    cam.position = pos;
                    cam.target = target;
                    cam.up = glm::normalize(up);
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.camera.lookAt: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.camera.lookAt: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    // ==================== rs.render ====================

    static int luaRenderEngines(lua_State* L) {
        const auto engines = render::availableRenderEngines();
        lua_createtable(L, static_cast<int>(engines.size()), 0);
        for (size_t i = 0; i < engines.size(); ++i) {
            lua_newtable(L);
            setStringField(L, "id", engines[i].id);
            setStringField(L, "displayName", engines[i].displayName);
            setStringField(L, "details", engines[i].details);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
        }
        return 1;
    }

    static int luaRenderRender(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (!lua_isnoneornil(L, 1)) {
            luaL_checktype(L, 1, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                std::string engineId = "pathtracer_cpu";
                bool engineSet = false;
                std::string outputPathStr;
                bool hasOutputPath = false;

                if (!lua_isnoneornil(L, 1)) {
                    if (!readOptionalStringField(L, 1, "engine", engineId, engineSet, err) ||
                        !readOptionalStringField(L, 1, "output", outputPathStr, hasOutputPath,
                                                 err)) {
                        failed = true;
                    }
                }

                render::RenderConfig cfg =
                    render::RenderConfig::fromSceneSettings(self->scene.renderSettings(), engineId);
                // Sensible fast defaults for script calls unless explicitly overridden
                cfg.width = kDefaultRenderWidth;
                cfg.height = kDefaultRenderHeight;
                cfg.samplesPerPixel = 16u;

                if (!failed && !lua_isnoneornil(L, 1)) {
                    if (!readOptionalUintField(L, 1, "width", cfg.width, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 1, "height", cfg.height, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 1, "spp", cfg.samplesPerPixel, err, 1u, 16384u) ||
                        !readOptionalUintField(L, 1, "samples", cfg.samplesPerPixel, err, 1u,
                                               16384u) ||
                        !readOptionalUintField(L, 1, "bounces", cfg.pathTracerBounces, err, 1u,
                                               64u) ||
                        !readOptionalUintField(L, 1, "maxDepth", cfg.maxDepth, err, 1u, 32u) ||
                        !readOptionalBoolFieldStrict(L, 1, "denoise", cfg.enableDenoise, err) ||
                        !readOptionalFloatField(L, 1, "denoiseStrength", cfg.denoiseStrength, err,
                                                0.25f, 3.0f) ||
                        !readOptionalUintField(L, 1, "denoisePasses", cfg.denoisePasses, err, 1u,
                                               5u) ||
                        !readOptionalFloatField(L, 1, "fireflyClamp", cfg.fireflyClamp, err, 0.0f,
                                                1e6f) ||
                        !readOptionalBoolFieldStrict(L, 1, "nee", cfg.enableNextEventEstimation,
                                                     err) ||
                        !readOptionalBoolFieldStrict(L, 1, "hdriImportanceSampling",
                                                     cfg.enableHdriImportanceSampling, err) ||
                        !readOptionalBoolFieldStrict(L, 1, "useBvh", cfg.useBvh, err) ||
                        !readOptionalBoolFieldStrict(L, 1, "dof", cfg.enableDof, err) ||
                        !readOptionalFloatField(L, 1, "aperture", cfg.aperture, err, 0.0f, 10.0f) ||
                        !readOptionalFloatField(L, 1, "focusDistance", cfg.focusDistance, err,
                                                0.05f, 1e6f) ||
                        !readOptionalBoolFieldStrict(L, 1, "fog", cfg.enableFog, err) ||
                        !readOptionalFloatField(L, 1, "exposure", cfg.exposure, err, 1e-4f, 1e4f) ||
                        !readOptionalBoolFieldStrict(L, 1, "acesToneMap", cfg.acesToneMap, err) ||
                        !readOptionalUintField(L, 1, "threads", cfg.threadCount, err, 0u, 256u)) {
                        failed = true;
                    }
                }

                if (!failed) {
                    auto engineRes = render::createRenderEngine(engineId);
                    if (engineRes.isErr()) {
                        err = "rs.render.render: " + engineRes.error();
                        failed = true;
                    } else {
                        auto engine = std::move(engineRes.value());
                        auto snapshot = render::SceneSnapshot::buildFromScene(self->scene);
                        scene::Framebuffer fb;
                        const auto startRes = engine->startRender(snapshot, cfg, fb);
                        if (startRes.isErr()) {
                            err = "rs.render.render failed to start: " + startRes.error();
                            failed = true;
                        } else {
                            engine->wait();
                            const render::RenderProgress prog = engine->progress();
                            if (prog.state != render::RenderState::Completed) {
                                err = "rs.render.render did not complete: " +
                                      (prog.errorMessage.empty() ? std::string("failed/cancelled")
                                                                 : prog.errorMessage);
                                failed = true;
                            } else {
                                std::vector<uint8_t> rgba8;
                                uint32_t outW = 0;
                                uint32_t outH = 0;
                                if (!fb.copyRgba8(rgba8, outW, outH)) {
                                    err = "rs.render.render produced an empty framebuffer";
                                    failed = true;
                                } else {
                                    if (hasOutputPath && !outputPathStr.empty()) {
                                        const std::filesystem::path outPath =
                                            io::utf8ToPathSafe(outputPathStr);
                                        std::error_code dirEc;
                                        if (outPath.has_parent_path() &&
                                            !outPath.parent_path().empty()) {
                                            std::filesystem::create_directories(
                                                outPath.parent_path(), dirEc);
                                        }
                                        const auto saveRes =
                                            io::saveRgba8ToPng(outW, outH, rgba8, outPath);
                                        if (saveRes.isErr()) {
                                            err = "rs.render.render failed to save output PNG: " +
                                                  saveRes.error();
                                            failed = true;
                                        }
                                    }
                                    if (!failed) {
                                        const render::ImageQualityStats hdrStats =
                                            render::computeFramebufferStats(fb);
                                        pushNewImage(L, outW, outH, std::move(rgba8), hdrStats);

                                        lua_newtable(L);
                                        setStringField(L, "engine", engineId);
                                        setIntField(L, "width", static_cast<lua_Integer>(outW));
                                        setIntField(L, "height", static_cast<lua_Integer>(outH));
                                        setNumberField(L, "elapsedMs", prog.elapsedMs);
                                        setNumberField(L, "setupTimeMs", prog.setupTimeMs);
                                        setIntField(L, "raysCast",
                                                    static_cast<lua_Integer>(prog.raysCast));
                                        setIntField(
                                            L, "samplesEvaluated",
                                            static_cast<lua_Integer>(prog.samplesEvaluated));
                                        const double mRaysPerSec =
                                            prog.elapsedMs > 1e-6
                                                ? (static_cast<double>(prog.raysCast) /
                                                   (prog.elapsedMs * 1000.0))
                                                : 0.0;
                                        setNumberField(L, "mRaysPerSec", mRaysPerSec);
                                    }
                                }
                            }
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.render: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.render.render: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 2;
    }

    static int luaRenderAov(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t modeLen = 0;
        const char* modeRaw = luaL_checklstring(L, 1, &modeLen);
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                render::DiagnosticAovMode mode = render::DiagnosticAovMode::Albedo;
                if (!render::parseDiagnosticAovMode(std::string_view{modeRaw, modeLen}, mode)) {
                    err = "rs.render.aov: unknown mode '" + std::string(modeRaw, modeLen) +
                          "' (expected albedo, shading-normals, geom-normals, normal-deviation, "
                          "depth, or object-id)";
                    failed = true;
                } else {
                    render::RenderConfig cfg = render::RenderConfig::fromSceneSettings(
                        self->scene.renderSettings(), "pathtracer_cpu");
                    cfg.width = kDefaultRenderWidth;
                    cfg.height = kDefaultRenderHeight;
                    std::string outputPathStr;
                    bool hasOutputPath = false;

                    if (!lua_isnoneornil(L, 2)) {
                        if (!readOptionalUintField(L, 2, "width", cfg.width, err, 1u,
                                                   kMaxLuaRenderDim) ||
                            !readOptionalUintField(L, 2, "height", cfg.height, err, 1u,
                                                   kMaxLuaRenderDim) ||
                            !readOptionalStringField(L, 2, "output", outputPathStr, hasOutputPath,
                                                     err)) {
                            failed = true;
                        }
                    }

                    if (!failed) {
                        scene::Framebuffer fb;
                        render::renderDiagnosticAov(self->scene, cfg, mode, fb);
                        std::vector<uint8_t> rgba8;
                        uint32_t outW = 0;
                        uint32_t outH = 0;
                        if (!fb.copyRgba8(rgba8, outW, outH)) {
                            err = "rs.render.aov produced an empty framebuffer";
                            failed = true;
                        } else {
                            if (hasOutputPath && !outputPathStr.empty()) {
                                const std::filesystem::path outPath =
                                    io::utf8ToPathSafe(outputPathStr);
                                std::error_code dirEc;
                                if (outPath.has_parent_path() && !outPath.parent_path().empty()) {
                                    std::filesystem::create_directories(outPath.parent_path(),
                                                                        dirEc);
                                }
                                const auto saveRes = io::saveRgba8ToPng(outW, outH, rgba8, outPath);
                                if (saveRes.isErr()) {
                                    err = "rs.render.aov failed to save PNG: " + saveRes.error();
                                    failed = true;
                                }
                            }
                            if (!failed) {
                                pushNewImage(L, outW, outH, std::move(rgba8));
                            }
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.aov: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.render.aov: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaRenderTracePixel(lua_State* L) {
        auto* self = fromUpvalue(L);
        const lua_Integer px = luaL_checkinteger(L, 1);
        const lua_Integer py = luaL_checkinteger(L, 2);
        if (!lua_isnoneornil(L, 3)) {
            luaL_checktype(L, 3, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                render::RenderConfig cfg = render::RenderConfig::fromSceneSettings(
                    self->scene.renderSettings(), "pathtracer_cpu");
                cfg.width = kDefaultRenderWidth;
                cfg.height = kDefaultRenderHeight;
                uint32_t sampleIndex = 0u;

                if (!lua_isnoneornil(L, 3)) {
                    if (!readOptionalUintField(L, 3, "width", cfg.width, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 3, "height", cfg.height, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 3, "sampleIndex", sampleIndex, err, 0u,
                                               1'000'000u) ||
                        !readOptionalUintField(L, 3, "bounces", cfg.pathTracerBounces, err, 1u,
                                               64u) ||
                        !readOptionalBoolFieldStrict(L, 3, "nee", cfg.enableNextEventEstimation,
                                                     err)) {
                        failed = true;
                    }
                }

                if (!failed) {
                    if (px < 0 || static_cast<uint64_t>(px) >= static_cast<uint64_t>(cfg.width) ||
                        py < 0 || static_cast<uint64_t>(py) >= static_cast<uint64_t>(cfg.height)) {
                        err = "rs.render.tracePixel: pixel (" + std::to_string(px) + ", " +
                              std::to_string(py) + ") out of bounds for " +
                              std::to_string(cfg.width) + "x" + std::to_string(cfg.height);
                        failed = true;
                    } else {
                        const render::PixelTraceDebug trace =
                            render::tracePixelDebug(self->scene, cfg, static_cast<uint32_t>(px),
                                                    static_cast<uint32_t>(py), sampleIndex);
                        lua_newtable(L);
                        setIntField(L, "px", static_cast<lua_Integer>(trace.px));
                        setIntField(L, "py", static_cast<lua_Integer>(trace.py));
                        setVec3Field(L, "rayOrigin", trace.rayOrigin);
                        setVec3Field(L, "rayDir", trace.rayDir);
                        setVec3Field(L, "finalRadiance", trace.finalRadiance);
                        setStringField(L, "terminatedReason", trace.terminatedReason);

                        lua_createtable(L, static_cast<int>(trace.bounces.size()), 0);
                        for (size_t i = 0; i < trace.bounces.size(); ++i) {
                            const render::PixelBounceDebug& b = trace.bounces[i];
                            lua_newtable(L);
                            setIntField(L, "depth", static_cast<lua_Integer>(b.depth));
                            setBoolField(L, "hit", b.hit);
                            setIntField(L, "objectId", static_cast<lua_Integer>(b.objectId));
                            setStringField(L, "objectName", b.objectName);
                            setStringField(L, "materialName", b.materialName);
                            setVec3Field(L, "hitPos", b.hitPos);
                            setNumberField(L, "hitT", static_cast<double>(b.hitT));
                            setBoolField(L, "frontFace", b.frontFace);
                            setVec3Field(L, "geomN", b.geomN);
                            setVec3Field(L, "shadingN", b.shadingN);
                            setVec3Field(L, "rawShadingN", b.rawShadingN);
                            setNumberField(L, "vDotGeomN", static_cast<double>(b.vDotGeomN));
                            setNumberField(L, "vDotRawShadingN",
                                           static_cast<double>(b.vDotRawShadingN));
                            setNumberField(L, "vDotShadingN", static_cast<double>(b.vDotShadingN));
                            setStringField(L, "bsdfBranch", b.bsdfBranch);
                            setVec3Field(L, "nextDir", b.nextDir);
                            setNumberField(L, "nextDirDotGeomN",
                                           static_cast<double>(b.nextDirDotGeomN));
                            setVec3Field(L, "throughput", b.throughput);
                            setVec3Field(L, "directRadiance", b.directRadiance);
                            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                        }
                        lua_setfield(L, -2, "bounces");
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.tracePixel: ") + ex.what();
                failed = true;
            } catch (...) {
                err = "rs.render.tracePixel: unknown C++ exception";
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    // ==================== rs.log ====================

    static int emitLog(lua_State* L, core::LogLevel level) {
        size_t msgLen = 0;
        const char* msgRaw = luaL_checklstring(L, 1, &msgLen);
        size_t catLen = 0;
        const char* catRaw = luaL_optlstring(L, 2, "Lua", &catLen);
        core::logMessage(level, std::string_view{catRaw, catLen}, std::string_view{msgRaw, msgLen});
        return 0;
    }

    static int luaLogDebug(lua_State* L) { return emitLog(L, core::LogLevel::Debug); }
    static int luaLogInfo(lua_State* L) { return emitLog(L, core::LogLevel::Info); }
    static int luaLogWarn(lua_State* L) { return emitLog(L, core::LogLevel::Warn); }
    static int luaLogError(lua_State* L) { return emitLog(L, core::LogLevel::Error); }

    static int luaLogSetLevel(lua_State* L) {
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        core::LogLevel level = core::LogLevel::Info;
        if (!core::parseLogLevel(std::string_view{raw, len}, level)) {
            return luaL_argerror(L, 1, "expected 'debug', 'info', 'warn', or 'error'");
        }
        core::setMinLogLevel(level);
        return 0;
    }

    static int luaLogEntries(lua_State* L) {
        const auto entries = core::capturedLogEntries();
        lua_createtable(L, static_cast<int>(entries.size()), 0);
        for (size_t i = 0; i < entries.size(); ++i) {
            const core::LogEntry& e = entries[i];
            lua_newtable(L);
            setIntField(L, "timestampMs", static_cast<lua_Integer>(e.timestampMs));
            setStringField(L, "level", core::logLevelName(e.level));
            setStringField(L, "category", e.category);
            setStringField(L, "message", e.message);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
        }
        return 1;
    }

    static int luaLogErrorCount(lua_State* L) {
        lua_pushinteger(L, static_cast<lua_Integer>(core::capturedErrorCount()));
        return 1;
    }

    static int luaLogClear(lua_State* L) {
        (void)L;
        core::clearCapturedLogs();
        return 0;
    }

    void registerCoreModules() {
        auto bindMethod = [this](const char* name, lua_CFunction fn) {
            lua_pushlightuserdata(L, this);
            lua_pushcclosure(L, fn, 1);
            lua_setfield(L, -2, name);
        };

        lua_newtable(L); // rs
        setStringField(L, "version", kRsVersion);

        // rs.scene
        lua_newtable(L);
        bindMethod("reset", &Impl::luaSceneReset);
        bindMethod("clear", &Impl::luaSceneClear);
        bindMethod("load", &Impl::luaSceneLoad);
        bindMethod("save", &Impl::luaSceneSave);
        bindMethod("importModel", &Impl::luaSceneImportModel);
        bindMethod("loadHdri", &Impl::luaSceneLoadHdri);
        bindMethod("addMaterial", &Impl::luaSceneAddMaterial);
        bindMethod("addObject", &Impl::luaSceneAddObject);
        bindMethod("updateObject", &Impl::luaSceneUpdateObject);
        bindMethod("removeObject", &Impl::luaSceneRemoveObject);
        bindMethod("objects", &Impl::luaSceneObjects);
        bindMethod("addLight", &Impl::luaSceneAddLight);
        bindMethod("removeLight", &Impl::luaSceneRemoveLight);
        bindMethod("lights", &Impl::luaSceneLights);
        bindMethod("health", &Impl::luaSceneHealth);
        lua_setfield(L, -2, "scene");

        // rs.camera
        lua_newtable(L);
        bindMethod("get", &Impl::luaCameraGet);
        bindMethod("set", &Impl::luaCameraSet);
        bindMethod("lookAt", &Impl::luaCameraLookAt);
        lua_setfield(L, -2, "camera");

        // rs.render
        lua_newtable(L);
        bindMethod("engines", &Impl::luaRenderEngines);
        bindMethod("render", &Impl::luaRenderRender);
        bindMethod("aov", &Impl::luaRenderAov);
        bindMethod("tracePixel", &Impl::luaRenderTracePixel);
        lua_setfield(L, -2, "render");

        // rs.image
        lua_newtable(L);
        lua_pushcfunction(L, &luaImageLoad);
        lua_setfield(L, -2, "load");
        lua_pushcfunction(L, &luaImageDiff);
        lua_setfield(L, -2, "diff");
        lua_setfield(L, -2, "image");

        // rs.log
        lua_newtable(L);
        lua_pushcfunction(L, &Impl::luaLogDebug);
        lua_setfield(L, -2, "debug");
        lua_pushcfunction(L, &Impl::luaLogInfo);
        lua_setfield(L, -2, "info");
        lua_pushcfunction(L, &Impl::luaLogWarn);
        lua_setfield(L, -2, "warn");
        lua_pushcfunction(L, &Impl::luaLogError);
        lua_setfield(L, -2, "error");
        lua_pushcfunction(L, &Impl::luaLogSetLevel);
        lua_setfield(L, -2, "setLevel");
        lua_pushcfunction(L, &Impl::luaLogEntries);
        lua_setfield(L, -2, "entries");
        lua_pushcfunction(L, &Impl::luaLogErrorCount);
        lua_setfield(L, -2, "errorCount");
        lua_pushcfunction(L, &Impl::luaLogClear);
        lua_setfield(L, -2, "clear");
        lua_setfield(L, -2, "log");

        lua_setglobal(L, "rs");
    }

    core::Result<void> runLoadedChunkOnMainState() {
        // Expects loaded Lua chunk on top of stack.
        const int base = lua_gettop(L);
        lua_pushcfunction(L, &luaTracebackHandler);
        lua_insert(L, base);
        const int status = lua_pcall(L, 0, 0, base);
        lua_remove(L, base); // remove traceback handler
        if (status != LUA_OK) {
            std::string err =
                lua_isstring(L, -1) ? std::string(lua_tostring(L, -1)) : std::string("Lua error");
            lua_pop(L, 1);
            return core::Result<void>::err(std::move(err));
        }
        return core::Result<void>::ok();
    }
};

LuaEngine::LuaEngine(scene::Scene& scene) : m_scene(scene), m_impl(std::make_unique<Impl>(scene)) {}

LuaEngine::~LuaEngine() = default;

void LuaEngine::registerExtension(ExternalModuleFn registrar) {
    if (registrar && m_impl && m_impl->L != nullptr) {
        registrar(m_impl->L);
    }
}

core::Result<void> LuaEngine::runFile(const std::filesystem::path& path) {
    if (!m_impl || m_impl->L == nullptr) {
        return core::Result<void>::err("LuaEngine is not initialized");
    }
    const std::string utf8Path = io::pathToUtf8Safe(path);
    const int loadStatus = luaL_loadfile(m_impl->L, utf8Path.c_str());
    if (loadStatus != LUA_OK) {
        std::string err = lua_isstring(m_impl->L, -1) ? std::string(lua_tostring(m_impl->L, -1))
                                                      : std::string("Failed to load Lua file");
        lua_pop(m_impl->L, 1);
        return core::Result<void>::err(std::move(err));
    }
    return m_impl->runLoadedChunkOnMainState();
}

core::Result<void> LuaEngine::runString(std::string_view code, std::string_view chunkName) {
    if (!m_impl || m_impl->L == nullptr) {
        return core::Result<void>::err("LuaEngine is not initialized");
    }
    const std::string chunkStr(chunkName);
    const int loadStatus =
        luaL_loadbufferx(m_impl->L, code.data(), code.size(), chunkStr.c_str(), "t");
    if (loadStatus != LUA_OK) {
        std::string err = lua_isstring(m_impl->L, -1) ? std::string(lua_tostring(m_impl->L, -1))
                                                      : std::string("Failed to compile Lua chunk");
        lua_pop(m_impl->L, 1);
        return core::Result<void>::err(std::move(err));
    }
    return m_impl->runLoadedChunkOnMainState();
}

core::Result<void> LuaEngine::startCoroutineFile(const std::filesystem::path& path) {
    if (!m_impl || m_impl->L == nullptr) {
        return core::Result<void>::err("LuaEngine is not initialized");
    }
    m_impl->clearCoroutine();

    lua_State* co = lua_newthread(m_impl->L);
    const int ref = luaL_ref(m_impl->L, LUA_REGISTRYINDEX);
    const std::string utf8Path = io::pathToUtf8Safe(path);
    const int loadStatus = luaL_loadfile(co, utf8Path.c_str());
    if (loadStatus != LUA_OK) {
        std::string err = lua_isstring(co, -1) ? std::string(lua_tostring(co, -1))
                                               : std::string("Failed to load Lua script file");
        lua_pop(co, 1);
        luaL_unref(m_impl->L, LUA_REGISTRYINDEX, ref);
        return core::Result<void>::err(std::move(err));
    }

    m_impl->co = co;
    m_impl->coroutineRef = ref;
    return core::Result<void>::ok();
}

LuaEngine::CoroutineStepStatus LuaEngine::resumeCoroutine(std::string& outError) {
    outError.clear();
    if (!m_impl || m_impl->co == nullptr) {
        return CoroutineStepStatus::Idle;
    }

    int nResults = 0;
    const int status = lua_resume(m_impl->co, m_impl->L, 0, &nResults);
    if (status == LUA_YIELD) {
        if (nResults > 0) {
            lua_pop(m_impl->co, nResults);
        }
        return CoroutineStepStatus::Yielded;
    }
    if (status == LUA_OK) {
        if (nResults > 0) {
            lua_pop(m_impl->co, nResults);
        }
        m_impl->clearCoroutine();
        return CoroutineStepStatus::Finished;
    }

    const char* rawErr = lua_tostring(m_impl->co, -1);
    luaL_traceback(m_impl->L, m_impl->co, rawErr != nullptr ? rawErr : "Lua coroutine error", 0);
    outError = lua_isstring(m_impl->L, -1) ? std::string(lua_tostring(m_impl->L, -1))
                                           : std::string("Lua coroutine error");
    lua_pop(m_impl->L, 1);
    m_impl->clearCoroutine();
    return CoroutineStepStatus::Error;
}

bool LuaEngine::isCoroutineActive() const noexcept {
    return m_impl && m_impl->co != nullptr;
}

lua_State* LuaEngine::rawState() noexcept {
    return m_impl ? m_impl->L : nullptr;
}

} // namespace rs::script
