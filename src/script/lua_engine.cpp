#include "script/lua_engine.hpp"

#include "core/log.hpp"
#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "render/denoiser.hpp"
#include "render/diagnostics.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <lauxlib.h>
#include <limits>
#include <lua.h>
#include <lualib.h>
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
constexpr uint64_t kMaxLuaScriptBytes = 64ull * 1024ull * 1024ull;

struct RsImage {
    bool alive = true;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
    std::optional<render::ImageQualityStats> hdrStats;
};

[[nodiscard]] bool isRepresentableFloat(double v) noexcept {
    if (!std::isfinite(v)) {
        return false;
    }
    const double maxF = static_cast<double>(std::numeric_limits<float>::max());
    return v >= -maxF && v <= maxF;
}

[[nodiscard]] bool validateLuaPathString(std::string_view raw, std::string& err,
                                         std::string_view label) {
    if (raw.empty()) {
        err = std::string(label) + ": path cannot be empty";
        return false;
    }
    if (raw.find('\0') != std::string_view::npos) {
        err = std::string(label) + ": path cannot contain embedded NUL bytes";
        return false;
    }
    return true;
}

/// Raw table field lookup (`lua_rawget`) so untrusted option tables can never invoke `__index`
/// metamethods that `longjmp` across live C++ locals or reentrantly mutate the Scene.
void rawGetField(lua_State* L, int absTableIdx, const char* key) {
    lua_pushstring(L, key);
    lua_rawget(L, absTableIdx);
}

[[nodiscard]] core::Result<std::string> readScriptFileText(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return core::Result<std::string>::err("Lua script file not found: '" +
                                              io::pathToUtf8Safe(path) + "'");
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        return core::Result<std::string>::err("Lua script path is not a regular file: '" +
                                              io::pathToUtf8Safe(path) + "'");
    }
    const uint64_t fileSize = std::filesystem::file_size(path, ec);
    if (ec || fileSize > kMaxLuaScriptBytes) {
        return core::Result<std::string>::err("Lua script file exceeds 64 MiB limit or is "
                                              "unreadable: '" +
                                              io::pathToUtf8Safe(path) + "'");
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Result<std::string>::err("Failed to open Lua script file: '" +
                                              io::pathToUtf8Safe(path) + "'");
    }
    std::string text(static_cast<size_t>(fileSize), '\0');
    if (fileSize > 0u) {
        ifs.read(text.data(), static_cast<std::streamsize>(fileSize));
        if (!ifs) {
            return core::Result<std::string>::err("Failed to read Lua script file: '" +
                                                  io::pathToUtf8Safe(path) + "'");
        }
    }
    // Strip optional UTF-8 BOM and Unix #! shebang first line while preserving line numbers
    size_t offset = 0;
    if (text.size() >= 3u && static_cast<unsigned char>(text[0]) == 0xEFu &&
        static_cast<unsigned char>(text[1]) == 0xBBu &&
        static_cast<unsigned char>(text[2]) == 0xBFu) {
        offset = 3u;
    }
    if (offset < text.size() && text[offset] == '#') {
        const size_t nl = text.find('\n', offset);
        if (nl == std::string::npos) {
            text.clear();
        } else {
            text.erase(0, nl); // Keep leading '\n' so error line numbers stay exact
        }
    } else if (offset > 0u) {
        text.erase(0, offset);
    }
    return core::Result<std::string>::ok(std::move(text));
}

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
            rawGetField(L, absIdx, namedA);
        }
        if (lua_isnil(L, -1) && namedB != nullptr) {
            lua_pop(L, 1);
            rawGetField(L, absIdx, namedB);
        }
        if (lua_type(L, -1) != LUA_TNUMBER) {
            lua_pop(L, 1);
            err = std::string(label) + ": expected 3 finite numeric components";
            return false;
        }
        const double val = static_cast<double>(lua_tonumber(L, -1));
        lua_pop(L, 1);
        if (!isRepresentableFloat(val)) {
            err = std::string(label) + ": numeric component out of finite float range";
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
    rawGetField(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    if (allowUniformScalar && lua_type(L, -1) == LUA_TNUMBER) {
        const double s = static_cast<double>(lua_tonumber(L, -1));
        lua_pop(L, 1);
        if (!isRepresentableFloat(s)) {
            err = std::string("field '") + key + "' must be within finite float range";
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
    rawGetField(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    if (lua_type(L, -1) != LUA_TNUMBER) {
        lua_pop(L, 1);
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    const double val = static_cast<double>(lua_tonumber(L, -1));
    lua_pop(L, 1);
    if (!isRepresentableFloat(val)) {
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    const float fval = static_cast<float>(val);
    if (fval < minVal || fval > maxVal) {
        err = std::string("field '") + key + "' is out of range";
        return false;
    }
    inOut = fval;
    return true;
}

[[nodiscard]] bool readOptionalUintField(lua_State* L, int tableIdx, const char* key,
                                         uint32_t& inOut, std::string& err, uint32_t minVal = 0u,
                                         uint32_t maxVal = std::numeric_limits<uint32_t>::max()) {
    const int absIdx = lua_absindex(L, tableIdx);
    rawGetField(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isInt = 0;
    const lua_Integer val = (lua_type(L, -1) == LUA_TNUMBER) ? lua_tointegerx(L, -1, &isInt) : 0;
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

[[nodiscard]] bool readOptionalIntField(lua_State* L, int tableIdx, const char* key, int32_t& inOut,
                                        std::string& err,
                                        int32_t minVal = std::numeric_limits<int32_t>::min(),
                                        int32_t maxVal = std::numeric_limits<int32_t>::max()) {
    const int absIdx = lua_absindex(L, tableIdx);
    rawGetField(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isInt = 0;
    const lua_Integer val = (lua_type(L, -1) == LUA_TNUMBER) ? lua_tointegerx(L, -1, &isInt) : 0;
    lua_pop(L, 1);
    if (isInt == 0 || val < static_cast<lua_Integer>(minVal) ||
        val > static_cast<lua_Integer>(maxVal)) {
        err = std::string("field '") + key + "' must be an integer in range [" +
              std::to_string(minVal) + ", " + std::to_string(maxVal) + "]";
        return false;
    }
    inOut = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] bool readOptionalUint64Field(lua_State* L, int tableIdx, const char* key,
                                           uint64_t& inOut, bool& wasSet, std::string& err) {
    wasSet = false;
    const int absIdx = lua_absindex(L, tableIdx);
    rawGetField(L, absIdx, key);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        return true;
    }
    int isInt = 0;
    const lua_Integer val = (lua_type(L, -1) == LUA_TNUMBER) ? lua_tointegerx(L, -1, &isInt) : 0;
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
    rawGetField(L, absIdx, key);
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
    rawGetField(L, absIdx, key);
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

[[nodiscard]] bool parseAlphaMode(std::string_view raw, scene::AlphaMode& outMode) {
    const std::string lower = toLowerAscii(raw);
    if (lower == "opaque") {
        outMode = scene::AlphaMode::Opaque;
        return true;
    }
    if (lower == "mask") {
        outMode = scene::AlphaMode::Mask;
        return true;
    }
    if (lower == "blend") {
        outMode = scene::AlphaMode::Blend;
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

RsImage* pushNewImage(lua_State* L, uint32_t width, uint32_t height, std::vector<uint8_t>& rgba8,
                      std::optional<render::ImageQualityStats> hdrStats = std::nullopt) {
    const size_t approxKb = (rgba8.size() + 1023u) / 1024u;
    void* mem = lua_newuserdatauv(L, sizeof(RsImage), 0);
    auto* img = new (mem) RsImage{};
    // Attach metatable immediately before moving heap buffers so GC always cleans up on any error.
    luaL_setmetatable(L, kImageMetatableName);
    img->alive = true;
    img->width = width;
    img->height = height;
    img->rgba8 = std::move(rgba8);
    img->hdrStats = std::move(hdrStats);
    if (approxKb >= 64u) {
        const int stepKb = static_cast<int>(std::min<size_t>(approxKb, 65536u));
        lua_gc(L, LUA_GCSTEP, stepKb);
    }
    return img;
}

RsImage* checkImageArg(lua_State* L, int idx) {
    auto* img = static_cast<RsImage*>(luaL_checkudata(L, idx, kImageMetatableName));
    if (img == nullptr || !img->alive) {
        luaL_error(L, "RsImage: attempted to access a finalized image");
    }
    return img;
}

int luaImageGc(lua_State* L) {
    auto* img = static_cast<RsImage*>(luaL_checkudata(L, 1, kImageMetatableName));
    if (img != nullptr && img->alive) {
        img->alive = false;
        img->width = 0;
        img->height = 0;
        img->rgba8.clear();
        img->rgba8.shrink_to_fit();
        img->hdrStats.reset();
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
    if (pathLen == 0u || std::string_view{pathRaw, pathLen}.find('\0') != std::string_view::npos) {
        return luaL_argerror(L, 2, "output path must be non-empty without embedded NUL bytes");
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
    if (pathLen == 0u || std::string_view{pathRaw, pathLen}.find('\0') != std::string_view::npos) {
        return luaL_argerror(L, 1, "image path must be non-empty without embedded NUL bytes");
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
                    pushNewImage(L, tex.width, tex.height, tex.rgba8);
                }
            }
        } catch (const std::exception& ex) {
            err = std::string("rs.image.load failed: ") + ex.what();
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
        return luaL_error(
            L, "rs.image.diff: image dimensions mismatch (%Ix%I vs %Ix%I)",
            static_cast<lua_Integer>(imgA->width), static_cast<lua_Integer>(imgA->height),
            static_cast<lua_Integer>(imgB->width), static_cast<lua_Integer>(imgB->height));
    }
    if (imgA->width == 0u || imgA->height == 0u) {
        return luaL_error(L, "rs.image.diff: cannot diff empty images");
    }

    int returnCount = 2;
    bool failed = false;
    {
        std::string err;
        try {
            float amplify = 8.0f;
            bool generateHeatmap = true;
            std::string outputPathStr;
            bool hasOutputPath = false;

            if (!lua_isnoneornil(L, 3)) {
                if (!readOptionalFloatField(L, 3, "amplify", amplify, err, 0.0f, 1024.0f) ||
                    !readOptionalBoolFieldStrict(L, 3, "heatmap", generateHeatmap, err) ||
                    !readOptionalStringField(L, 3, "output", outputPathStr, hasOutputPath, err)) {
                    failed = true;
                }
            }
            if (!failed && hasOutputPath && !validateLuaPathString(outputPathStr, err, "output")) {
                failed = true;
            }
            if (!failed && hasOutputPath) {
                generateHeatmap = true;
            }

            if (!failed) {
                std::vector<uint8_t> heatmapRgba8;
                const render::ImageDiffStats diff =
                    render::computeRgba8Diff(imgA->rgba8, imgB->rgba8, imgA->width, imgA->height,
                                             amplify, generateHeatmap ? &heatmapRgba8 : nullptr);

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

                    if (generateHeatmap) {
                        pushNewImage(L, imgA->width, imgA->height, heatmapRgba8);
                        returnCount = 2;
                    } else {
                        returnCount = 1;
                    }
                }
            }
        } catch (const std::exception& ex) {
            err = std::string("rs.image.diff failed: ") + ex.what();
            failed = true;
        }
        if (failed) {
            lua_pushlstring(L, err.data(), err.size());
        }
    }
    if (failed) {
        return lua_error(L);
    }
    return returnCount;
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
    SceneMutatedFn onSceneMutated;
    SceneReplacedFn onSceneReplaced;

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

    void notifySceneMutated() {
        if (onSceneMutated) {
            onSceneMutated();
        }
    }

    void notifySceneReplaced(const std::optional<std::filesystem::path>& newPath = std::nullopt) {
        if (onSceneReplaced) {
            onSceneReplaced(newPath);
        } else if (onSceneMutated) {
            onSceneMutated();
        }
    }

    void clearCoroutine() noexcept {
        if (L != nullptr && co != nullptr) {
            // Explicitly close Lua 5.4 to-be-closed (<close>) variables on suspended/errored
            // threads
            (void)lua_closethread(co, L);
        }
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
            lua_pushstring(L, kImageMetatableName);
            lua_setfield(L, -2, "__metatable");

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
                self->notifySceneReplaced(std::nullopt);
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.reset: ") + ex.what();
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
                self->notifySceneReplaced(std::nullopt);
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.clear: ") + ex.what();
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
        if (len == 0u || std::string_view{raw, len}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1, "scene path must be non-empty without embedded NUL bytes");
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
                    self->notifySceneReplaced(p);
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.load: ") + ex.what();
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
        if (len == 0u || std::string_view{raw, len}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1, "scene path must be non-empty without embedded NUL bytes");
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
        if (len == 0u || std::string_view{raw, len}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1, "model path must be non-empty without embedded NUL bytes");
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
                        self->notifySceneMutated();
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
        if (len == 0u || std::string_view{raw, len}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1, "HDRI path must be non-empty without embedded NUL bytes");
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
                    self->notifySceneMutated();
                    lua_pushinteger(L, static_cast<lua_Integer>(texId.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.loadHdri: ") + ex.what();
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

    static int luaSceneLoadTexture(lua_State* L) {
        auto* self = fromUpvalue(L);
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);
        if (len == 0u || std::string_view{raw, len}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1, "texture path must be non-empty without embedded NUL bytes");
        }

        scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
        if (!lua_isnoneornil(L, 2)) {
            size_t csLen = 0;
            const char* csRaw = luaL_checklstring(L, 2, &csLen);
            const std::string cs = toLowerAscii(std::string_view{csRaw, csLen});
            if (cs == "srgb") {
                colorSpace = scene::TextureColorSpace::Srgb;
            } else if (cs == "linear") {
                colorSpace = scene::TextureColorSpace::Linear;
            } else if (cs == "hdr" || cs == "hdrfloat") {
                colorSpace = scene::TextureColorSpace::HdrFloat;
            } else {
                return luaL_argerror(L, 2, "colorSpace must be 'srgb', 'linear', or 'hdr'");
            }
        }

        bool failed = false;
        {
            std::string err;
            try {
                const std::filesystem::path p = io::utf8ToPathSafe(std::string_view{raw, len});
                auto texRes = (colorSpace == scene::TextureColorSpace::HdrFloat)
                                  ? io::loadEnvironmentMapFromFile(p)
                                  : io::loadTextureFromFile(p, colorSpace);
                if (texRes.isErr()) {
                    err = "rs.scene.loadTexture failed: " + texRes.error();
                    failed = true;
                } else {
                    const core::TextureId texId = self->scene.addTexture(std::move(texRes.value()));
                    self->notifySceneMutated();
                    lua_pushinteger(L, static_cast<lua_Integer>(texId.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.loadTexture: ") + ex.what();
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
                    std::string alphaModeStr;
                    bool alphaModeSet = false;
                    uint64_t albedoTexRaw = 0;
                    uint64_t normalTexRaw = 0;
                    uint64_t mrTexRaw = 0;
                    uint64_t emissiveTexRaw = 0;
                    uint64_t sheenColorTexRaw = 0;
                    uint64_t sheenRoughnessTexRaw = 0;
                    uint64_t iridescenceTexRaw = 0;
                    uint64_t iridescenceThicknessTexRaw = 0;
                    bool albedoTexSet = false;
                    bool normalTexSet = false;
                    bool mrTexSet = false;
                    bool emissiveTexSet = false;
                    bool sheenColorTexSet = false;
                    bool sheenRoughnessTexSet = false;
                    bool iridescenceTexSet = false;
                    bool iridescenceThicknessTexSet = false;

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
                                                mat.volumeAttenuationDistance, err, 0.0f, 1e6f) ||
                        !readOptionalStringField(L, 1, "alphaMode", alphaModeStr, alphaModeSet,
                                                 err) ||
                        !readOptionalFloatField(L, 1, "alphaCutoff", mat.alphaCutoff, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "opacity", mat.opacity, err, 0.0f, 1.0f) ||
                        !readOptionalVec3Field(L, 1, "sheenColor", mat.sheenColor, err) ||
                        !readOptionalFloatField(L, 1, "sheenRoughness", mat.sheenRoughness, err,
                                                0.01f, 1.0f) ||
                        !readOptionalFloatField(L, 1, "iridescence", mat.iridescence, err, 0.0f,
                                                1.0f) ||
                        !readOptionalFloatField(L, 1, "iridescenceIor", mat.iridescenceIor, err,
                                                1.0f, 3.0f) ||
                        !readOptionalFloatField(L, 1, "iridescenceThicknessMin",
                                                mat.iridescenceThicknessMin, err, 0.0f, 2000.0f) ||
                        !readOptionalFloatField(L, 1, "iridescenceThicknessMax",
                                                mat.iridescenceThicknessMax, err, 0.0f, 2000.0f) ||
                        !readOptionalFloatField(L, 1, "dispersion", mat.dispersion, err, 0.0f,
                                                5.0f) ||
                        !readOptionalIntField(L, 1, "mediumPriority", mat.mediumPriority, err, -100,
                                              100) ||
                        !readOptionalFloatField(L, 1, "subsurfaceWeight", mat.subsurfaceWeight, err,
                                                0.0f, 1.0f) ||
                        !readOptionalVec3Field(L, 1, "subsurfaceRadius", mat.subsurfaceRadius,
                                               err) ||
                        !readOptionalFloatField(L, 1, "subsurfaceAnisotropy",
                                                mat.subsurfaceAnisotropy, err, -0.9f, 0.9f) ||
                        !readOptionalFloatField(L, 1, "normalStrength", mat.normalStrength, err,
                                                0.0f, 4.0f) ||
                        !readOptionalUint64Field(L, 1, "albedoTextureId", albedoTexRaw,
                                                 albedoTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "normalTextureId", normalTexRaw,
                                                 normalTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "metallicRoughnessTextureId", mrTexRaw,
                                                 mrTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "emissiveTextureId", emissiveTexRaw,
                                                 emissiveTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "sheenColorTextureId", sheenColorTexRaw,
                                                 sheenColorTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "sheenRoughnessTextureId",
                                                 sheenRoughnessTexRaw, sheenRoughnessTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "iridescenceTextureId", iridescenceTexRaw,
                                                 iridescenceTexSet, err) ||
                        !readOptionalUint64Field(L, 1, "iridescenceThicknessTextureId",
                                                 iridescenceThicknessTexRaw,
                                                 iridescenceThicknessTexSet, err)) {
                        failed = true;
                    }

                    if (!failed) {
                        mat.sheenColor =
                            glm::clamp(mat.sheenColor, glm::vec3{0.0f}, glm::vec3{1.0f});
                        if (mat.subsurfaceRadius.x < 0.001f || mat.subsurfaceRadius.x > 100.0f ||
                            mat.subsurfaceRadius.y < 0.001f || mat.subsurfaceRadius.y > 100.0f ||
                            mat.subsurfaceRadius.z < 0.001f || mat.subsurfaceRadius.z > 100.0f) {
                            err = "field 'subsurfaceRadius' components must be in range [0.001, "
                                  "100.0]";
                            failed = true;
                        }
                    }

                    if (!failed && alphaModeSet) {
                        if (!parseAlphaMode(alphaModeStr, mat.alphaMode)) {
                            err = "rs.scene.addMaterial: unknown alphaMode '" + alphaModeStr +
                                  "' (expected 'opaque', 'mask', or 'blend')";
                            failed = true;
                        }
                    }

                    auto bindOptionalTex = [&](const char* field, uint64_t rawId, bool isSet,
                                               core::TextureId& dst) {
                        if (failed || !isSet || rawId == 0u) {
                            return;
                        }
                        const core::TextureId tid{rawId};
                        if (!self->scene.findTexture(tid)) {
                            err = std::string("rs.scene.addMaterial: unknown ") + field + " " +
                                  std::to_string(rawId);
                            failed = true;
                            return;
                        }
                        dst = tid;
                    };
                    bindOptionalTex("albedoTextureId", albedoTexRaw, albedoTexSet,
                                    mat.albedoTextureId);
                    bindOptionalTex("normalTextureId", normalTexRaw, normalTexSet,
                                    mat.normalTextureId);
                    bindOptionalTex("metallicRoughnessTextureId", mrTexRaw, mrTexSet,
                                    mat.metallicRoughnessTextureId);
                    bindOptionalTex("emissiveTextureId", emissiveTexRaw, emissiveTexSet,
                                    mat.emissiveTextureId);
                    bindOptionalTex("sheenColorTextureId", sheenColorTexRaw, sheenColorTexSet,
                                    mat.sheenColorTextureId);
                    bindOptionalTex("sheenRoughnessTextureId", sheenRoughnessTexRaw,
                                    sheenRoughnessTexSet, mat.sheenRoughnessTextureId);
                    bindOptionalTex("iridescenceTextureId", iridescenceTexRaw, iridescenceTexSet,
                                    mat.iridescenceTextureId);
                    bindOptionalTex("iridescenceThicknessTextureId", iridescenceThicknessTexRaw,
                                    iridescenceThicknessTexSet, mat.iridescenceThicknessTextureId);
                }
                if (!failed) {
                    const core::MaterialId id = self->scene.addMaterial(std::move(mat));
                    self->notifySceneMutated();
                    lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addMaterial: ") + ex.what();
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
                        self->notifySceneMutated();
                        lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addObject: ") + ex.what();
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

    static int luaSceneAddMesh(lua_State* L) {
        auto* self = fromUpvalue(L);
        luaL_checktype(L, 1, LUA_TTABLE);

        bool failed = false;
        {
            std::string err;
            try {
                constexpr size_t kMaxMeshVerts = 2'000'000u;
                constexpr size_t kMaxMeshIndices = 6'000'000u;

                std::string name = "Procedural Mesh";
                bool nameSet = false;
                core::Transform xf{};
                uint64_t matIdRaw = 0;
                bool matIdSet = false;
                bool visible = true;

                if (!readOptionalStringField(L, 1, "name", name, nameSet, err) ||
                    !readOptionalVec3Field(L, 1, "position", xf.position, err) ||
                    !readOptionalVec3Field(L, 1, "rotation", xf.rotationDeg, err) ||
                    !readOptionalVec3Field(L, 1, "scale", xf.scale, err, true) ||
                    !readOptionalUint64Field(L, 1, "materialId", matIdRaw, matIdSet, err) ||
                    !readOptionalBoolFieldStrict(L, 1, "visible", visible, err)) {
                    failed = true;
                }

                core::MaterialId matId{};
                if (!failed && matIdSet) {
                    matId = core::MaterialId{matIdRaw};
                    if (self->scene.findMaterial(matId) == nullptr) {
                        err = "rs.scene.addMesh: unknown materialId " + std::to_string(matIdRaw);
                        failed = true;
                    }
                }

                scene::TriangleMesh mesh{};
                mesh.name = name;

                // Required: positions = { {x, y, z}, ... }
                if (!failed) {
                    rawGetField(L, 1, "positions");
                    if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.addMesh: required field 'positions' must be an array of "
                              "{x, y, z}";
                        failed = true;
                    } else {
                        const lua_Integer nPos = static_cast<lua_Integer>(lua_rawlen(L, -1));
                        if (nPos < 3 || static_cast<size_t>(nPos) > kMaxMeshVerts) {
                            lua_pop(L, 1);
                            err = "rs.scene.addMesh: 'positions' count must be in range 3..2000000";
                            failed = true;
                        } else {
                            mesh.positions.reserve(static_cast<size_t>(nPos));
                            for (lua_Integer i = 1; i <= nPos; ++i) {
                                lua_rawgeti(L, -1, i);
                                glm::vec3 p{0.0f};
                                if (!readVec3At(L, -1, p, err, "positions")) {
                                    lua_pop(L, 2);
                                    failed = true;
                                    break;
                                }
                                lua_pop(L, 1);
                                mesh.positions.push_back(p);
                            }
                            if (!failed) {
                                lua_pop(L, 1);
                            }
                        }
                    }
                }

                // Required: indices = { i0, i1, i2, ... } (0-based vertex indices)
                if (!failed) {
                    rawGetField(L, 1, "indices");
                    if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.addMesh: required field 'indices' must be a 0-based "
                              "integer array";
                        failed = true;
                    } else {
                        const lua_Integer nIdx = static_cast<lua_Integer>(lua_rawlen(L, -1));
                        if (nIdx < 3 || (nIdx % 3) != 0 ||
                            static_cast<size_t>(nIdx) > kMaxMeshIndices) {
                            lua_pop(L, 1);
                            err = "rs.scene.addMesh: 'indices' length must be a multiple of 3 in "
                                  "range 3..6000000";
                            failed = true;
                        } else {
                            const size_t vertCount = mesh.positions.size();
                            mesh.indices.reserve(static_cast<size_t>(nIdx));
                            for (lua_Integer i = 1; i <= nIdx; ++i) {
                                lua_rawgeti(L, -1, i);
                                int isInt = 0;
                                const lua_Integer vIdx = (lua_type(L, -1) == LUA_TNUMBER)
                                                             ? lua_tointegerx(L, -1, &isInt)
                                                             : -1;
                                lua_pop(L, 1);
                                if (isInt == 0 || vIdx < 0 ||
                                    static_cast<size_t>(vIdx) >= vertCount) {
                                    lua_pop(L, 1);
                                    err = "rs.scene.addMesh: 0-based index at position " +
                                          std::to_string(i) + " out of range [0, " +
                                          std::to_string(vertCount - 1u) + "]";
                                    failed = true;
                                    break;
                                }
                                mesh.indices.push_back(static_cast<uint32_t>(vIdx));
                            }
                            if (!failed) {
                                lua_pop(L, 1);
                            }
                        }
                    }
                }

                // Optional: normals = { {nx, ny, nz}, ... } matching #positions
                if (!failed) {
                    rawGetField(L, 1, "normals");
                    if (lua_isnil(L, -1)) {
                        lua_pop(L, 1);
                    } else if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.addMesh: optional field 'normals' must be an array of "
                              "{x, y, z}";
                        failed = true;
                    } else {
                        const lua_Integer nNorm = static_cast<lua_Integer>(lua_rawlen(L, -1));
                        if (static_cast<size_t>(nNorm) != mesh.positions.size()) {
                            lua_pop(L, 1);
                            err = "rs.scene.addMesh: 'normals' count must match 'positions' count";
                            failed = true;
                        } else {
                            mesh.normals.reserve(static_cast<size_t>(nNorm));
                            for (lua_Integer i = 1; i <= nNorm; ++i) {
                                lua_rawgeti(L, -1, i);
                                glm::vec3 n{0.0f, 1.0f, 0.0f};
                                if (!readVec3At(L, -1, n, err, "normals")) {
                                    lua_pop(L, 2);
                                    failed = true;
                                    break;
                                }
                                lua_pop(L, 1);
                                mesh.normals.push_back(n);
                            }
                            if (!failed) {
                                lua_pop(L, 1);
                            }
                        }
                    }
                }

                // Optional: texCoords = { {u, v}, ... } matching #positions
                if (!failed) {
                    rawGetField(L, 1, "texCoords");
                    if (lua_isnil(L, -1)) {
                        lua_pop(L, 1);
                    } else if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.addMesh: optional field 'texCoords' must be an array of "
                              "{u, v}";
                        failed = true;
                    } else {
                        const lua_Integer nUv = static_cast<lua_Integer>(lua_rawlen(L, -1));
                        if (static_cast<size_t>(nUv) != mesh.positions.size()) {
                            lua_pop(L, 1);
                            err =
                                "rs.scene.addMesh: 'texCoords' count must match 'positions' count";
                            failed = true;
                        } else {
                            mesh.texCoords.reserve(static_cast<size_t>(nUv));
                            for (lua_Integer i = 1; i <= nUv; ++i) {
                                lua_rawgeti(L, -1, i);
                                if (!lua_istable(L, -1)) {
                                    lua_pop(L, 2);
                                    err = "rs.scene.addMesh: texCoords entries must be {u, v}";
                                    failed = true;
                                    break;
                                }
                                lua_rawgeti(L, -1, 1);
                                lua_rawgeti(L, -2, 2);
                                const bool okNums = (lua_type(L, -2) == LUA_TNUMBER &&
                                                     lua_type(L, -1) == LUA_TNUMBER);
                                const double u =
                                    okNums ? static_cast<double>(lua_tonumber(L, -2)) : 0.0;
                                const double v =
                                    okNums ? static_cast<double>(lua_tonumber(L, -1)) : 0.0;
                                lua_pop(L, 3);
                                if (!okNums || !isRepresentableFloat(u) ||
                                    !isRepresentableFloat(v)) {
                                    lua_pop(L, 1);
                                    err = "rs.scene.addMesh: texCoords must contain finite numbers";
                                    failed = true;
                                    break;
                                }
                                mesh.texCoords.emplace_back(static_cast<float>(u),
                                                            static_cast<float>(v));
                            }
                            if (!failed) {
                                mesh.hasTexCoords = true;
                                lua_pop(L, 1);
                            }
                        }
                    }
                }

                if (!failed) {
                    mesh.finalize();
                    const core::MeshId meshId = self->scene.addMesh(std::move(mesh));
                    const core::ObjectId objId = self->scene.addMeshObject(meshId, name, xf, matId);
                    if (auto* obj = self->scene.findObject(objId)) {
                        obj->visible = visible;
                    }
                    self->notifySceneMutated();
                    lua_pushinteger(L, static_cast<lua_Integer>(objId.value));
                    lua_pushinteger(L, static_cast<lua_Integer>(meshId.value));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addMesh: ") + ex.what();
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

    static int luaSceneRenderSettings(lua_State* L) {
        auto* self = fromUpvalue(L);
        const scene::RenderSettings& s = self->scene.renderSettings();
        lua_newtable(L);
        setIntField(L, "width", static_cast<lua_Integer>(s.width));
        setIntField(L, "height", static_cast<lua_Integer>(s.height));
        setVec3Field(L, "backgroundColor", s.backgroundColor);
        setBoolField(L, "useSkyGradient", s.useSkyGradient);
        setNumberField(L, "environmentIntensity", static_cast<double>(s.environmentIntensity));
        setNumberField(L, "environmentRotationDeg", static_cast<double>(s.environmentRotationDeg));
        setBoolField(L, "enableDof", s.enableDof);
        setNumberField(L, "aperture", static_cast<double>(s.aperture));
        setNumberField(L, "focusDistance", static_cast<double>(s.focusDistance));
        setBoolField(L, "enableFog", s.enableFog);
        setNumberField(L, "fogDensity", static_cast<double>(s.fogDensity));
        setVec3Field(L, "fogColor", s.fogColor);
        setNumberField(L, "exposure", static_cast<double>(s.exposure));
        setBoolField(L, "acesToneMap", s.acesToneMap);
        setIntField(L, "threadCount", static_cast<lua_Integer>(s.threadCount));

        lua_newtable(L);
        setIntField(L, "samplesPerPixel", static_cast<lua_Integer>(s.pathTracer.samplesPerPixel));
        setIntField(L, "maxBounces", static_cast<lua_Integer>(s.pathTracer.maxBounces));
        setIntField(L, "russianRouletteDepth",
                    static_cast<lua_Integer>(s.pathTracer.russianRouletteDepth));
        setNumberField(L, "fireflyClamp", static_cast<double>(s.pathTracer.fireflyClamp));
        setBoolField(L, "enableShadows", s.pathTracer.enableShadows);
        setBoolField(L, "enableReflections", s.pathTracer.enableReflections);
        setBoolField(L, "enableRefractions", s.pathTracer.enableRefractions);
        setBoolField(L, "enableNextEventEstimation", s.pathTracer.enableNextEventEstimation);
        setBoolField(L, "enableHdriImportanceSampling", s.pathTracer.enableHdriImportanceSampling);
        setBoolField(L, "enableDenoise", s.pathTracer.enableDenoise);
        setStringField(L, "denoiserBackend",
                       render::denoiserBackendToString(s.pathTracer.denoiserBackend));
        setNumberField(L, "denoiseStrength", static_cast<double>(s.pathTracer.denoiseStrength));
        setIntField(L, "denoisePasses", static_cast<lua_Integer>(s.pathTracer.denoisePasses));
        setBoolField(L, "enableVolumetricFog", s.pathTracer.enableVolumetricFog);
        setVec3Field(L, "volumeScatterAlbedo", s.pathTracer.volumeScatterAlbedo);
        setNumberField(L, "volumeAnisotropy", static_cast<double>(s.pathTracer.volumeAnisotropy));
        setNumberField(L, "volumeHeightFalloff",
                       static_cast<double>(s.pathTracer.volumeHeightFalloff));
        setNumberField(L, "volumeBaseHeight", static_cast<double>(s.pathTracer.volumeBaseHeight));
        setNumberField(L, "volumeNoiseStrength",
                       static_cast<double>(s.pathTracer.volumeNoiseStrength));
        setNumberField(L, "volumeNoiseScale", static_cast<double>(s.pathTracer.volumeNoiseScale));
        setIntField(L, "maxVolumeBounces", static_cast<lua_Integer>(s.pathTracer.maxVolumeBounces));
        setBoolField(L, "enableCaustics", s.pathTracer.enableCaustics);
        setIntField(L, "causticPhotonCount",
                    static_cast<lua_Integer>(s.pathTracer.causticPhotonCount));
        setNumberField(L, "causticGatherRadius",
                       static_cast<double>(s.pathTracer.causticGatherRadius));
        setNumberField(L, "causticIntensity", static_cast<double>(s.pathTracer.causticIntensity));
        setBoolField(L, "enableRestirDi", s.pathTracer.enableRestirDi);
        setIntField(L, "restirCandidates", static_cast<lua_Integer>(s.pathTracer.restirCandidates));
        setIntField(L, "restirSpatialPasses",
                    static_cast<lua_Integer>(s.pathTracer.restirSpatialPasses));
        setBoolField(L, "enablePathGuiding", s.pathTracer.enablePathGuiding);
        setNumberField(L, "guidingProbability",
                       static_cast<double>(s.pathTracer.guidingProbability));
        setIntField(L, "guidingTrainingSpp",
                    static_cast<lua_Integer>(s.pathTracer.guidingTrainingSpp));
        lua_setfield(L, -2, "pathTracer");

        lua_newtable(L);
        setIntField(L, "samplesPerPixel", static_cast<lua_Integer>(s.whitted.samplesPerPixel));
        setIntField(L, "maxDepth", static_cast<lua_Integer>(s.whitted.maxDepth));
        setNumberField(L, "ambientStrength", static_cast<double>(s.whitted.ambientStrength));
        setBoolField(L, "enableShadows", s.whitted.enableShadows);
        setBoolField(L, "enableReflections", s.whitted.enableReflections);
        setBoolField(L, "enableRefractions", s.whitted.enableRefractions);
        setBoolField(L, "enableSoftShadows", s.whitted.enableSoftShadows);
        setBoolField(L, "enableGlossyReflRefr", s.whitted.enableGlossyReflRefr);
        setBoolField(L, "enableAmbientOcclusion", s.whitted.enableAmbientOcclusion);
        setNumberField(L, "aoRadius", static_cast<double>(s.whitted.aoRadius));
        setNumberField(L, "aoStrength", static_cast<double>(s.whitted.aoStrength));
        setIntField(L, "aoSamples", static_cast<lua_Integer>(s.whitted.aoSamples));
        setBoolField(L, "enableVolumetricFog", s.whitted.enableVolumetricFog);
        setNumberField(L, "fogAnisotropy", static_cast<double>(s.whitted.fogAnisotropy));
        setNumberField(L, "fogScatterStrength", static_cast<double>(s.whitted.fogScatterStrength));
        setIntField(L, "fogSteps", static_cast<lua_Integer>(s.whitted.fogSteps));
        lua_setfield(L, -2, "whitted");
        return 1;
    }

    static int luaSceneSetRenderSettings(lua_State* L) {
        auto* self = fromUpvalue(L);
        luaL_checktype(L, 1, LUA_TTABLE);

        bool failed = false;
        {
            std::string err;
            try {
                scene::RenderSettings s = self->scene.renderSettings();
                if (!readOptionalUintField(L, 1, "width", s.width, err, 1u, kMaxLuaRenderDim) ||
                    !readOptionalUintField(L, 1, "height", s.height, err, 1u, kMaxLuaRenderDim) ||
                    !readOptionalVec3Field(L, 1, "backgroundColor", s.backgroundColor, err) ||
                    !readOptionalBoolFieldStrict(L, 1, "useSkyGradient", s.useSkyGradient, err) ||
                    !readOptionalFloatField(L, 1, "environmentIntensity", s.environmentIntensity,
                                            err, 0.0f, 1e4f) ||
                    !readOptionalFloatField(L, 1, "environmentRotationDeg",
                                            s.environmentRotationDeg, err, -3600.0f, 3600.0f) ||
                    !readOptionalBoolFieldStrict(L, 1, "enableDof", s.enableDof, err) ||
                    !readOptionalFloatField(L, 1, "aperture", s.aperture, err, 0.0f, 10.0f) ||
                    !readOptionalFloatField(L, 1, "focusDistance", s.focusDistance, err, 0.05f,
                                            1e6f) ||
                    !readOptionalBoolFieldStrict(L, 1, "enableFog", s.enableFog, err) ||
                    !readOptionalFloatField(L, 1, "fogDensity", s.fogDensity, err, 0.0f, 10.0f) ||
                    !readOptionalVec3Field(L, 1, "fogColor", s.fogColor, err) ||
                    !readOptionalFloatField(L, 1, "exposure", s.exposure, err, 1e-4f, 1e4f) ||
                    !readOptionalBoolFieldStrict(L, 1, "acesToneMap", s.acesToneMap, err) ||
                    !readOptionalUintField(L, 1, "threadCount", s.threadCount, err, 0u, 256u)) {
                    failed = true;
                }

                if (!failed) {
                    rawGetField(L, 1, "pathTracer");
                    if (lua_isnil(L, -1)) {
                        lua_pop(L, 1);
                    } else if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.setRenderSettings: field 'pathTracer' must be a table";
                        failed = true;
                    } else {
                        const int ptIdx = lua_gettop(L);
                        auto& pt = s.pathTracer;
                        if (!readOptionalUintField(L, ptIdx, "samplesPerPixel", pt.samplesPerPixel,
                                                   err, 1u, 16384u) ||
                            !readOptionalUintField(L, ptIdx, "maxBounces", pt.maxBounces, err, 1u,
                                                   32u) ||
                            !readOptionalUintField(L, ptIdx, "russianRouletteDepth",
                                                   pt.russianRouletteDepth, err, 1u, 32u) ||
                            !readOptionalFloatField(L, ptIdx, "fireflyClamp", pt.fireflyClamp, err,
                                                    0.0f, 1e6f) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableShadows",
                                                         pt.enableShadows, err) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableReflections",
                                                         pt.enableReflections, err) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableRefractions",
                                                         pt.enableRefractions, err) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableNextEventEstimation",
                                                         pt.enableNextEventEstimation, err) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableHdriImportanceSampling",
                                                         pt.enableHdriImportanceSampling, err) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableDenoise",
                                                         pt.enableDenoise, err) ||
                            !readOptionalFloatField(L, ptIdx, "denoiseStrength", pt.denoiseStrength,
                                                    err, 0.25f, 3.0f) ||
                            !readOptionalUintField(L, ptIdx, "denoisePasses", pt.denoisePasses, err,
                                                   1u, 5u) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableVolumetricFog",
                                                         pt.enableVolumetricFog, err) ||
                            !readOptionalFloatField(L, ptIdx, "volumeAnisotropy",
                                                    pt.volumeAnisotropy, err, -0.9f, 0.9f) ||
                            !readOptionalFloatField(L, ptIdx, "volumeHeightFalloff",
                                                    pt.volumeHeightFalloff, err, 0.0f, 5.0f) ||
                            !readOptionalFloatField(L, ptIdx, "volumeBaseHeight",
                                                    pt.volumeBaseHeight, err, -1000.0f, 1000.0f) ||
                            !readOptionalFloatField(L, ptIdx, "volumeNoiseStrength",
                                                    pt.volumeNoiseStrength, err, 0.0f, 1.0f) ||
                            !readOptionalFloatField(L, ptIdx, "volumeNoiseScale",
                                                    pt.volumeNoiseScale, err, 0.01f, 50.0f) ||
                            !readOptionalUintField(L, ptIdx, "maxVolumeBounces",
                                                   pt.maxVolumeBounces, err, 1u, 16u) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableCaustics",
                                                         pt.enableCaustics, err) ||
                            !readOptionalUintField(L, ptIdx, "causticPhotonCount",
                                                   pt.causticPhotonCount, err, 1000u, 2000000u) ||
                            !readOptionalFloatField(L, ptIdx, "causticGatherRadius",
                                                    pt.causticGatherRadius, err, 0.005f, 2.0f) ||
                            !readOptionalFloatField(L, ptIdx, "causticIntensity",
                                                    pt.causticIntensity, err, 0.0f, 5.0f) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enableRestirDi",
                                                         pt.enableRestirDi, err) ||
                            !readOptionalUintField(L, ptIdx, "restirCandidates",
                                                   pt.restirCandidates, err, 4u, 64u) ||
                            !readOptionalUintField(L, ptIdx, "restirSpatialPasses",
                                                   pt.restirSpatialPasses, err, 0u, 3u) ||
                            !readOptionalBoolFieldStrict(L, ptIdx, "enablePathGuiding",
                                                         pt.enablePathGuiding, err) ||
                            !readOptionalFloatField(L, ptIdx, "guidingProbability",
                                                    pt.guidingProbability, err, 0.1f, 0.85f) ||
                            !readOptionalUintField(L, ptIdx, "guidingTrainingSpp",
                                                   pt.guidingTrainingSpp, err, 1u, 16u)) {
                            failed = true;
                        }
                        if (!failed) {
                            std::string denoiserStr;
                            bool denoiserSet = false;
                            if (!readOptionalStringField(L, ptIdx, "denoiserBackend", denoiserStr,
                                                         denoiserSet, err)) {
                                failed = true;
                            } else if (denoiserSet) {
                                const auto parsed = render::parseDenoiserBackend(denoiserStr);
                                if (!parsed.has_value()) {
                                    err = "pathTracer.denoiserBackend: invalid backend '" +
                                          denoiserStr + "' (expected svgf, metalfx, or oidn)";
                                    failed = true;
                                } else {
                                    pt.denoiserBackend = *parsed;
                                }
                            }
                        }
                        if (!failed) {
                            rawGetField(L, ptIdx, "volumeScatterAlbedo");
                            if (!lua_isnil(L, -1)) {
                                glm::vec3 parsedAlbedo{0.0f};
                                if (!readVec3At(L, -1, parsedAlbedo, err, "volumeScatterAlbedo")) {
                                    failed = true;
                                } else if (parsedAlbedo.x < 0.0f || parsedAlbedo.x > 0.99f ||
                                           parsedAlbedo.y < 0.0f || parsedAlbedo.y > 0.99f ||
                                           parsedAlbedo.z < 0.0f || parsedAlbedo.z > 0.99f) {
                                    err = "field 'volumeScatterAlbedo' components must be in range "
                                          "[0.0, 0.99]";
                                    failed = true;
                                } else {
                                    pt.volumeScatterAlbedo = parsedAlbedo;
                                }
                            }
                            lua_pop(L, 1);
                        }
                        lua_pop(L, 1);
                    }
                }

                if (!failed) {
                    rawGetField(L, 1, "whitted");
                    if (lua_isnil(L, -1)) {
                        lua_pop(L, 1);
                    } else if (!lua_istable(L, -1)) {
                        lua_pop(L, 1);
                        err = "rs.scene.setRenderSettings: field 'whitted' must be a table";
                        failed = true;
                    } else {
                        const int wIdx = lua_gettop(L);
                        auto& w = s.whitted;
                        if (!readOptionalUintField(L, wIdx, "samplesPerPixel", w.samplesPerPixel,
                                                   err, 1u, 16384u) ||
                            !readOptionalUintField(L, wIdx, "maxDepth", w.maxDepth, err, 1u, 32u) ||
                            !readOptionalFloatField(L, wIdx, "ambientStrength", w.ambientStrength,
                                                    err, 0.0f, 10.0f) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableShadows", w.enableShadows,
                                                         err) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableReflections",
                                                         w.enableReflections, err) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableRefractions",
                                                         w.enableRefractions, err) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableSoftShadows",
                                                         w.enableSoftShadows, err) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableGlossyReflRefr",
                                                         w.enableGlossyReflRefr, err) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableAmbientOcclusion",
                                                         w.enableAmbientOcclusion, err) ||
                            !readOptionalFloatField(L, wIdx, "aoRadius", w.aoRadius, err, 0.05f,
                                                    50.0f) ||
                            !readOptionalFloatField(L, wIdx, "aoStrength", w.aoStrength, err, 0.0f,
                                                    1.0f) ||
                            !readOptionalUintField(L, wIdx, "aoSamples", w.aoSamples, err, 1u,
                                                   16u) ||
                            !readOptionalBoolFieldStrict(L, wIdx, "enableVolumetricFog",
                                                         w.enableVolumetricFog, err) ||
                            !readOptionalFloatField(L, wIdx, "fogAnisotropy", w.fogAnisotropy, err,
                                                    -0.9f, 0.9f) ||
                            !readOptionalFloatField(L, wIdx, "fogScatterStrength",
                                                    w.fogScatterStrength, err, 0.0f, 10.0f) ||
                            !readOptionalUintField(L, wIdx, "fogSteps", w.fogSteps, err, 4u,
                                                   128u)) {
                            failed = true;
                        }
                        lua_pop(L, 1);
                    }
                }

                if (!failed) {
                    self->scene.renderSettings() = s;
                    self->notifySceneMutated();
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.setRenderSettings: ") + ex.what();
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
                const scene::SceneObject* existing =
                    self->scene.findObject(core::ObjectId{static_cast<uint64_t>(idArg)});
                if (existing == nullptr) {
                    err = "rs.scene.updateObject: no object with id " + std::to_string(idArg);
                    failed = true;
                } else {
                    scene::SceneObject patched = *existing;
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
                        // Re-acquire pointer right before commit so no stale vector pointer exists
                        scene::SceneObject* target =
                            self->scene.findObject(core::ObjectId{static_cast<uint64_t>(idArg)});
                        if (target == nullptr) {
                            err = "rs.scene.updateObject: object " + std::to_string(idArg) +
                                  " no longer exists";
                            failed = true;
                        } else {
                            *target = std::move(patched);
                            self->notifySceneMutated();
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.updateObject: ") + ex.what();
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
        if (removed) {
            self->notifySceneMutated();
        }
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
                        self->notifySceneMutated();
                        lua_pushinteger(L, static_cast<lua_Integer>(id.value));
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.scene.addLight: ") + ex.what();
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
        if (removed) {
            self->notifySceneMutated();
        }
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
                if (!failed && glm::length(cam.target - cam.position) < 1e-6f) {
                    err = "rs.camera.set: position and target cannot coincide";
                    failed = true;
                }
                if (!failed && glm::length(cam.up) < 1e-6f) {
                    err = "rs.camera.set: up vector cannot be zero-length";
                    failed = true;
                }
                if (!failed) {
                    self->scene.renderCamera() = cam;
                    self->notifySceneMutated();
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.camera.set: ") + ex.what();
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
                    self->notifySceneMutated();
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.camera.lookAt: ") + ex.what();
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
        bool failed = false;
        {
            std::string err;
            try {
                const auto engines = render::availableRenderEngines();
                lua_createtable(L, static_cast<int>(engines.size()), 0);
                for (size_t i = 0; i < engines.size(); ++i) {
                    lua_newtable(L);
                    setStringField(L, "id", engines[i].id);
                    setStringField(L, "displayName", engines[i].displayName);
                    setStringField(L, "details", engines[i].details);
                    lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.engines: ") + ex.what();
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

    static int luaRenderDenoisers(lua_State* L) {
        bool failed = false;
        {
            std::string err;
            try {
                constexpr std::array<scene::DenoiserBackend, 3> kBackends = {
                    scene::DenoiserBackend::Svgf,
                    scene::DenoiserBackend::MetalFx,
                    scene::DenoiserBackend::Oidn,
                };
                lua_createtable(L, static_cast<int>(kBackends.size()), 0);
                for (size_t i = 0; i < kBackends.size(); ++i) {
                    lua_newtable(L);
                    setStringField(L, "id", render::denoiserBackendToString(kBackends[i]));
                    setStringField(L, "displayName",
                                   render::denoiserBackendDisplayName(kBackends[i]));
                    setBoolField(L, "available", render::isDenoiserBackendAvailable(kBackends[i]));
                    lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.denoisers: ") + ex.what();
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
                    const bool isPathTracer = engineId.starts_with("pathtracer_");
                    bool& volFogTarget =
                        isPathTracer ? cfg.ptEnableVolumetricFog : cfg.enableVolumetricFog;
                    std::string denoiserStr;
                    bool denoiserSet = false;
                    std::string denoiserBackendStr;
                    bool denoiserBackendSet = false;
                    rawGetField(L, 1, "denoise");
                    const bool explicitDenoiseKey = !lua_isnil(L, -1);
                    lua_pop(L, 1);

                    if (!readOptionalUintField(L, 1, "width", cfg.width, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 1, "height", cfg.height, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 1, "spp", cfg.samplesPerPixel, err, 1u, 16384u) ||
                        !readOptionalUintField(L, 1, "samples", cfg.samplesPerPixel, err, 1u,
                                               16384u) ||
                        !readOptionalUintField(L, 1, "bounces", cfg.pathTracerBounces, err, 1u,
                                               32u) ||
                        !readOptionalUintField(L, 1, "maxDepth", cfg.maxDepth, err, 1u, 32u) ||
                        !readOptionalBoolFieldStrict(L, 1, "denoise", cfg.enableDenoise, err) ||
                        !readOptionalStringField(L, 1, "denoiser", denoiserStr, denoiserSet, err) ||
                        !readOptionalStringField(L, 1, "denoiserBackend", denoiserBackendStr,
                                                 denoiserBackendSet, err) ||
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
                        !readOptionalBoolFieldStrict(L, 1, "volumetricFog", volFogTarget, err) ||
                        !readOptionalBoolFieldStrict(L, 1, "caustics", cfg.ptEnableCaustics, err) ||
                        !readOptionalUintField(L, 1, "causticPhotons", cfg.ptCausticPhotonCount,
                                               err, 1000u, 2000000u) ||
                        !readOptionalFloatField(L, 1, "causticRadius", cfg.ptCausticGatherRadius,
                                                err, 0.005f, 2.0f) ||
                        !readOptionalFloatField(L, 1, "causticIntensity", cfg.ptCausticIntensity,
                                                err, 0.0f, 5.0f) ||
                        !readOptionalBoolFieldStrict(L, 1, "restirDi", cfg.ptEnableRestirDi, err) ||
                        !readOptionalUintField(L, 1, "restirCandidates", cfg.ptRestirCandidates,
                                               err, 4u, 64u) ||
                        !readOptionalUintField(L, 1, "restirSpatialPasses",
                                               cfg.ptRestirSpatialPasses, err, 0u, 3u) ||
                        !readOptionalBoolFieldStrict(L, 1, "pathGuiding", cfg.ptEnablePathGuiding,
                                                     err) ||
                        !readOptionalFloatField(L, 1, "guidingProbability",
                                                cfg.ptGuidingProbability, err, 0.1f, 0.85f) ||
                        !readOptionalUintField(L, 1, "guidingTrainingSpp", cfg.ptGuidingTrainingSpp,
                                               err, 1u, 16u) ||
                        !readOptionalFloatField(L, 1, "exposure", cfg.exposure, err, 1e-4f, 1e4f) ||
                        !readOptionalBoolFieldStrict(L, 1, "acesToneMap", cfg.acesToneMap, err) ||
                        !readOptionalUintField(L, 1, "threads", cfg.threadCount, err, 0u, 256u)) {
                        failed = true;
                    }
                    if (!failed && (denoiserSet || denoiserBackendSet)) {
                        const std::string& rawDenoiser =
                            denoiserSet ? denoiserStr : denoiserBackendStr;
                        const auto parsed = render::parseDenoiserBackend(rawDenoiser);
                        if (!parsed.has_value()) {
                            err = "rs.render.render: invalid denoiser '" + rawDenoiser +
                                  "' (expected svgf, metalfx, or oidn)";
                            failed = true;
                        } else {
                            cfg.denoiserBackend = *parsed;
                            if (!explicitDenoiseKey) {
                                cfg.enableDenoise = true;
                            }
                        }
                    }
                }

                if (!failed && hasOutputPath &&
                    !validateLuaPathString(outputPathStr, err, "output")) {
                    failed = true;
                }

                if (!failed) {
                    // Declare Framebuffer BEFORE IRenderEngine so reverse destruction joins worker
                    // threads before releasing framebuffer memory even during unwinding.
                    scene::Framebuffer fb;
                    auto engineRes = render::createRenderEngine(engineId);
                    if (engineRes.isErr()) {
                        err = "rs.render.render: " + engineRes.error();
                        failed = true;
                    } else {
                        auto engine = std::move(engineRes.value());
                        auto snapshot = render::SceneSnapshot::buildFromScene(self->scene);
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
                                        pushNewImage(L, outW, outH, rgba8, hdrStats);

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

                    if (!failed && hasOutputPath &&
                        !validateLuaPathString(outputPathStr, err, "output")) {
                        failed = true;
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
                                pushNewImage(L, outW, outH, rgba8);
                            }
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.aov: ") + ex.what();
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

    static void pushPixelTraceTable(lua_State* L, const render::PixelTraceDebug& trace) {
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
            setNumberField(L, "vDotRawShadingN", static_cast<double>(b.vDotRawShadingN));
            setNumberField(L, "vDotShadingN", static_cast<double>(b.vDotShadingN));
            setStringField(L, "bsdfBranch", b.bsdfBranch);
            setVec3Field(L, "nextDir", b.nextDir);
            setNumberField(L, "nextDirDotGeomN", static_cast<double>(b.nextDirDotGeomN));
            setVec3Field(L, "throughput", b.throughput);
            setVec3Field(L, "directRadiance", b.directRadiance);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
        }
        lua_setfield(L, -2, "bounces");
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
                                               32u) ||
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
                        pushPixelTraceTable(L, trace);
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.tracePixel: ") + ex.what();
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

    static int luaRenderTracePixels(lua_State* L) {
        auto* self = fromUpvalue(L);
        luaL_checktype(L, 1, LUA_TTABLE);
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
        }

        bool failed = false;
        {
            std::string err;
            try {
                constexpr size_t kMaxBatchPixels = 262'144u;
                render::RenderConfig cfg = render::RenderConfig::fromSceneSettings(
                    self->scene.renderSettings(), "pathtracer_cpu");
                cfg.width = kDefaultRenderWidth;
                cfg.height = kDefaultRenderHeight;
                uint32_t sampleIndex = 0u;

                if (!lua_isnoneornil(L, 2)) {
                    if (!readOptionalUintField(L, 2, "width", cfg.width, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 2, "height", cfg.height, err, 1u,
                                               kMaxLuaRenderDim) ||
                        !readOptionalUintField(L, 2, "sampleIndex", sampleIndex, err, 0u,
                                               1'000'000u) ||
                        !readOptionalUintField(L, 2, "bounces", cfg.pathTracerBounces, err, 1u,
                                               32u) ||
                        !readOptionalBoolFieldStrict(L, 2, "nee", cfg.enableNextEventEstimation,
                                                     err)) {
                        failed = true;
                    }
                }

                std::vector<glm::uvec2> coords;
                if (!failed) {
                    const size_t nCoords = static_cast<size_t>(lua_rawlen(L, 1));
                    if (nCoords > kMaxBatchPixels) {
                        err = "rs.render.tracePixels: coordinate count exceeds maximum 262144";
                        failed = true;
                    } else {
                        coords.reserve(nCoords);
                        for (size_t i = 1u; i <= nCoords; ++i) {
                            lua_rawgeti(L, 1, static_cast<lua_Integer>(i));
                            if (!lua_istable(L, -1)) {
                                lua_pop(L, 1);
                                err = "rs.render.tracePixels: entry " + std::to_string(i) +
                                      " must be a {px, py} table";
                                failed = true;
                                break;
                            }
                            lua_rawgeti(L, -1, 1);
                            lua_rawgeti(L, -2, 2);
                            int okX = 0;
                            int okY = 0;
                            const lua_Integer px =
                                (lua_type(L, -2) == LUA_TNUMBER) ? lua_tointegerx(L, -2, &okX) : -1;
                            const lua_Integer py =
                                (lua_type(L, -1) == LUA_TNUMBER) ? lua_tointegerx(L, -1, &okY) : -1;
                            lua_pop(L, 3);
                            if (okX == 0 || okY == 0 || px < 0 || py < 0 ||
                                static_cast<uint64_t>(px) >= static_cast<uint64_t>(cfg.width) ||
                                static_cast<uint64_t>(py) >= static_cast<uint64_t>(cfg.height)) {
                                err = "rs.render.tracePixels: entry " + std::to_string(i) +
                                      " pixel (" + std::to_string(px) + ", " + std::to_string(py) +
                                      ") out of bounds for " + std::to_string(cfg.width) + "x" +
                                      std::to_string(cfg.height);
                                failed = true;
                                break;
                            }
                            coords.emplace_back(static_cast<uint32_t>(px),
                                                static_cast<uint32_t>(py));
                        }
                    }
                }

                if (!failed) {
                    const auto traces =
                        render::tracePixelsDebug(self->scene, cfg, coords, sampleIndex);
                    lua_createtable(L, static_cast<int>(traces.size()), 0);
                    for (size_t i = 0; i < traces.size(); ++i) {
                        pushPixelTraceTable(L, traces[i]);
                        lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1u));
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.render.tracePixels: ") + ex.what();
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
        bool failed = false;
        {
            std::string err;
            try {
                core::logMessage(level, std::string_view{catRaw, catLen},
                                 std::string_view{msgRaw, msgLen});
            } catch (const std::exception& ex) {
                err = std::string("rs.log: ") + ex.what();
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
        bool failed = false;
        {
            std::string err;
            try {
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
            } catch (const std::exception& ex) {
                err = std::string("rs.log.entries: ") + ex.what();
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
        bindMethod("loadTexture", &Impl::luaSceneLoadTexture);
        bindMethod("addMaterial", &Impl::luaSceneAddMaterial);
        bindMethod("addObject", &Impl::luaSceneAddObject);
        bindMethod("addMesh", &Impl::luaSceneAddMesh);
        bindMethod("updateObject", &Impl::luaSceneUpdateObject);
        bindMethod("removeObject", &Impl::luaSceneRemoveObject);
        bindMethod("objects", &Impl::luaSceneObjects);
        bindMethod("addLight", &Impl::luaSceneAddLight);
        bindMethod("removeLight", &Impl::luaSceneRemoveLight);
        bindMethod("lights", &Impl::luaSceneLights);
        bindMethod("renderSettings", &Impl::luaSceneRenderSettings);
        bindMethod("setRenderSettings", &Impl::luaSceneSetRenderSettings);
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
        bindMethod("denoisers", &Impl::luaRenderDenoisers);
        bindMethod("render", &Impl::luaRenderRender);
        bindMethod("aov", &Impl::luaRenderAov);
        bindMethod("tracePixel", &Impl::luaRenderTracePixel);
        bindMethod("tracePixels", &Impl::luaRenderTracePixels);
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

void LuaEngine::setSceneCallbacks(SceneMutatedFn onMutated, SceneReplacedFn onReplaced) {
    if (m_impl) {
        m_impl->onSceneMutated = std::move(onMutated);
        m_impl->onSceneReplaced = std::move(onReplaced);
    }
}

core::Result<void> LuaEngine::runFile(const std::filesystem::path& path) {
    if (!m_impl || m_impl->L == nullptr) {
        return core::Result<void>::err("LuaEngine is not initialized");
    }
    auto textRes = readScriptFileText(path);
    if (textRes.isErr()) {
        return core::Result<void>::err(textRes.error());
    }
    const std::string& code = textRes.value();
    const std::string chunkName = "@" + io::pathToUtf8Safe(path);
    const int loadStatus =
        luaL_loadbufferx(m_impl->L, code.data(), code.size(), chunkName.c_str(), "t");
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

    auto textRes = readScriptFileText(path);
    if (textRes.isErr()) {
        return core::Result<void>::err(textRes.error());
    }
    const std::string& code = textRes.value();
    const std::string chunkName = "@" + io::pathToUtf8Safe(path);

    lua_State* co = lua_newthread(m_impl->L);
    const int ref = luaL_ref(m_impl->L, LUA_REGISTRYINDEX);
    const int loadStatus = luaL_loadbufferx(co, code.data(), code.size(), chunkName.c_str(), "t");
    if (loadStatus != LUA_OK) {
        std::string err = lua_isstring(co, -1) ? std::string(lua_tostring(co, -1))
                                               : std::string("Failed to load Lua script file");
        lua_pop(co, 1);
        (void)lua_closethread(co, m_impl->L);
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

lua_State* LuaEngine::activeCoroutine() noexcept {
    return m_impl ? m_impl->co : nullptr;
}

lua_State* LuaEngine::rawState() noexcept {
    return m_impl ? m_impl->L : nullptr;
}

} // namespace rs::script
