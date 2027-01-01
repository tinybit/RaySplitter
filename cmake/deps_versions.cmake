# Single source of truth for pinned RaySplitter third-party dependency archives.
# Shared by root CMakeLists.txt (fallback FetchContent) and cmake/deps/CMakeLists.txt (prebuilt prefix).

set(RS_DEP_SDL3_URL
    "https://github.com/libsdl-org/SDL/archive/refs/tags/release-3.4.22.tar.gz")

set(RS_DEP_GLM_URL
    "https://github.com/g-truc/glm/archive/refs/tags/1.0.3.tar.gz")

set(RS_DEP_NLOHMANN_JSON_URL
    "https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz")

set(RS_DEP_IMGUI_URL
    "https://github.com/ocornut/imgui/archive/refs/tags/v1.93.1-docking.tar.gz")

set(RS_DEP_IMGUIZMO_URL
    "https://github.com/CedricGuillemet/ImGuizmo/archive/5b473bc30438dc128520b90b688745bca85c4a91.tar.gz")

set(RS_DEP_CATCH2_URL
    "https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz")

set(RS_DEP_LUA_URL
    "https://www.lua.org/ftp/lua-5.4.7.tar.gz")
set(RS_DEP_LUA_SHA256
    "9fbf5e28ef86c69858f6d3d34eccc32e911c1a28b4120ff3e84aaa70cfbf1e30")
