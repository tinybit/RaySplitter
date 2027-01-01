cmake_minimum_required(VERSION 3.24)

if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
endif()

project(RaySplitterDeps LANGUAGES C CXX)

include(ExternalProject)
include("${CMAKE_CURRENT_LIST_DIR}/../deps_versions.cmake")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug")
endif()

# Normalize backslashes on Windows so ExternalProject_Add never misparses escape sequences.
file(TO_CMAKE_PATH "${CMAKE_INSTALL_PREFIX}" RS_INSTALL_PREFIX)

# Forward common generator, compiler, and install prefix settings into each top-level dep build.
set(RS_EP_COMMON_ARGS
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_INSTALL_PREFIX=${RS_INSTALL_PREFIX}
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_INSTALL_MESSAGE=LAZY
    -DCMAKE_POLICY_DEFAULT_CMP0141=NEW
)

if(MSVC)
    list(APPEND RS_EP_COMMON_ARGS -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded)
endif()

if(CMAKE_C_COMPILER_LAUNCHER)
    list(APPEND RS_EP_COMMON_ARGS -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER})
endif()
if(CMAKE_CXX_COMPILER_LAUNCHER)
    list(APPEND RS_EP_COMMON_ARGS -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER})
endif()
if(CMAKE_DISABLE_PRECOMPILE_HEADERS)
    list(APPEND RS_EP_COMMON_ARGS -DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON)
endif()

# ------------------------------------------------------------------------------
# 1. SDL3 (static library + relocatable SDL3Config.cmake)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_sdl3
    URL "${RS_DEP_SDL3_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CMAKE_GENERATOR "${CMAKE_GENERATOR}"
    CMAKE_ARGS
        ${RS_EP_COMMON_ARGS}
        -DSDL_SHARED=OFF
        -DSDL_STATIC=ON
        -DSDL_INSTALL=ON
        -DSDL_RELOCATABLE=ON
        -DSDL_INSTALL_DOCS=OFF
        -DSDL_INSTALL_TESTS=OFF
        -DSDL_INSTALL_CPACK=OFF
        -DSDL_TEST_LIBRARY=OFF
        -DSDL_TESTS=OFF
        -DSDL_EXAMPLES=OFF
        -DSDL_AUDIO=OFF
        -DSDL_CAMERA=OFF
        -DSDL_JOYSTICK=OFF
        -DSDL_HAPTIC=OFF
        -DSDL_SENSOR=OFF
)

# ------------------------------------------------------------------------------
# 2. Catch2 v3 (built as top-level project so Catch2Config.cmake + Catch.cmake install)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_catch2
    URL "${RS_DEP_CATCH2_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CMAKE_GENERATOR "${CMAKE_GENERATOR}"
    CMAKE_ARGS
        ${RS_EP_COMMON_ARGS}
        -DCMAKE_CXX_STANDARD=20
        -DBUILD_TESTING=OFF
        -DCATCH_INSTALL_DOCS=OFF
        -DCATCH_INSTALL_EXTRAS=ON
)

# ------------------------------------------------------------------------------
# 3. GLM (header-only + glmConfig.cmake)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_glm
    URL "${RS_DEP_GLM_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CMAKE_GENERATOR "${CMAKE_GENERATOR}"
    CMAKE_ARGS
        ${RS_EP_COMMON_ARGS}
        -DGLM_BUILD_TESTS=OFF
        -DGLM_BUILD_INSTALL=ON
)

# ------------------------------------------------------------------------------
# 4. nlohmann/json (header-only + nlohmann_jsonConfig.cmake)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_nlohmann_json
    URL "${RS_DEP_NLOHMANN_JSON_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CMAKE_GENERATOR "${CMAKE_GENERATOR}"
    CMAKE_ARGS
        ${RS_EP_COMMON_ARGS}
        -DJSON_BuildTests=OFF
        -DJSON_Install=ON
)

# ------------------------------------------------------------------------------
# 5. Dear ImGui & ImGuizmo (source-installed into prefix so zero network fetch is needed)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_imgui
    URL "${RS_DEP_IMGUI_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND
        "${CMAKE_COMMAND}" -E remove_directory
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/imgui"
    COMMAND
        "${CMAKE_COMMAND}" -E copy_directory
        "<SOURCE_DIR>"
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/imgui"
)

ExternalProject_Add(dep_imguizmo
    URL "${RS_DEP_IMGUIZMO_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND
        "${CMAKE_COMMAND}" -E remove_directory
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/imguizmo"
    COMMAND
        "${CMAKE_COMMAND}" -E copy_directory
        "<SOURCE_DIR>"
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/imguizmo"
)

# ------------------------------------------------------------------------------
# 6. Lua 5.4.7 (source-installed into prefix; compiled as C++ inside root rs_lua)
# ------------------------------------------------------------------------------
ExternalProject_Add(dep_lua
    URL "${RS_DEP_LUA_URL}"
    URL_HASH "SHA256=${RS_DEP_LUA_SHA256}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND
        "${CMAKE_COMMAND}" -E remove_directory
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/lua"
    COMMAND
        "${CMAKE_COMMAND}" -E copy_directory
        "<SOURCE_DIR>"
        "${RS_INSTALL_PREFIX}/share/raysplitter-sources/lua"
)
