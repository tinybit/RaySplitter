cmake_minimum_required(VERSION 3.24)

if(POLICY CMP0141)
    # Honor CMAKE_MSVC_DEBUG_INFORMATION_FORMAT (needed for /Z7 with sccache on MSVC)
    cmake_policy(SET CMP0141 NEW)
endif()

project(RaySplitter VERSION 0.1.0 LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()

option(RS_BUILD_TESTS "Build RaySplitter headless Catch2 unit tests" ON)
option(RS_USE_COMPILER_CACHE "Automatically use sccache or ccache when available" ON)
option(RS_ENABLE_OIDN "Enable optional Intel Open Image Denoise (OIDN) neural denoiser backend" OFF)

# ------------------------------------------------------------------------------
# Optional Compiler Cache Auto-Detection (sccache preferred, ccache fallback)
# ------------------------------------------------------------------------------
if(RS_USE_COMPILER_CACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(RS_COMPILER_CACHE_PROGRAM NAMES sccache ccache)
    if(RS_COMPILER_CACHE_PROGRAM)
        message(STATUS "RaySplitter: enabling compiler cache: ${RS_COMPILER_CACHE_PROGRAM}")
        set(CMAKE_C_COMPILER_LAUNCHER "${RS_COMPILER_CACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${RS_COMPILER_CACHE_PROGRAM}")
        if(APPLE)
            set(CMAKE_OBJCXX_COMPILER_LAUNCHER "${RS_COMPILER_CACHE_PROGRAM}")
        endif()
        # Disable PCH (e.g. SDL3's cmake_pch.h) so every third-party .c/.cpp unit hits cache cleanly.
        set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON CACHE BOOL "" FORCE)
        if(MSVC AND NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
            # Embedded /Z7 debug info allows sccache to cache MSVC object files without .pdb locks.
            set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded" CACHE STRING "" FORCE)
        endif()
    endif()
endif()

include(FetchContent)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps_versions.cmake")

# Optional prebuilt dependency prefix (used in CI and reusable across local git worktrees).
# Can be passed via -DRS_DEPS_PREFIX=/path/to/prefix or the RS_DEPS_PREFIX environment variable.
set(RS_DEPS_PREFIX "" CACHE PATH "Optional prebuilt third-party dependency install prefix")
if(NOT RS_DEPS_PREFIX AND DEFINED ENV{RS_DEPS_PREFIX} AND NOT "$ENV{RS_DEPS_PREFIX}" STREQUAL "")
    set(RS_DEPS_PREFIX "$ENV{RS_DEPS_PREFIX}")
endif()
if(RS_DEPS_PREFIX)
    list(PREPEND CMAKE_PREFIX_PATH "${RS_DEPS_PREFIX}")
    message(STATUS "RaySplitter: searching prebuilt dependencies in ${RS_DEPS_PREFIX}")
endif()

# ------------------------------------------------------------------------------
# Warning & Platform Hygiene Helper (applied strictly to RaySplitter targets)
# ------------------------------------------------------------------------------
function(rs_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /EHsc)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    target_compile_definitions(${target_name} PRIVATE GLM_FORCE_INLINE)
endfunction()

# Enable Release LTO/IPO when supported so cross-library hot calls (e.g., intersectUnitPrimitive)
# inline seamlessly across rs_core, rs_scene, and rs_render_whitted.
include(CheckIPOSupported)
check_ipo_supported(RESULT RS_IPO_SUPPORTED OUTPUT RS_IPO_ERROR)
if(RS_IPO_SUPPORTED AND CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    message(STATUS "RaySplitter: enabling Release LTO / IPO")
endif()

# ------------------------------------------------------------------------------
# Pinned Third-Party Dependencies
# When RS_DEPS_PREFIX is set (CI / GHCR image / shared local worktree prefix), resolve exact
# pinned CONFIG packages strictly from RS_DEPS_PREFIX (~1s configure, zero SDL3 probes).
# Otherwise fall back to pinned FetchContent archives so local builds work with zero setup and
# never accidentally pick up mismatched system/Homebrew dynamic libraries.
# ------------------------------------------------------------------------------
if(RS_DEPS_PREFIX AND EXISTS "${RS_DEPS_PREFIX}/share/raysplitter-sources/imgui/imgui.cpp")
    find_package(SDL3 CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${RS_DEPS_PREFIX}")
    find_package(glm CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${RS_DEPS_PREFIX}")
    find_package(nlohmann_json CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${RS_DEPS_PREFIX}")
    if(RS_BUILD_TESTS)
        find_package(Catch2 3 CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${RS_DEPS_PREFIX}")
    endif()
    set(imgui_SOURCE_DIR "${RS_DEPS_PREFIX}/share/raysplitter-sources/imgui")
    set(imguizmo_SOURCE_DIR "${RS_DEPS_PREFIX}/share/raysplitter-sources/imguizmo")
else()
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SDL_AUDIO OFF CACHE BOOL "" FORCE)
    set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
    set(SDL_JOYSTICK OFF CACHE BOOL "" FORCE)
    set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
    set(SDL_SENSOR OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        SDL3
        URL "${RS_DEP_SDL3_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glm
        URL "${RS_DEP_GLM_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        nlohmann_json
        URL "${RS_DEP_NLOHMANN_JSON_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    FetchContent_Declare(
        imgui
        URL "${RS_DEP_IMGUI_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    FetchContent_Declare(
        imguizmo
        URL "${RS_DEP_IMGUIZMO_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    if(RS_BUILD_TESTS)
        FetchContent_Declare(
            Catch2
            URL "${RS_DEP_CATCH2_URL}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(SDL3 glm nlohmann_json imgui imguizmo Catch2)
    else()
        FetchContent_MakeAvailable(SDL3 glm nlohmann_json imgui imguizmo)
    endif()
endif()

# ------------------------------------------------------------------------------
# Third-Party Wrapper Targets (SYSTEM includes keep external warnings silent)
# ------------------------------------------------------------------------------
add_library(rs_glad STATIC
    third_party/glad/src/gl.c
)
target_include_directories(rs_glad SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glad/include
)

# Core Dear ImGui (no platform/graphics backend leaked here)
add_library(rs_imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
)
target_include_directories(rs_imgui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

# ImGuizmo (draws purely onto ImGui::GetWindowDrawList(); graphics-API agnostic)
if(TARGET imguizmo)
    # Exclude ImGuizmo's upstream target (which expects a global 'imgui' target and includes
    # unused GraphEditor/Sequencer sources); we compile only ImGuizmo.cpp into rs_imguizmo.
    set_target_properties(imguizmo PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()
add_library(rs_imguizmo STATIC
    ${imguizmo_SOURCE_DIR}/src/ImGuizmo.cpp
)
target_include_directories(rs_imguizmo SYSTEM PUBLIC
    ${imguizmo_SOURCE_DIR}/src
)
target_link_libraries(rs_imguizmo PUBLIC rs_imgui)

# ------------------------------------------------------------------------------
# Layer 1: rs_core (glm + C++20 stdlib only)
# ------------------------------------------------------------------------------
add_library(rs_core STATIC
    src/core/log.cpp
    src/core/math.cpp
)
target_include_directories(rs_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(rs_core PUBLIC glm::glm)
rs_apply_warnings(rs_core)

# ------------------------------------------------------------------------------
# Layer 2: rs_scene (depends strictly on rs_core)
# ------------------------------------------------------------------------------
add_library(rs_scene STATIC
    src/scene/bvh.cpp
    src/scene/bvh4.cpp
    src/scene/camera.cpp
    src/scene/primitive.cpp
    src/scene/texture.cpp
    src/scene/triangle_mesh.cpp
    src/scene/scene.cpp
    src/scene/picking.cpp
    src/scene/framebuffer.cpp
    src/scene/undo_stack.cpp
)
target_link_libraries(rs_scene PUBLIC rs_core)
rs_apply_warnings(rs_scene)

# Header-only vendored third-party wrappers (SYSTEM includes keep external warnings silent)
add_library(rs_stb INTERFACE)
target_include_directories(rs_stb SYSTEM INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)

add_library(rs_tinyobj INTERFACE)
target_include_directories(rs_tinyobj SYSTEM INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tinyobjloader
)

add_library(rs_cgltf INTERFACE)
target_include_directories(rs_cgltf SYSTEM INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgltf
)

# Vendored MIT miniz ZIP library (isolated target with warnings suppressed cleanly)
add_library(rs_miniz STATIC
    third_party/miniz/miniz.c
)
target_include_directories(rs_miniz SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz
)
set_source_files_properties(third_party/miniz/miniz.c
    PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>"
)

# Embedded MIT Lua 5.4.7 library (pinned FetchContent / RS_DEPS_PREFIX; isolated target)
if(RS_DEPS_PREFIX AND EXISTS "${RS_DEPS_PREFIX}/share/raysplitter-sources/lua/src/lua.h")
    set(RS_LUA_SRC_DIR "${RS_DEPS_PREFIX}/share/raysplitter-sources/lua/src")
else()
    FetchContent_Declare(
        lua
        URL "${RS_DEP_LUA_URL}"
        URL_HASH "SHA256=${RS_DEP_LUA_SHA256}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(lua)
    set(RS_LUA_SRC_DIR "${lua_SOURCE_DIR}/src")
endif()

set(RS_LUA_SOURCES
    ${RS_LUA_SRC_DIR}/lapi.c
    ${RS_LUA_SRC_DIR}/lauxlib.c
    ${RS_LUA_SRC_DIR}/lbaselib.c
    ${RS_LUA_SRC_DIR}/lcode.c
    ${RS_LUA_SRC_DIR}/lcorolib.c
    ${RS_LUA_SRC_DIR}/lctype.c
    ${RS_LUA_SRC_DIR}/ldblib.c
    ${RS_LUA_SRC_DIR}/ldebug.c
    ${RS_LUA_SRC_DIR}/ldo.c
    ${RS_LUA_SRC_DIR}/ldump.c
    ${RS_LUA_SRC_DIR}/lfunc.c
    ${RS_LUA_SRC_DIR}/lgc.c
    ${RS_LUA_SRC_DIR}/linit.c
    ${RS_LUA_SRC_DIR}/liolib.c
    ${RS_LUA_SRC_DIR}/llex.c
    ${RS_LUA_SRC_DIR}/lmathlib.c
    ${RS_LUA_SRC_DIR}/lmem.c
    ${RS_LUA_SRC_DIR}/loadlib.c
    ${RS_LUA_SRC_DIR}/lobject.c
    ${RS_LUA_SRC_DIR}/lopcodes.c
    ${RS_LUA_SRC_DIR}/loslib.c
    ${RS_LUA_SRC_DIR}/lparser.c
    ${RS_LUA_SRC_DIR}/lstate.c
    ${RS_LUA_SRC_DIR}/lstring.c
    ${RS_LUA_SRC_DIR}/lstrlib.c
    ${RS_LUA_SRC_DIR}/ltable.c
    ${RS_LUA_SRC_DIR}/ltablib.c
    ${RS_LUA_SRC_DIR}/ltm.c
    ${RS_LUA_SRC_DIR}/lundump.c
    ${RS_LUA_SRC_DIR}/lutf8lib.c
    ${RS_LUA_SRC_DIR}/lvm.c
    ${RS_LUA_SRC_DIR}/lzio.c
)
add_library(rs_lua STATIC ${RS_LUA_SOURCES})
target_include_directories(rs_lua SYSTEM PUBLIC
    ${RS_LUA_SRC_DIR}
)
# Compile Lua 5.4.7 as C++ so Lua errors/yields unwind C++ RAII locals via C++ exceptions
# instead of C longjmp (ldo.c LUAI_THROW), eliminating UB across C++ host callbacks.
set_source_files_properties(${RS_LUA_SOURCES}
    PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/w;/EHsc,-w>"
)
if(UNIX)
    target_compile_definitions(rs_lua PRIVATE LUA_USE_POSIX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(rs_lua PUBLIC m)
endif()

# ------------------------------------------------------------------------------
# Layer 3: rs_io (depends strictly on rs_scene + nlohmann_json + stb/tinyobj/cgltf/miniz)
# ------------------------------------------------------------------------------
add_library(rs_io STATIC
    src/io/io_utils.cpp
    src/io/scene_json.cpp
    src/io/image_io.cpp
    src/io/texture_io.cpp
    src/io/mesh_import.cpp
    src/io/gltf_export.cpp
    src/io/scene_archive.cpp
    src/io/recent_files.cpp
)
target_link_libraries(rs_io
    PUBLIC
    rs_scene
    nlohmann_json::nlohmann_json
    PRIVATE
    rs_stb
    rs_tinyobj
    rs_cgltf
    rs_miniz
)
rs_apply_warnings(rs_io)

# ------------------------------------------------------------------------------
# Layer 4b: rs_render_api (Swappable ray-tracing engine seam — 100% headless)
# ------------------------------------------------------------------------------
set(RS_RENDER_API_SOURCES
    src/render/scene_snapshot.cpp
    src/render/diagnostics.cpp
    src/render/caustic_photon_map.cpp
    src/render/path_guiding.cpp
    src/render/denoiser.cpp
    src/render/denoiser_oidn.cpp
)
if(APPLE)
    list(APPEND RS_RENDER_API_SOURCES src/render/denoiser_metalfx.mm)
endif()

add_library(rs_render_api STATIC
    ${RS_RENDER_API_SOURCES}
)
target_link_libraries(rs_render_api PUBLIC rs_scene)
if(APPLE)
    set_source_files_properties(src/render/denoiser_metalfx.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(rs_render_api PRIVATE "-framework Metal" "-framework Foundation")
    find_library(RS_METALFX_FRAMEWORK MetalFX)
    if(RS_METALFX_FRAMEWORK)
        target_link_libraries(rs_render_api PRIVATE "-weak_framework MetalFX")
        target_compile_definitions(rs_render_api PRIVATE RS_HAS_METALFX_FRAMEWORK=1)
    endif()
endif()
if(RS_ENABLE_OIDN)
    find_package(OpenImageDenoise CONFIG QUIET)
    if(NOT OpenImageDenoise_FOUND)
        set(RS_OIDN_URL "")
        if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            set(RS_OIDN_URL "${RS_DEP_OIDN_MACOS_ARM64_URL}")
        elseif(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            set(RS_OIDN_URL "${RS_DEP_OIDN_LINUX_X64_URL}")
        elseif(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
            set(RS_OIDN_URL "${RS_DEP_OIDN_WINDOWS_X64_URL}")
        endif()
        if(RS_OIDN_URL)
            FetchContent_Declare(
                rs_oidn_prebuilt
                URL "${RS_OIDN_URL}"
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
            FetchContent_MakeAvailable(rs_oidn_prebuilt)
            list(PREPEND CMAKE_PREFIX_PATH "${rs_oidn_prebuilt_SOURCE_DIR}")
            find_package(OpenImageDenoise CONFIG REQUIRED NO_DEFAULT_PATH
                PATHS "${rs_oidn_prebuilt_SOURCE_DIR}")
        else()
            message(FATAL_ERROR
                "RS_ENABLE_OIDN=ON requested, but OpenImageDenoise was not found in "
                "RS_DEPS_PREFIX / CMAKE_PREFIX_PATH and no prebuilt archive is pinned for "
                "${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}.")
        endif()
    endif()
    target_link_libraries(rs_render_api PRIVATE OpenImageDenoise::OpenImageDenoise)
    target_compile_definitions(rs_render_api PRIVATE RS_HAS_OIDN=1)
    message(STATUS "RaySplitter: Intel Open Image Denoise (OIDN) neural denoiser enabled")
endif()
rs_apply_warnings(rs_render_api)

# ------------------------------------------------------------------------------
# Layer 4b Engine: rs_render_whitted (Multithreaded CPU Whitted/Blinn-Phong)
# ------------------------------------------------------------------------------
find_package(Threads REQUIRED)

set(RS_RENDER_WHITTED_SOURCES
    src/render/engines/whitted_cpu/whitted_cpu_engine.cpp
    src/render/engines/pathtracer_cpu/pathtracer_cpu_engine.cpp
    src/render/registry.cpp
)

if(APPLE)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")

    set(RS_METAL_SHADER_IN
        "${CMAKE_CURRENT_SOURCE_DIR}/src/render/engines/whitted_metal/whitted_metal_shader.metal")
    set(RS_METAL_SHADER_OUT
        "${CMAKE_CURRENT_BINARY_DIR}/generated/whitted_metal_shader_src.hpp")
    add_custom_command(
        OUTPUT "${RS_METAL_SHADER_OUT}"
        COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_FILE=${RS_METAL_SHADER_IN}"
                "-DOUTPUT_FILE=${RS_METAL_SHADER_OUT}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        DEPENDS "${RS_METAL_SHADER_IN}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        COMMENT "Embedding Whitted Metal compute shader"
        VERBATIM
    )

    set(RS_PT_METAL_SHADER_IN
        "${CMAKE_CURRENT_SOURCE_DIR}/src/render/engines/pathtracer_metal/pathtracer_metal_shader.metal")
    set(RS_PT_METAL_SHADER_OUT
        "${CMAKE_CURRENT_BINARY_DIR}/generated/pathtracer_metal_shader_src.hpp")
    add_custom_command(
        OUTPUT "${RS_PT_METAL_SHADER_OUT}"
        COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_FILE=${RS_PT_METAL_SHADER_IN}"
                "-DOUTPUT_FILE=${RS_PT_METAL_SHADER_OUT}"
                "-DSHADER_NAMESPACE=rs::render::pathtracer_metal"
                "-DSHADER_FUNC=pathtracerMetalShaderSource"
                "-DSHADER_CHUNKS_VAR=kPathTracerMetalShaderChunks"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        DEPENDS "${RS_PT_METAL_SHADER_IN}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        COMMENT "Embedding Path Tracer Metal compute shader"
        VERBATIM
    )

    list(APPEND RS_RENDER_WHITTED_SOURCES
        src/render/engines/whitted_metal/whitted_metal_engine.mm
        "${RS_METAL_SHADER_OUT}"
        src/render/engines/pathtracer_metal/pathtracer_metal_engine.mm
        "${RS_PT_METAL_SHADER_OUT}"
    )
endif()

add_library(rs_render_whitted STATIC
    ${RS_RENDER_WHITTED_SOURCES}
)
target_link_libraries(rs_render_whitted
    PUBLIC
    rs_render_api
    PRIVATE
    Threads::Threads
)
if(APPLE)
    target_include_directories(rs_render_whitted PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(rs_render_whitted PRIVATE RS_HAS_METAL_ENGINE=1)
    set_source_files_properties(
        src/render/engines/whitted_metal/whitted_metal_engine.mm
        src/render/engines/pathtracer_metal/pathtracer_metal_engine.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(rs_render_whitted PRIVATE "-framework Metal" "-framework Foundation")
endif()
rs_apply_warnings(rs_render_whitted)

# ------------------------------------------------------------------------------
# Layer 4c: rs_script (Headless Lua 5.4 Scripting & Observability API — zero SDL/ImGui/GPU)
# ------------------------------------------------------------------------------
add_library(rs_script STATIC
    src/script/lua_engine.cpp
)
target_link_libraries(rs_script
    PUBLIC
    rs_io
    rs_render_whitted
    rs_lua
)
rs_apply_warnings(rs_script)

# ------------------------------------------------------------------------------
# Layer 4a Common: rs_gfx_common (Pure C++20 viewport prep — zero SDL/ImGui/GPU)
# ------------------------------------------------------------------------------
add_library(rs_gfx_common STATIC
    src/gfx/primitive_geometry.cpp
    src/gfx/image_utils.cpp
    src/gfx/viewport_draw_list.cpp
    src/gfx/gizmo_math.cpp
)
target_link_libraries(rs_gfx_common PUBLIC rs_scene)
rs_apply_warnings(rs_gfx_common)

# Third-party ImGui SDL3 platform backend isolated in its own target so warnings stay quiet cleanly
add_library(rs_imgui_sdl3 STATIC
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
)
target_link_libraries(rs_imgui_sdl3 PUBLIC
    rs_imgui
    SDL3::SDL3-static
)
set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
    PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>"
)

# ------------------------------------------------------------------------------
# Layer 4a: rs_gfx_api (Viewport backend interface — zero OpenGL/Metal/Vulkan)
# ------------------------------------------------------------------------------
add_library(rs_gfx_api STATIC
    src/gfx/imgui_setup.cpp
)
target_link_libraries(rs_gfx_api PUBLIC
    rs_gfx_common
    rs_imgui_sdl3
)
rs_apply_warnings(rs_gfx_api)

# ------------------------------------------------------------------------------
# Layer 4a Backend: rs_gfx_opengl (OpenGL 4.1 Core — macOS, Windows, Linux)
# ------------------------------------------------------------------------------
find_package(OpenGL REQUIRED)

# Third-party ImGui OpenGL3 backend isolated in its own target so warnings stay quiet cleanly
add_library(rs_imgui_opengl3 STATIC
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_link_libraries(rs_imgui_opengl3 PUBLIC rs_imgui)

set(RS_GFX_OPENGL_PLATFORM_SOURCES)
if(APPLE)
    list(APPEND RS_GFX_OPENGL_PLATFORM_SOURCES src/gfx/backends/opengl/macos_gl_resize.mm)
else()
    list(APPEND RS_GFX_OPENGL_PLATFORM_SOURCES src/gfx/backends/opengl/gl_live_resize_stub.cpp)
endif()

add_library(rs_gfx_opengl STATIC
    src/gfx/backends/opengl/gl_resources.cpp
    src/gfx/backends/opengl/primitive_meshes.cpp
    src/gfx/backends/opengl/opengl_backend.cpp
    ${RS_GFX_OPENGL_PLATFORM_SOURCES}
)
target_link_libraries(rs_gfx_opengl PUBLIC
    rs_gfx_api
    PRIVATE
    rs_imgui_opengl3
    rs_glad
    OpenGL::GL
)
if(APPLE)
    set_source_files_properties(src/gfx/backends/opengl/macos_gl_resize.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(rs_gfx_opengl PRIVATE "-framework Cocoa")
    target_compile_definitions(rs_gfx_opengl PRIVATE GL_SILENCE_DEPRECATION)
endif()
rs_apply_warnings(rs_gfx_opengl)

# ------------------------------------------------------------------------------
# Layer 4a Backend: rs_gfx_metal (Native Apple Metal — macOS)
# ------------------------------------------------------------------------------
if(APPLE)
    add_library(rs_imgui_metal STATIC
        ${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm
    )
    target_link_libraries(rs_imgui_metal PUBLIC
        rs_imgui
        PRIVATE
        "-framework Metal"
        "-framework QuartzCore"
        "-framework Cocoa"
    )
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-w"
    )

    set(RS_METAL_VIEWPORT_SHADER_IN
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/backends/metal/metal_viewport_shaders.metal")
    set(RS_METAL_VIEWPORT_SHADER_OUT
        "${CMAKE_CURRENT_BINARY_DIR}/generated/metal_viewport_shaders_src.hpp")
    add_custom_command(
        OUTPUT "${RS_METAL_VIEWPORT_SHADER_OUT}"
        COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_FILE=${RS_METAL_VIEWPORT_SHADER_IN}"
                "-DOUTPUT_FILE=${RS_METAL_VIEWPORT_SHADER_OUT}"
                "-DSHADER_NAMESPACE=rs::gfx::metal"
                "-DSHADER_FUNC=metalViewportShaderSource"
                "-DSHADER_CHUNKS_VAR=kMetalViewportShaderChunks"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        DEPENDS "${RS_METAL_VIEWPORT_SHADER_IN}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
        COMMENT "Embedding Apple Metal viewport shaders"
        VERBATIM
    )

    add_library(rs_gfx_metal STATIC
        src/gfx/backends/metal/metal_backend.mm
        "${RS_METAL_VIEWPORT_SHADER_OUT}"
    )
    target_include_directories(rs_gfx_metal PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_source_files_properties(src/gfx/backends/metal/metal_backend.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(rs_gfx_metal PUBLIC
        rs_gfx_api
        PRIVATE
        rs_imgui_metal
        "-framework Metal"
        "-framework QuartzCore"
        "-framework Cocoa"
        "-framework Foundation"
    )
    rs_apply_warnings(rs_gfx_metal)
endif()

# ------------------------------------------------------------------------------
# Layer 4a Factory: rs_gfx_factory (Wires compiled concrete viewport backends)
# ------------------------------------------------------------------------------
add_library(rs_gfx_factory STATIC
    src/gfx/factory.cpp
)
target_link_libraries(rs_gfx_factory PUBLIC
    rs_gfx_api
    PRIVATE
    rs_gfx_opengl
)
if(APPLE)
    target_link_libraries(rs_gfx_factory PRIVATE rs_gfx_metal)
    target_compile_definitions(rs_gfx_factory PRIVATE RS_HAS_METAL_VIEWPORT=1)
endif()
rs_apply_warnings(rs_gfx_factory)

# ------------------------------------------------------------------------------
# Layer 5: rs_editor (depends ONLY on scene, io, render_api, gfx_api, imgui, imguizmo)
# ------------------------------------------------------------------------------
set(RS_EDITOR_PLATFORM_SOURCES)
if(APPLE)
    list(APPEND RS_EDITOR_PLATFORM_SOURCES src/editor/platform/macos_menu.mm)
else()
    list(APPEND RS_EDITOR_PLATFORM_SOURCES src/editor/platform/native_menu_stub.cpp)
endif()

add_library(rs_editor STATIC
    src/editor/file_dialogs.cpp
    src/editor/transform_gizmo.cpp
    src/editor/quad_viewport.cpp
    src/editor/hierarchy_panel.cpp
    src/editor/inspector_panel.cpp
    src/editor/whitted_settings_ui.cpp
    src/editor/pathtracer_settings_ui.cpp
    src/editor/render_panel.cpp
    src/editor/viewport_preview.cpp
    src/editor/editor_lua.cpp
    src/editor/editor_app.cpp
    ${RS_EDITOR_PLATFORM_SOURCES}
)
if(APPLE)
    set_source_files_properties(src/editor/platform/macos_menu.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(rs_editor PRIVATE "-framework Cocoa")
endif()
target_link_libraries(rs_editor PUBLIC
    rs_scene
    rs_io
    rs_render_api
    rs_gfx_api
    rs_script
)
rs_apply_warnings(rs_editor)

# ------------------------------------------------------------------------------
# Layer 6: Executable (wires concrete viewport backend + native OS app icons)
# ------------------------------------------------------------------------------
if(APPLE)
    set(RS_MACOS_ICON "${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/RaySplitter.icns")
    set_source_files_properties(${RS_MACOS_ICON} PROPERTIES
        MACOSX_PACKAGE_LOCATION "Resources"
    )
    add_executable(raysplitter MACOSX_BUNDLE
        src/app/main.cpp
        ${RS_MACOS_ICON}
    )
    set_target_properties(raysplitter PROPERTIES
        OUTPUT_NAME "RaySplitter"
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Info.plist.in"
        MACOSX_BUNDLE_BUNDLE_NAME "RaySplitter"
        MACOSX_BUNDLE_GUI_IDENTIFIER "com.tinybit.raysplitter"
        MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
        MACOSX_BUNDLE_ICON_FILE "RaySplitter.icns"
    )
elseif(WIN32)
    set(RS_WINDOWS_ICON_PATH "${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/RaySplitter.ico")
    set(RS_WINDOWS_RC "${CMAKE_CURRENT_BINARY_DIR}/raysplitter.rc")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/raysplitter.rc.in"
        "${RS_WINDOWS_RC}"
        @ONLY
    )
    add_executable(raysplitter
        src/app/main.cpp
        ${RS_WINDOWS_RC}
    )
else()
    add_executable(raysplitter
        src/app/main.cpp
    )
endif()

target_link_libraries(raysplitter PRIVATE
    rs_editor
    rs_gfx_factory
    rs_render_whitted
)
if(WIN32)
    target_link_libraries(raysplitter PRIVATE shell32)
endif()
rs_apply_warnings(raysplitter)

# ------------------------------------------------------------------------------
# Layer 6b: Headless CLI Renderer (zero SDL, ImGui, or GPU dependency)
# ------------------------------------------------------------------------------
add_executable(raysplitter-cli
    src/cli/main.cpp
)
target_link_libraries(raysplitter-cli PRIVATE
    rs_script
)
rs_apply_warnings(raysplitter-cli)

# ------------------------------------------------------------------------------
# Headless Unit Tests (zero SDL, ImGui, or GPU dependency)
# ------------------------------------------------------------------------------
if(RS_BUILD_TESTS)
    enable_testing()
    add_executable(rs_tests
        tests/test_math.cpp
        tests/test_bvh.cpp
        tests/test_camera.cpp
        tests/test_primitives.cpp
        tests/test_triangle_mesh.cpp
        tests/test_picking.cpp
        tests/test_undo_stack.cpp
        tests/test_scene_json.cpp
        tests/test_scene_archive.cpp
        tests/test_image_io.cpp
        tests/test_mesh_import.cpp
        tests/test_recent_files.cpp
        tests/test_whitted_render.cpp
        tests/test_pathtracer.cpp
        tests/test_viewport_draw_list.cpp
        tests/test_viewport_math.cpp
        tests/test_lua_script.cpp
    )
    target_link_libraries(rs_tests PRIVATE
        rs_script
        rs_gfx_common
        rs_cgltf
        rs_miniz
        Catch2::Catch2WithMain
    )
    rs_apply_warnings(rs_tests)

    include(CTest)
    include(Catch)
    catch_discover_tests(rs_tests)
endif()
