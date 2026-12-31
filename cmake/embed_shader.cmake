# Generates a C++20 header embedding a Metal shader source file in <= 16 KiB raw string chunks
# so binaries (RaySplitter.app, raysplitter-cli, rs_tests) run standalone from any working
# directory while staying strictly warning-free under -Wpedantic (-Woverlength-strings).
if(NOT DEFINED SHADER_NAMESPACE)
    set(SHADER_NAMESPACE "rs::render::whitted_metal")
endif()
if(NOT DEFINED SHADER_FUNC)
    set(SHADER_FUNC "whittedMetalShaderSource")
endif()
if(NOT DEFINED SHADER_CHUNKS_VAR)
    set(SHADER_CHUNKS_VAR "kWhittedMetalShaderChunks")
endif()

file(READ "${INPUT_FILE}" SHADER_SRC)
string(LENGTH "${SHADER_SRC}" SRC_LEN)

set(CHUNK_SIZE 16000)
set(OFFSET 0)
set(CHUNKS "")
while(OFFSET LESS SRC_LEN)
    string(SUBSTRING "${SHADER_SRC}" ${OFFSET} ${CHUNK_SIZE} PIECE)
    string(APPEND CHUNKS "    R\"RS_METAL_SHADER(${PIECE})RS_METAL_SHADER\",\n")
    math(EXPR OFFSET "${OFFSET} + ${CHUNK_SIZE}")
endwhile()

file(WRITE "${OUTPUT_FILE}"
"#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace ${SHADER_NAMESPACE} {

inline constexpr std::string_view ${SHADER_CHUNKS_VAR}[] = {
${CHUNKS}};

[[nodiscard]] inline std::string ${SHADER_FUNC}() {
    std::string out;
    size_t total = 0;
    for (const auto chunk : ${SHADER_CHUNKS_VAR}) {
        total += chunk.size();
    }
    out.reserve(total);
    for (const auto chunk : ${SHADER_CHUNKS_VAR}) {
        out.append(chunk);
    }
    return out;
}

} // namespace ${SHADER_NAMESPACE}
")
