# Generates a C++20 header embedding a Metal shader source file in <= 16 KiB raw string chunks
# so binaries (RaySplitter.app, raysplitter-cli, rs_tests) run standalone from any working
# directory while staying strictly warning-free under -Wpedantic (-Woverlength-strings).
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

namespace rs::render::whitted_metal {

inline constexpr std::string_view kWhittedMetalShaderChunks[] = {
${CHUNKS}};

[[nodiscard]] inline std::string whittedMetalShaderSource() {
    std::string out;
    size_t total = 0;
    for (const auto chunk : kWhittedMetalShaderChunks) {
        total += chunk.size();
    }
    out.reserve(total);
    for (const auto chunk : kWhittedMetalShaderChunks) {
        out.append(chunk);
    }
    return out;
}

} // namespace rs::render::whitted_metal
")
