# Generates a C++ raw string literal header from a Metal shader source file so binaries
# (RaySplitter.app, raysplitter-cli, rs_tests) work standalone from any working directory.
file(READ "${INPUT_FILE}" SHADER_SRC)
file(WRITE "${OUTPUT_FILE}" "#pragma once\n\nnamespace rs::render::whitted_metal {\ninline constexpr const char* kWhittedMetalShaderSource = R\"RS_METAL_SHADER(\n${SHADER_SRC}\n)RS_METAL_SHADER\";\n} // namespace rs::render::whitted_metal\n")
