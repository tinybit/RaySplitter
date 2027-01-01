#pragma once

// rs_lua is compiled as C++ (see CMakeLists.txt) so Lua errors use C++ exception unwinding
// (LUAI_THROW in ldo.c) instead of C longjmp; do not wrap headers in extern "C".
#include "lauxlib.h"
#include "lua.h"
#include "lualib.h"
