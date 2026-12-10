#pragma once

// Compatibility shims so FAISS compiles with MinGW-w64 (GCC) on Windows.
//
// FAISS v1.15.0 assumes that _WIN32 implies MSVC and unconditionally uses
// __forceinline and __pragma(...). GCC defines _WIN32 but not these, so we map
// them to their GCC equivalents. This file is force-included only for the
// FAISS target (see cmake/Dependencies.cmake); the submodule stays pristine.

#if !defined(_MSC_VER)

#ifndef __pragma
#define __pragma(x) _Pragma(#x)
#endif

#ifndef __forceinline
#define __forceinline inline __attribute__((always_inline))
#endif

#endif  // !_MSC_VER
