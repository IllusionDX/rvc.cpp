#pragma once

#include <cstdarg>
#include <cstdio>

namespace rvc {

// Minimal leveled logger. Kept header-only to avoid extra translation units.
inline void Log(const char* level, const char* fmt, ...) {
  std::fprintf(stderr, "[%s] ", level);
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fprintf(stderr, "\n");
}

}  // namespace rvc

#define RVC_DEBUG(...) ::rvc::Log("debug", __VA_ARGS__)
#define RVC_INFO(...) ::rvc::Log("info", __VA_ARGS__)
#define RVC_WARN(...) ::rvc::Log("warn", __VA_ARGS__)
#define RVC_ERROR(...) ::rvc::Log("error", __VA_ARGS__)
