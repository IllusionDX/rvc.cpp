#pragma once

#include <cmath>
#include <vector>

#include "core/common.h"

namespace rvc {

// Equal-power crossfade between two blocks, used for chunked real-time output.
inline std::vector<f32> Crossfade(const std::vector<f32>& a, const std::vector<f32>& b,
                                  int fade_len) {
  if (fade_len <= 0) {
    std::vector<f32> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
  }
  fade_len = std::min<int>(fade_len, static_cast<int>(a.size()));
  fade_len = std::min<int>(fade_len, static_cast<int>(b.size()));
  const int keep = static_cast<int>(a.size()) - fade_len;

  std::vector<f32> out;
  out.reserve(a.size() + b.size() - fade_len);
  out.insert(out.end(), a.begin(), a.begin() + keep);
  for (int i = 0; i < fade_len; ++i) {
    const f32 t = static_cast<f32>(i + 1) / static_cast<f32>(fade_len + 1);
    const f32 wa = std::cos(t * 0.5f * cfg::kPi);
    const f32 wb = std::sin(t * 0.5f * cfg::kPi);
    out.push_back(a[keep + i] * wa + b[i] * wb);
  }
  out.insert(out.end(), b.begin() + fade_len, b.end());
  return out;
}

}  // namespace rvc
