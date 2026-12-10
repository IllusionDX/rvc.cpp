#include "dsp/f0.h"

#include <algorithm>
#include <cmath>

namespace rvc {
namespace {
f32 MelMin() { return HzToMel(cfg::kF0Min); }
f32 MelMax() { return HzToMel(cfg::kF0Max); }
}  // namespace

f32 HzToMel(f32 hz) { return 1127.0f * std::log(1.0f + hz / 700.0f); }

f32 MelToHz(f32 mel) { return 700.0f * (std::exp(mel / 1127.0f) - 1.0f); }

int HzToCoarse(f32 hz) {
  const f32 mel = HzToMel(hz);
  const f32 c = (mel - MelMin()) * (cfg::kF0Bins - 1) / (MelMax() - MelMin()) + 1.0f;
  int bin = static_cast<int>(std::lround(c));
  bin = std::max(1, std::min(cfg::kF0Bins, bin));
  return bin;
}

f32 CoarseToHz(int coarse) {
  const f32 mel = static_cast<f32>(coarse - 1) * (MelMax() - MelMin()) /
                      (cfg::kF0Bins - 1) +
                  MelMin();
  return MelToHz(mel);
}

std::vector<f32> InterpolateF0(const std::vector<f32>& f0) {
  std::vector<f32> out = f0;
  const int n = static_cast<int>(out.size());
  int i = 0;
  while (i < n) {
    if (out[i] > 0.0f) {
      ++i;
      continue;
    }
    int j = i;
    while (j < n && out[j] <= 0.0f) ++j;
    const f32 before = i > 0 ? out[i - 1] : (j < n ? out[j] : 0.0f);
    const f32 after = j < n ? out[j] : before;
    const int span = j - i + 1;
    for (int k = i; k < j; ++k) {
      const f32 t = static_cast<f32>(k - i + 1) / static_cast<f32>(span);
      out[k] = before + (after - before) * t;
    }
    i = j;
  }
  return out;
}

}  // namespace rvc
