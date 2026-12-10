#include <cassert>
#include <cmath>
#include <cstdio>

#include "dsp/f0.h"

int main() {
  using namespace rvc;

  // Coarse bins stay within range and are monotonically non-decreasing.
  int prev = HzToCoarse(cfg::kF0Min);
  assert(prev >= 1);
  for (float hz = cfg::kF0Min; hz <= cfg::kF0Max; hz += 5.0f) {
    const int bin = HzToCoarse(hz);
    assert(bin >= 1 && bin <= cfg::kF0Bins);
    assert(bin >= prev);
    prev = bin;
  }

  // Round-trip through mel should land near the original pitch.
  for (float hz : {80.0f, 220.0f, 440.0f, 880.0f}) {
    const float back = CoarseToHz(HzToCoarse(hz));
    assert(std::fabs(back - hz) < 40.0f);
  }

  // Unvoiced frames are filled by interpolation.
  std::vector<float> f0 = {0.0f, 0.0f, 200.0f, 0.0f, 0.0f, 400.0f};
  auto filled = InterpolateF0(f0);
  for (float v : filled) assert(v > 0.0f);

  std::printf("test_f0 ok\n");
  return 0;
}
