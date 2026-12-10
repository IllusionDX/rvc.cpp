#pragma once

#include <cmath>

#include "core/common.h"

namespace rvc {

// Deterministic harmonic excitation used by the NSF source module.
// Mirrors the SineGen component: a phase-continuous sine at the frame f0.
class SineGenerator {
 public:
  explicit SineGenerator(int sample_rate) : sample_rate_(sample_rate) {}

  void Reset() { phase_ = 0.0; }

  // Writes `n` samples of a sine at `f0_hz` into `out` (unvoiced -> silence).
  void Process(f32 f0_hz, f32* out, int n) {
    if (f0_hz < 1e-3f) {
      for (int i = 0; i < n; ++i) out[i] = 0.0f;
      return;
    }
    const double inc = 2.0 * cfg::kPiD * f0_hz / sample_rate_;
    for (int i = 0; i < n; ++i) {
      out[i] = static_cast<f32>(std::sin(phase_));
      phase_ += inc;
      if (phase_ > 2.0 * cfg::kPiD) phase_ -= 2.0 * cfg::kPiD;
    }
  }

 private:
  int sample_rate_;
  double phase_ = 0.0;
};

}  // namespace rvc
