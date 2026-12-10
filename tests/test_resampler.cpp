#include <cassert>
#include <cmath>
#include <cstdio>

#include "core/resampler.h"

int main() {
  using namespace rvc;

  constexpr int kSr = 16000;
  constexpr double kFreq = 440.0;
  Audio in;
  in.sample_rate = kSr;
  in.samples.resize(kSr);
  for (std::size_t i = 0; i < in.samples.size(); ++i) {
    in.samples[i] = static_cast<float>(std::sin(2.0 * 3.14159265358979 * kFreq * i / kSr));
  }

  Audio up = Resample(in, 40000);
  assert(std::abs(static_cast<int>(up.samples.size()) - 40000) <= 2);

  Audio back = Resample(up, kSr);
  assert(std::abs(static_cast<int>(back.samples.size()) - kSr) <= 2);

  // The tone survives a round trip: compare RMS of the middle section.
  double energy = 0.0;
  for (std::size_t i = 1000; i < back.samples.size() - 1000; ++i) {
    energy += back.samples[i] * back.samples[i];
  }
  const double rms = std::sqrt(energy / (back.samples.size() - 2000));
  assert(rms > 0.5);

  std::printf("test_resampler ok (rms=%.3f)\n", rms);
  return 0;
}
