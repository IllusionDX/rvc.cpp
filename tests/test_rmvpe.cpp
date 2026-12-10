#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "models/rmvpe.h"
#include "rt/backend.h"

using namespace rvc::models;
using namespace rvc::rt;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label, const std::string& detail = "") {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s] %s\n", label, detail.c_str());
    ++g_failures;
  }
}

// Generates a harmonic-rich voiced tone at `f0_hz` (fundamental + 5 harmonics).
std::vector<float> MakeHarmonicTone16k(size_t num_samples, double f0_hz) {
  std::vector<float> pcm(num_samples, 0.0f);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t i = 0; i < num_samples; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    double v = 0.0;
    for (int h = 1; h <= 6; ++h) {
      v += (1.0 / h) * std::sin(kTwoPi * f0_hz * h * t);
    }
    pcm[i] = static_cast<float>(0.35 * v);
  }
  return pcm;
}

}  // namespace

int main() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/rmvpe.pt";
  auto backend = CreateBackend(BackendKind::CpuRef);

  RmvpeModel model;
  std::string err;
  ExpectTrue(model.Load(path, RmvpeConfig{}, /*cast_to_f32=*/true, &err), "load_rmvpe", err);

  // 4960 samples @ 16 kHz -> 32 frames (exact multiple of 32) at 100 Hz
  for (double target_hz : {220.0, 440.0}) {
    const auto pcm = MakeHarmonicTone16k(4960, target_hz);
    std::vector<float> f0;
    ExpectTrue(model.EstimateF0(pcm.data(), pcm.size(), *backend, &f0, 0.03f, &err),
               "rmvpe_estimate_f0", err);
    ExpectTrue(f0.size() == 32, "rmvpe_frame_count");

    double sum_hz = 0.0;
    int voiced = 0;
    for (size_t i = 8; i < 24 && i < f0.size(); ++i) {
      if (f0[i] > 0.0f) {
        sum_hz += f0[i];
        ++voiced;
      }
    }
    const double avg_hz = voiced > 0 ? sum_hz / voiced : 0.0;
    std::printf("rmvpe: frames=%zu voiced_center=%d/16 avg_f0=%.2f Hz (target=%.1f Hz)\n",
                f0.size(), voiced, avg_hz, target_hz);

    ExpectTrue(voiced >= 12, "rmvpe_voiced_frames");
    ExpectTrue(std::fabs(avg_hz - target_hz) < 5.0, "rmvpe_f0_accuracy");
  }

  if (g_failures == 0) {
    std::printf("test_rmvpe: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_rmvpe: %d FAILURES\n", g_failures);
  return 1;
}
