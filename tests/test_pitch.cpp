#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "models/pitch.h"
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

bool FileExists(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

// Runs one estimator against 220/440 Hz tones; checks frame count (100 Hz contract) and
// that interior voiced frames land near the target pitch. Returns false = skipped (no asset).
bool CheckEstimator(PitchMethod method, const std::string& name, const std::string& path,
                    Backend& backend) {
  if (!FileExists(path)) {
    std::printf("SKIP %s pitch (no checkpoint at %s)\n", name.c_str(), path.c_str());
    return false;
  }
  std::string err;
  auto est = CreatePitchEstimator(method, path, /*cast_to_f32=*/true, &err);
  ExpectTrue(est != nullptr, (name + "_create").c_str(), err);
  if (!est) return true;
  const float thr = est->default_threshold();
  for (double target_hz : {220.0, 440.0}) {
    const auto pcm = MakeHarmonicTone16k(16000, target_hz);
    std::vector<float> f0;
    ExpectTrue(est->EstimateF0(pcm.data(), pcm.size(), backend, &f0, thr, &err),
               (name + "_estimate").c_str(), err);
    // 100 Hz contract: 1 + n/160 frames for 16000 samples -> 101.
    ExpectTrue(f0.size() == 101, (name + "_frame_count").c_str(),
               "got " + std::to_string(f0.size()));
    double sum_hz = 0.0;
    int voiced = 0;
    for (size_t i = 20; i < 80 && i < f0.size(); ++i) {
      if (f0[i] > 0.0f) {
        sum_hz += f0[i];
        ++voiced;
      }
    }
    ExpectTrue(voiced >= 30, (name + "_voiced_frames").c_str(),
               "voiced=" + std::to_string(voiced));
    if (voiced > 0) {
      const double mean_hz = sum_hz / voiced;
      const double cents = std::fabs(1200.0 * std::log2(mean_hz / target_hz));
      ExpectTrue(cents < 100.0, (name + "_pitch_accuracy").c_str(),
                 "mean=" + std::to_string(mean_hz) + " target=" + std::to_string(target_hz) +
                     " cents=" + std::to_string(cents));
    }
  }
  return true;
}

}  // namespace

int main() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  if (!backend) {
    std::printf("SKIP pitch estimators (CpuRef unavailable)\n");
    return 0;
  }
  const std::string dir = std::string(RVC_ASSETS_DIR) + "/";
  CheckEstimator(PitchMethod::SwiftF0, "swiftf0", dir + "swiftf0.pth", *backend);
  CheckEstimator(PitchMethod::Fcpe, "fcpe", dir + "fcpe.pt", *backend);
  CheckEstimator(PitchMethod::CrepeTiny, "crepe-tiny", dir + "crepe-tiny.pth", *backend);
  // CREPE full on CpuRef takes minutes per tone; run it only on explicit request.
  if (const char* full = std::getenv("RVC_TEST_CREPE_FULL"); full && full[0] == '1') {
    CheckEstimator(PitchMethod::CrepeFull, "crepe-full", dir + "crepe-full.pth", *backend);
  } else {
    std::printf("SKIP crepe-full pitch (set RVC_TEST_CREPE_FULL=1 to run; slow on CpuRef)\n");
  }

  if (g_failures) {
    std::fprintf(stderr, "test_pitch: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_pitch ok\n");
  return 0;
}
