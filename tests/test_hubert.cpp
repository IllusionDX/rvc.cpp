#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "models/hubert.h"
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

std::vector<float> MakeTestTone16k(size_t num_samples) {
  std::vector<float> pcm(num_samples);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t i = 0; i < num_samples; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    pcm[i] = static_cast<float>(0.5 * std::sin(kTwoPi * 440.0 * t));
  }
  return pcm;
}

void CheckFeatureStats(const Tensor& feat, int64_t expected_t, int64_t expected_d,
                       const char* tag) {
  ExpectTrue(feat.ndim == 3, tag, "ndim != 3");
  ExpectTrue(feat.shape[0] == 1 && feat.shape[1] == expected_t && feat.shape[2] == expected_d, tag,
             "unexpected output shape");

  double sum = 0.0;
  double sum_sq = 0.0;
  bool all_finite = true;
  const int64_t n = feat.numel();
  const float* p = feat.data_as<float>();
  for (int64_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) {
      all_finite = false;
      break;
    }
    sum += p[i];
    sum_sq += static_cast<double>(p[i]) * p[i];
  }
  ExpectTrue(all_finite, tag, "non-finite values in output");
  const double mean = sum / static_cast<double>(n);
  const double var = sum_sq / static_cast<double>(n) - mean * mean;
  std::printf("%s: shape=[%lld, %lld, %lld] mean=%.5f std=%.5f first4=[%.4f, %.4f, %.4f, %.4f]\n",
              tag, static_cast<long long>(feat.shape[0]), static_cast<long long>(feat.shape[1]),
              static_cast<long long>(feat.shape[2]), mean, std::sqrt(std::max(var, 0.0)), p[0],
              p[1], p[2], p[3]);
  ExpectTrue(var > 1e-4, tag, "output variance unexpectedly near zero");
}

}  // namespace

int main() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/hubert_base/pytorch_model.bin";
  auto backend = CreateBackend(BackendKind::CpuRef);
  const auto pcm = MakeTestTone16k(3200);  // 0.2 s @ 16 kHz -> 9 frames @ 50 Hz

  // 1. RVC v2 (12 layers, 768-dim)
  {
    HubertModel model;
    std::string err;
    ExpectTrue(model.Load(path, HubertConfig::ForRvcV2(), /*cast_to_f32=*/true, &err),
               "load_hubert_v2", err);

    Tensor feat;
    ExpectTrue(model.Forward(pcm.data(), pcm.size(), *backend, &feat, &err), "forward_hubert_v2",
               err);
    CheckFeatureStats(feat, /*expected_t=*/9, /*expected_d=*/768, "hubert_v2");
  }

  // 2. RVC v1 (9 layers + final_proj, 256-dim)
  {
    HubertModel model;
    std::string err;
    ExpectTrue(model.Load(path, HubertConfig::ForRvcV1(), /*cast_to_f32=*/true, &err),
               "load_hubert_v1", err);

    Tensor feat;
    ExpectTrue(model.Forward(pcm.data(), pcm.size(), *backend, &feat, &err), "forward_hubert_v1",
               err);
    CheckFeatureStats(feat, /*expected_t=*/9, /*expected_d=*/256, "hubert_v1");
  }

  if (g_failures == 0) {
    std::printf("test_hubert: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_hubert: %d FAILURES\n", g_failures);
  return 1;
}
