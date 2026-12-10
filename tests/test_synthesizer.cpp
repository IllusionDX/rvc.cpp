#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "models/synthesizer.h"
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

}  // namespace

int main() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/pretrained_v2/f0G40k.pth";
  auto backend = CreateBackend(BackendKind::CpuRef);

  SynthesizerModel model;
  std::string err;
  auto cfg = SynthesizerConfig::ForRvc(/*version=*/2, /*sample_rate=*/40000, /*use_f0=*/true);
  ExpectTrue(model.Load(path, cfg, /*cast_to_f32=*/true, &err), "load_synthesizer", err);

  // 4 frames @ 50 Hz -> 8 frames @ 100 Hz -> 8 * 400 = 3200 samples @ 40 kHz
  const int64_t T50 = 4;
  Tensor phone = Tensor::CreateHost(DType::F32, {1, T50, 768}, TensorRole::Constant, "phone");
  for (int64_t t = 0; t < T50; ++t) {
    for (int64_t d = 0; d < 768; ++d) {
      phone.WriteF32At(0.1f * std::sin(static_cast<float>(t * 7 + d) * 0.13f), 0, t, d);
    }
  }
  std::vector<float> f0_100hz(static_cast<size_t>(T50 * 2), 220.0f);

  std::vector<float> pcm;
  ExpectTrue(model.Synthesize(phone, &f0_100hz, /*speaker_id=*/0, /*noise_scale=*/0.0f,
                              /*rng_seed=*/42, *backend, &pcm, &err),
             "synthesize_40k", err);
  ExpectTrue(pcm.size() == 3200, "synthesizer_output_len");

  double sum_sq = 0.0;
  float peak = 0.0f;
  bool all_finite = true;
  for (float s : pcm) {
    if (!std::isfinite(s)) {
      all_finite = false;
      break;
    }
    sum_sq += static_cast<double>(s) * s;
    const float a = std::fabs(s);
    if (a > peak) peak = a;
  }
  const double rms = std::sqrt(sum_sq / std::max<size_t>(pcm.size(), 1));
  std::printf("synthesizer: samples=%zu @ %d Hz rms=%.5f peak=%.5f\n",
              pcm.size(), cfg.sample_rate, rms, peak);

  ExpectTrue(all_finite, "synthesizer_finite");
  ExpectTrue(peak <= 1.0f + 1e-6f, "synthesizer_tanh_bounds");
  ExpectTrue(rms > 1e-4, "synthesizer_non_silent");

  if (g_failures == 0) {
    std::printf("test_synthesizer: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_synthesizer: %d FAILURES\n", g_failures);
  return 1;
}
