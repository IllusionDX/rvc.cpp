#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "rvc.h"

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
  const std::string assets = RVC_ASSETS_DIR;
  const std::string hubert = assets + "/hubert_base/pytorch_model.bin";
  const std::string rmvpe = assets + "/rmvpe.pt";
  const std::string gen = assets + "/pretrained_v2/f0G40k.pth";

  rvc_model_config_t cfg;
  rvc_model_config_default(&cfg);
  cfg.version = RVC_VERSION_V2;
  cfg.sample_rate = 40000;
  cfg.use_f0 = 1;
  cfg.hubert_path = hubert.c_str();
  cfg.rmvpe_path = rmvpe.c_str();
  cfg.generator_path = gen.c_str();

  rvc_context_t* ctx = nullptr;
  rvc_status_t st = rvc_create(&cfg, &ctx);
  ExpectTrue(st == RVC_OK && ctx != nullptr, "rvc_create", rvc_status_string(st));
  if (!ctx) return 1;

  // 0.16 s @ 16 kHz (2560 samples) harmonic voiced tone at 220 Hz
  std::vector<float> pcm(2560, 0.0f);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t i = 0; i < pcm.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    double v = 0.0;
    for (int h = 1; h <= 5; ++h) v += (1.0 / h) * std::sin(kTwoPi * 220.0 * h * t);
    pcm[i] = static_cast<float>(0.35 * v);
  }

  rvc_infer_params_t params;
  rvc_infer_params_default(&params);
  params.noise_scale = 0.0f;
  params.filter_radius = 0.0f;

  float* out_pcm = nullptr;
  size_t out_frames = 0;
  int32_t out_sr = 0;
  st = rvc_convert_buffer(ctx, pcm.data(), pcm.size(), 16000, &params, &out_pcm, &out_frames,
                          &out_sr);
  ExpectTrue(st == RVC_OK, "rvc_convert_buffer", rvc_last_error(ctx));
  ExpectTrue(out_sr == 40000, "out_sample_rate");
  ExpectTrue(out_frames > 4000 && out_pcm != nullptr, "out_frames");

  double sum_sq = 0.0;
  float peak = 0.0f;
  bool finite = true;
  for (size_t i = 0; i < out_frames; ++i) {
    if (!std::isfinite(out_pcm[i])) {
      finite = false;
      break;
    }
    sum_sq += static_cast<double>(out_pcm[i]) * out_pcm[i];
    peak = std::max(peak, std::fabs(out_pcm[i]));
  }
  const double rms = std::sqrt(sum_sq / std::max<size_t>(out_frames, 1));
  std::printf("offline_pipeline: out_frames=%zu @ %d Hz rms=%.5f peak=%.5f\n",
              out_frames, out_sr, rms, peak);

  ExpectTrue(finite, "out_finite");
  ExpectTrue(rms > 1e-4, "out_non_silent");

  rvc_free_buffer(out_pcm);
  rvc_destroy(ctx);

  if (g_failures == 0) {
    std::printf("test_offline_pipeline: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_offline_pipeline: %d FAILURES\n", g_failures);
  return 1;
}
