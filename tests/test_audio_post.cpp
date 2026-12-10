#include <cmath>
#include <cstdio>
#include <vector>

#include "dsp/audio_post.h"

using namespace rvc::dsp;
using namespace rvc::rt;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s]\n", label);
    ++g_failures;
  }
}

void TestHighPass48Hz() {
  // 1 second @ 16 kHz: DC offset (0.5) + 440 Hz tone (0.3)
  constexpr double kTwoPi = 6.28318530717958647692;
  std::vector<float> pcm(16000);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    pcm[i] = static_cast<float>(0.5 + 0.3 * std::sin(kTwoPi * 440.0 * t));
  }
  ApplyHighPassButterworth(&pcm, 16000, 48.0);

  // Middle half should have near-zero mean (DC removed) and RMS ≈ 0.3 / sqrt(2) ≈ 0.2121
  double mean = 0.0, sum_sq = 0.0;
  for (size_t i = 4000; i < 12000; ++i) {
    mean += pcm[i];
    sum_sq += static_cast<double>(pcm[i]) * pcm[i];
  }
  mean /= 8000.0;
  const double rms = std::sqrt(sum_sq / 8000.0);
  std::printf("hpf48: mean=%.6f rms=%.5f (expected ~0.2121)\n", mean, rms);
  ExpectTrue(std::fabs(mean) < 1e-3, "hpf_removes_dc");
  ExpectTrue(std::fabs(rms - 0.2121) < 0.01, "hpf_preserves_440hz");
}

void TestRmsMatch() {
  // Input: first half silent (0), second half tone (0.4); output: constant noise (0.1)
  std::vector<float> in_16k(16000, 0.0f);
  for (size_t i = 8000; i < 16000; ++i) in_16k[i] = 0.4f;

  std::vector<float> out_32k(32000, 0.1f);
  ApplyRmsEnvelopeMatch(in_16k.data(), in_16k.size(), &out_32k, 32000, /*rms_mix_rate=*/0.25f);

  double quiet_rms = 0.0, loud_rms = 0.0;
  for (size_t i = 2000; i < 12000; ++i) quiet_rms += out_32k[i] * out_32k[i];
  for (size_t i = 20000; i < 30000; ++i) loud_rms += out_32k[i] * out_32k[i];
  quiet_rms = std::sqrt(quiet_rms / 10000.0);
  loud_rms = std::sqrt(loud_rms / 10000.0);
  std::printf("rms_match: quiet=%.6f loud=%.4f\n", quiet_rms, loud_rms);
  ExpectTrue(quiet_rms < 1e-4, "rms_suppresses_silence");
  ExpectTrue(loud_rms > 0.2, "rms_preserves_voiced");
}

void TestVoicelessProtect() {
  Tensor feats = Tensor::CreateHost(DType::F32, {1, 2, 4}, TensorRole::Activation);
  Tensor feats0 = Tensor::CreateHost(DType::F32, {1, 2, 4}, TensorRole::Activation);
  for (int d = 0; d < 4; ++d) {
    feats.WriteF32At(1.0f, 0, 0, d);   // frame 0: unvoiced
    feats0.WriteF32At(0.0f, 0, 0, d);
    feats.WriteF32At(1.0f, 0, 1, d);   // frame 1: voiced
    feats0.WriteF32At(0.0f, 0, 1, d);
  }
  std::vector<float> f0 = {0.0f, 0.0f, 220.0f, 220.0f};
  ApplyVoicelessProtect(&feats, feats0, f0, 0.33f);
  ExpectTrue(std::fabs(feats.ReadF32At(0, 0, 0) - 0.33f) < 1e-5f, "protect_blends_unvoiced");
  ExpectTrue(std::fabs(feats.ReadF32At(0, 1, 0) - 1.0f) < 1e-5f, "protect_keeps_voiced");
}

}  // namespace

int main() {
  TestHighPass48Hz();
  TestRmsMatch();
  TestVoicelessProtect();
  if (g_failures == 0) {
    std::printf("test_audio_post: ALL PASSED\n");
    return 0;
  }
  return 1;
}
