#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pipeline/stream_engine.h"

using namespace rvc;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label, const std::string& detail = "") {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s] %s\n", label, detail.c_str());
    ++g_failures;
  }
}

// Simulates an RVC model that resamples 16 kHz -> model_sr (e.g. 40 kHz) with exact 20ms frame ratio.
bool MockSynth40k(const float* pcm_16k, size_t n_16k, std::vector<float>* out_40k,
                  std::string* err) {
  (void)err;
  // Exact HuBERT frame formula: floor((n_16k - 400) / 320) + 1 frames @ 50 Hz -> 800 samples/frame @ 40 kHz
  if (n_16k < 400) return false;
  const size_t n_frames_50 = (n_16k - 400) / 320 + 1;
  const size_t n_out = n_frames_50 * 800;
  out_40k->resize(n_out);
  const double ratio = 16000.0 / 40000.0;
  for (size_t i = 0; i < n_out; ++i) {
    const double src_f = static_cast<double>(i) * ratio;
    const size_t i0 = std::min<size_t>(static_cast<size_t>(src_f), n_16k - 1);
    const size_t i1 = std::min<size_t>(i0 + 1, n_16k - 1);
    const double frac = src_f - static_cast<double>(i0);
    (*out_40k)[i] = static_cast<float>(pcm_16k[i0] * (1.0 - frac) + pcm_16k[i1] * frac);
  }
  return true;
}

}  // namespace

int main() {
  // 1. Test 10 seconds of continuous 48 kHz -> 16 kHz -> 40 kHz -> 48 kHz streaming
  //    in irregular 256-sample audio callback chunks (simulating miniaudio).
  StreamEngineConfig cfg;
  cfg.input_sample_rate = 48000;
  cfg.model_sample_rate = 40000;
  cfg.output_sample_rate = 48000;
  cfg.block_ms = 160;
  cfg.past_context_ms = 320;
  cfg.lookahead_ms = 80;
  cfg.crossfade_ms = 20;

  StreamEngine engine(cfg);
  const size_t total_in = 48000 * 10;  // 10 seconds @ 48 kHz
  constexpr double kTwoPi = 6.28318530717958647692;

  std::vector<float> out_all;
  out_all.reserve(total_in);
  std::vector<float> chunk(256);
  std::vector<float> pop_buf(8192);
  std::string err;

  for (size_t pos = 0; pos < total_in; pos += chunk.size()) {
    const size_t n = std::min(chunk.size(), total_in - pos);
    for (size_t i = 0; i < n; ++i) {
      const double t = static_cast<double>(pos + i) / 48000.0;
      chunk[i] = static_cast<float>(0.5 * std::sin(kTwoPi * 220.0 * t));
    }
    ExpectTrue(engine.Push(chunk.data(), n, MockSynth40k, &err), "stream_push", err);
    while (engine.Available() > 0) {
      const size_t got = engine.Pop(pop_buf.data(), pop_buf.size());
      out_all.insert(out_all.end(), pop_buf.begin(), pop_buf.begin() + static_cast<ptrdiff_t>(got));
    }
  }

  // Expected latency is ~(block + lookahead + pad) ≈ 245 ms -> ~468,000 samples out of 480,000
  std::printf("streaming: in=%zu out=%zu @ 48 kHz\n", total_in, out_all.size());
  ExpectTrue(out_all.size() >= total_in - 48000 / 2 && out_all.size() <= total_in,
             "streaming_zero_drift");

  // Check smoothness across the middle 8 seconds: no click/discontinuity spikes!
  // Max sample-to-sample derivative of 0.5*sin(2*pi*220*t) @ 48 kHz is 0.5 * 2*pi*220/48000 ≈ 0.0144
  float max_diff = 0.0f;
  for (size_t i = 48000; i + 1 < out_all.size() - 48000; ++i) {
    const float d = std::fabs(out_all[i + 1] - out_all[i]);
    if (d > max_diff) max_diff = d;
  }
  std::printf("streaming: max_sample_delta=%.5f (theoretical sine max=0.0144)\n", max_diff);
  ExpectTrue(max_diff < 0.05f, "streaming_no_clicks");

  // Verify Reset() clears state cleanly
  engine.Reset();
  ExpectTrue(engine.Available() == 0, "streaming_reset_empty");

  if (g_failures == 0) {
    std::printf("test_streaming: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_streaming: %d FAILURES\n", g_failures);
  return 1;
}
