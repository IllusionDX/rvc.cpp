#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "core/ring_buffer.h"

namespace rvc {

struct StreamEngineConfig {
  int32_t input_sample_rate = 48000;
  int32_t model_sample_rate = 40000;   // 32000, 40000, or 48000
  int32_t output_sample_rate = 40000;  // 0 -> same as model_sample_rate
  int32_t block_ms = 160;              // positive multiple of 20 ms
  int32_t past_context_ms = 640;       // left context in ms
  int32_t lookahead_ms = 80;           // right lookahead in ms
  int32_t crossfade_ms = 40;           // SOLA / Hann overlap-add duration
};

// Stateful streaming engine managing 16 kHz <-> model_sr alignment,
// sliding past/lookahead context, SOLA + Hann crossfade, and SPSC output ring buffer.
class StreamEngine {
 public:
  // Processes a 16 kHz mono window and produces `out_model_sr` at `model_sample_rate`.
  using ProcessFn = std::function<bool(const float* pcm_16k, size_t n_16k,
                                       std::vector<float>* out_model_sr, std::string* err)>;

  explicit StreamEngine(const StreamEngineConfig& cfg);

  bool Push(const float* input_pcm, size_t input_frames, const ProcessFn& process_fn,
            std::string* err = nullptr);

  size_t Available() const { return out_ring_.available(); }
  size_t Pop(float* out_pcm, size_t max_frames) { return out_ring_.read(out_pcm, max_frames); }
  void Reset();

  const StreamEngineConfig& config() const { return cfg_; }
  size_t block_samples_16k() const { return block_16k_; }
  size_t block_samples_model() const { return block_model_; }

 private:
  struct StatefulResampler {
    int32_t src_sr = 16000;
    int32_t dst_sr = 16000;
    double phase = 0.0;
    float last_sample = 0.0f;
    bool has_last = false;

    void Reset() {
      phase = 0.0;
      last_sample = 0.0f;
      has_last = false;
    }

    void Process(const float* in, size_t n, std::vector<float>* out);
  };

  size_t FindSolaOffset(const float* prev_tail, const float* cand, size_t xfade,
                        size_t max_search) const;

  StreamEngineConfig cfg_;
  size_t block_16k_ = 0;
  size_t past_16k_ = 0;
  size_t lookahead_16k_ = 0;
  size_t hubert_pad_16k_ = 80;  // Ensures exact N_50 frames for HuBERT 400-sample RF
  size_t block_model_ = 0;
  size_t past_model_ = 0;
  size_t xfade_model_ = 0;
  size_t sola_search_model_ = 0;

  StatefulResampler in_resampler_;
  StatefulResampler out_resampler_;
  std::vector<float> history_16k_;
  std::deque<float> in_queue_16k_;
  std::vector<float> prev_tail_;
  bool has_prev_tail_ = false;

  RingBuffer out_ring_;
};

}  // namespace rvc
