#include "pipeline/stream_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rvc {

namespace {

constexpr double kPi = 3.14159265358979323846;

size_t NextPow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

}  // namespace

void StreamEngine::StatefulResampler::Process(const float* in, size_t n, std::vector<float>* out) {
  out->clear();
  if (n == 0) return;
  if (src_sr == dst_sr) {
    out->assign(in, in + n);
    last_sample = in[n - 1];
    has_last = true;
    return;
  }

  const double step = static_cast<double>(src_sr) / static_cast<double>(dst_sr);
  out->reserve(static_cast<size_t>(std::ceil(static_cast<double>(n) / step)) + 2);

  // Use last_sample at index -1 for seamless interpolation across chunk boundaries
  while (phase < static_cast<double>(n) - 1.0) {
    const double idx_f = phase;
    const int64_t i0 = static_cast<int64_t>(std::floor(idx_f));
    const double frac = idx_f - static_cast<double>(i0);
    const float s0 = (i0 < 0) ? (has_last ? last_sample : in[0]) : in[static_cast<size_t>(i0)];
    const float s1 = in[static_cast<size_t>(i0 + 1)];
    out->push_back(static_cast<float>(s0 + (s1 - s0) * frac));
    phase += step;
  }
  phase -= static_cast<double>(n);
  last_sample = in[n - 1];
  has_last = true;
}

StreamEngine::StreamEngine(const StreamEngineConfig& cfg)
    : cfg_(cfg), out_ring_(NextPow2(static_cast<size_t>(std::max(cfg.output_sample_rate, 48000)) * 4)) {
  if (cfg_.output_sample_rate <= 0) cfg_.output_sample_rate = cfg_.model_sample_rate;
  if (cfg_.block_ms < 20) cfg_.block_ms = 20;
  cfg_.block_ms = ((cfg_.block_ms + 19) / 20) * 20;
  cfg_.past_context_ms = ((std::max(cfg_.past_context_ms, 0) + 19) / 20) * 20;
  cfg_.lookahead_ms = ((std::max(cfg_.lookahead_ms, 0) + 19) / 20) * 20;

  const size_t block_50 = static_cast<size_t>(cfg_.block_ms / 20);
  const size_t past_50 = static_cast<size_t>(cfg_.past_context_ms / 20);
  const size_t look_50 = static_cast<size_t>(cfg_.lookahead_ms / 20);

  constexpr size_t kSp20_16k = 320;
  const size_t sp20_model = static_cast<size_t>(cfg_.model_sample_rate / 50);

  block_16k_ = block_50 * kSp20_16k;
  past_16k_ = past_50 * kSp20_16k;
  lookahead_16k_ = look_50 * kSp20_16k;

  block_model_ = block_50 * sp20_model;
  past_model_ = past_50 * sp20_model;

  const size_t req_xfade =
      static_cast<size_t>(std::max(cfg_.crossfade_ms, 0)) * cfg_.model_sample_rate / 1000;
  xfade_model_ = std::min(req_xfade, block_model_ / 2);
  sola_search_model_ = std::min<size_t>(static_cast<size_t>(cfg_.model_sample_rate) * 4 / 1000,
                                        (look_50 * sp20_model) / 2);

  in_resampler_.src_sr = cfg_.input_sample_rate;
  in_resampler_.dst_sr = 16000;
  out_resampler_.src_sr = cfg_.model_sample_rate;
  out_resampler_.dst_sr = cfg_.output_sample_rate;

  Reset();
}

void StreamEngine::Reset() {
  in_resampler_.Reset();
  out_resampler_.Reset();
  history_16k_.assign(past_16k_, 0.0f);
  in_queue_16k_.clear();
  prev_tail_.assign(xfade_model_, 0.0f);
  has_prev_tail_ = false;
  out_ring_.reset();
}

size_t StreamEngine::FindSolaOffset(const float* prev_tail, const float* cand, size_t xfade,
                                    size_t max_search) const {
  if (xfade == 0 || max_search == 0) return 0;
  size_t best_off = 0;
  double best_corr = -1e30;
  for (size_t off = 0; off <= max_search; ++off) {
    double dot = 0.0;
    double norm_c = 1e-12;
    for (size_t i = 0; i < xfade; ++i) {
      const double a = prev_tail[i];
      const double b = cand[off + i];
      dot += a * b;
      norm_c += b * b;
    }
    const double score = dot / std::sqrt(norm_c);
    if (score > best_corr) {
      best_corr = score;
      best_off = off;
    }
  }
  return best_off;
}

bool StreamEngine::Push(const float* input_pcm, size_t input_frames, const ProcessFn& process_fn,
                        std::string* err) {
  if (!input_pcm || input_frames == 0 || !process_fn) return true;

  std::vector<float> pcm_16k;
  in_resampler_.Process(input_pcm, input_frames, &pcm_16k);
  in_queue_16k_.insert(in_queue_16k_.end(), pcm_16k.begin(), pcm_16k.end());

  const size_t needed_new = block_16k_ + lookahead_16k_ + hubert_pad_16k_;
  std::vector<float> window;
  std::vector<float> synth;
  std::vector<float> out_block;
  std::vector<float> resampled_out;

  while (in_queue_16k_.size() >= needed_new) {
    // 1. Assemble [past_context | current_block | lookahead | hubert_pad]
    window.resize(past_16k_ + needed_new);
    if (past_16k_ > 0) {
      std::memcpy(window.data(), history_16k_.data(), past_16k_ * sizeof(float));
    }
    for (size_t i = 0; i < needed_new; ++i) {
      window[past_16k_ + i] = in_queue_16k_[i];
    }

    // 2. Run neural inference / processor
    synth.clear();
    if (!process_fn(window.data(), window.size(), &synth, err)) {
      return false;
    }
    if (synth.size() < past_model_ + block_model_) {
      if (err) *err = "stream processor produced fewer samples than expected";
      return false;
    }

    // 3. SOLA phase alignment + raised-cosine crossfade with previous chunk's tail
    const size_t avail_after_past = synth.size() - past_model_;
    const size_t max_search =
        (avail_after_past > block_model_ + xfade_model_)
            ? std::min(sola_search_model_, avail_after_past - block_model_ - xfade_model_)
            : 0;
    const size_t sola_off =
        (has_prev_tail_ && xfade_model_ > 0)
            ? FindSolaOffset(prev_tail_.data(), synth.data() + past_model_, xfade_model_,
                             max_search)
            : 0;

    const float* blk_ptr = synth.data() + past_model_ + sola_off;
    out_block.assign(blk_ptr, blk_ptr + block_model_);

    if (has_prev_tail_ && xfade_model_ > 0) {
      for (size_t i = 0; i < xfade_model_; ++i) {
        const float w_in =
            static_cast<float>(0.5 * (1.0 - std::cos(kPi * (i + 1) / (xfade_model_ + 1))));
        out_block[i] = prev_tail_[i] * (1.0f - w_in) + out_block[i] * w_in;
      }
    }

    // Save tail for the next block's crossfade
    if (xfade_model_ > 0) {
      const size_t tail_start = past_model_ + sola_off + block_model_;
      prev_tail_.assign(xfade_model_, 0.0f);
      if (tail_start < synth.size()) {
        const size_t copy_n = std::min(xfade_model_, synth.size() - tail_start);
        std::memcpy(prev_tail_.data(), synth.data() + tail_start, copy_n * sizeof(float));
      }
      has_prev_tail_ = true;
    }

    // 4. Resample to output_sample_rate if needed and push to output ring buffer
    out_resampler_.Process(out_block.data(), out_block.size(), &resampled_out);
    if (!resampled_out.empty()) {
      out_ring_.write(resampled_out.data(), resampled_out.size());
    }

    // 5. Slide history window forward by block_16k_
    if (past_16k_ > 0) {
      if (block_16k_ >= past_16k_) {
        for (size_t i = 0; i < past_16k_; ++i) {
          history_16k_[i] = in_queue_16k_[block_16k_ - past_16k_ + i];
        }
      } else {
        std::memmove(history_16k_.data(), history_16k_.data() + block_16k_,
                     (past_16k_ - block_16k_) * sizeof(float));
        for (size_t i = 0; i < block_16k_; ++i) {
          history_16k_[past_16k_ - block_16k_ + i] = in_queue_16k_[i];
        }
      }
    }
    in_queue_16k_.erase(in_queue_16k_.begin(),
                        in_queue_16k_.begin() + static_cast<ptrdiff_t>(block_16k_));
  }

  return true;
}

}  // namespace rvc
