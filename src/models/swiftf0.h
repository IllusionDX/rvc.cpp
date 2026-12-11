#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "io/pth_loader.h"
#include "models/pitch.h"
#include "rt/backend.h"
#include "rt/graph.h"
#include "rt/tensor.h"

namespace rvc::models {

// SwiftF0 (Nieradzik 2025, arXiv:2508.18440), native port of the official 95.8k-param
// ONNX graph. The ONNX graph's front end is three fixed STFT stages; each is two
// interleaved DFTs (even/odd samples, "real FFT" by splitting) synthesized from
// cos/sin index arithmetic, and each stage's magnitude goes through a sparse mel
// projection stored as a scatter table. Those tables and the Hann-like windows are
// data, not code: they live in this checkpoint in the same .pth the CNN weights use.
//
// Checkpoint (.pth, produced by tools/convert/swiftf0_onnx_to_pth.py):
//   conv weights/biases under their ONNX names (v353, v354, ...),
//   hann1 [1024], hann2 [2048], hann3 [512], mel1_idx/mel1_val, mel2_idx/mel2_val,
//   mel3_idx/mel3_val, bins [95] (log-frequency grid), logbins [95].
//
// Output cadence is hop 256 @ 16 kHz = 62.5 Hz; EstimateF0 resamples to 100 Hz.
struct SwiftF0Config {
  int sample_rate = 16000;
  int hop = 256;
  int n_bins = 95;
  float fmin_default = 50.0f;
  float fmax_default = 1100.0f;
};

class SwiftF0Model {
 public:
  bool Load(const std::string& checkpoint_path, const SwiftF0Config& cfg = SwiftF0Config{},
            bool cast_to_f32 = true, std::string* err = nullptr);

  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.887f, std::string* err = nullptr);

  bool loaded() const { return loaded_; }

 private:
  // One STFT stage: windowed rFFT magnitude projected onto the 128-bin sparse mel table.
  // Returns log-mel [1, 128, T] (eps 1e-8 inside the log, as the graph does).
  rt::Tensor StageLogMel(const float* pcm, size_t n, int n_split, int sub_len, int hop,
                         const std::vector<float>& hann, const std::vector<int32_t>& mel_idx,
                         const std::vector<float>& mel_val, int mel_cols) const;

  SwiftF0Config cfg_;
  io::PthCheckpoint ckpt_;
  bool loaded_ = false;
};

class PitchEstimatorSwiftF0 final : public IPitchEstimator {
 public:
  bool Load(const std::string& checkpoint_path, bool cast_to_f32 = true,
            std::string* err = nullptr) override {
    return model_.Load(checkpoint_path, SwiftF0Config{}, cast_to_f32, err);
  }
  PitchMethod method() const override { return PitchMethod::SwiftF0; }
  const char* name() const override { return "swiftf0"; }
  bool loaded() const override { return model_.loaded(); }
  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.887f,
                  std::string* err = nullptr) override {
    return model_.EstimateF0(pcm_16k, num_samples, backend, out_f0, threshold, err);
  }
  float default_threshold() const override { return 0.887f; }

 private:
  SwiftF0Model model_;
};

}  // namespace rvc::models
