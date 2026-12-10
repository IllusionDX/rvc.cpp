#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "io/pth_loader.h"
#include "rt/backend.h"
#include "rt/graph.h"
#include "rt/tensor.h"

namespace rvc::models {

struct RmvpeConfig {
  int sample_rate = 16000;
  int n_fft = 1024;
  int hop_length = 160;   // 10 ms -> 100 Hz
  int n_mels = 128;
  float fmin = 30.0f;
  float fmax = 8000.0f;
  float bn_eps = 1e-5f;
  int n_encoder_layers = 5;
  int n_intermediate_layers = 4;
  int n_blocks_per_layer = 4;
};

// RMVPE pitch estimator (Slaney Mel spectrogram + DeepUnet + BiGRU + 360-bin cent decoder).
class RmvpeModel {
 public:
  bool Load(const std::string& checkpoint_path, const RmvpeConfig& cfg = RmvpeConfig{},
            bool cast_to_f32 = true, std::string* err = nullptr);

  // Computes log-Mel spectrogram of shape [1, 1, T, 128] (FP32) from 16 kHz mono PCM.
  rt::Tensor ComputeMel(const float* pcm_16k, size_t num_samples) const;

  // Builds the DeepUnet + BiGRU + Linear + Sigmoid graph for padded mel input [B, 1, T_pad, 128]
  // (T_pad must be a multiple of 32). Returns salience probabilities [B, T_pad, 360].
  rt::Tensor* BuildGraph(rt::Graph& g, rt::Tensor* mel_padded, std::string* err = nullptr);

  // End-to-end F0 extraction in Hz (100 Hz frame rate, 0.0f for unvoiced frames).
  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.03f,
                  std::string* err = nullptr);

  const RmvpeConfig& config() const { return cfg_; }
  bool loaded() const { return loaded_; }

 private:
  rt::Tensor* ReqParam(const std::string& key, std::string* err);
  rt::Tensor* BuildConvBlockRes(rt::Graph& g, rt::Tensor* x, const std::string& prefix,
                                std::string* err);
  void InitMelFilterbank();

  RmvpeConfig cfg_;
  io::PthCheckpoint ckpt_;
  std::vector<float> mel_basis_;  // [n_mels, n_fft/2 + 1]
  std::vector<float> hann_win_;   // [n_fft]
  bool loaded_ = false;
};

}  // namespace rvc::models
