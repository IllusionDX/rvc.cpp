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

struct FcpeConfig {
  int sample_rate = 16000;
  int n_fft = 1024;
  int win_size = 1024;
  int hop_length = 160;  // 10 ms -> 100 Hz
  int n_mels = 128;
  int hidden_dims = 512;
  int n_layers = 6;
  int out_dims = 360;
  float fmin = 0.0f;
  float fmax = 8000.0f;
  float clip_val = 1e-5f;
};

// FCPE (CNChTu, arXiv 2509.15140). The shipped checkpoint (fcpe_c_v001.pt) is a
// CFNaiveMelPE with conv_only=True: a 2x Conv1d input stack (GroupNorm+LeakyReLU),
// six Conformer convolution modules (LayerNorm -> GLU gated depthwise conv -> SiLU ->
// pointwise), final LayerNorm, and a weight-normed Linear head to 360 cent bins.
// The mel front end matches torchfcpe's Wav2Mel (uncentered STFT, 432-sample reflect
// pad, 128 Slaney mels 0-8000 Hz, log clamp 1e-5) and is implemented here, not taken
// from the ONNX export whose graph embeds its own front end.
class FcpeModel {
 public:
  bool Load(const std::string& checkpoint_path, const FcpeConfig& cfg = FcpeConfig{},
            bool cast_to_f32 = true, std::string* err = nullptr);

  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.006f, std::string* err = nullptr);

  bool loaded() const { return loaded_; }

 private:
  rt::Tensor* ReqParam(const std::string& key, std::string* err);
  rt::Tensor ComputeMel(const float* pcm_16k, size_t num_samples) const;
  rt::Tensor* BuildConvModule(rt::Graph& g, rt::Tensor* x, int layer, std::string* err);
  void InitMelFilterbank();

  FcpeConfig cfg_;
  io::PthCheckpoint ckpt_;
  std::vector<float> mel_basis_;
  std::vector<float> hann_win_;
  bool loaded_ = false;
};

class PitchEstimatorFcpe final : public IPitchEstimator {
 public:
  bool Load(const std::string& checkpoint_path, bool cast_to_f32 = true,
            std::string* err = nullptr) override {
    return model_.Load(checkpoint_path, FcpeConfig{}, cast_to_f32, err);
  }
  PitchMethod method() const override { return PitchMethod::Fcpe; }
  const char* name() const override { return "fcpe"; }
  bool loaded() const override { return model_.loaded(); }
  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.006f,
                  std::string* err = nullptr) override {
    return model_.EstimateF0(pcm_16k, num_samples, backend, out_f0, threshold, err);
  }
  float default_threshold() const override { return 0.006f; }

 private:
  FcpeModel model_;
};

}  // namespace rvc::models
