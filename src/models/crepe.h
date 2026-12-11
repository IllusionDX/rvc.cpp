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

struct CrepeConfig {
  int sample_rate = 16000;
  int window_size = 1024;
  int hop_length = 160;  // 10 ms -> 100 Hz
  int n_bins = 360;
  float cents_per_bin = 20.0f;
  float fmin = 50.0f;    // torchcrepe.postprocess defaults
  float fmax = 2006.0f;  // MAX_FMAX
  // Replicate torchcrepe's dithered cent table (drawn once per estimator instance, like
  // the cached weights in weighted_argmax). The centroid uses the probabilities as-is:
  // torchcrepe's weighted_argmax applies a second sigmoid over already-sigmoided probs,
  // which is a bug there and is deliberately not reproduced here.
  bool dither_decode = true;
  float eps = 0.0010000000474974513f;  // BatchNorm eps from the MMdnn conversion
};

// CREPE tiny/full (.pth from torchcrepe). Trained per 1024-sample frame at 16 kHz;
// the network is a 6-layer Conv2D(512/64,1) stack with BatchNorm + ReLU + maxpool(2,1),
// ending in a 360-bin sigmoid classifier.
class CrepeModel {
 public:
  CrepeModel() = default;
  explicit CrepeModel(PitchMethod method) : method_(method) {}

  bool Load(const std::string& checkpoint_path, const CrepeConfig& cfg = CrepeConfig{},
            bool cast_to_f32 = true, std::string* err = nullptr);

  // Per-frame salience [n_frames, 360] for padded, unfurled frames input.
  // Frames are built here (1024-sample windows, hop 160, zero pad 512 each side,
  // mean-centered and std-scaled exactly as torchcrepe.preprocess).
  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.21f, std::string* err = nullptr);

  bool loaded() const { return loaded_; }

 private:
  rt::Tensor* ReqParam(const std::string& key, std::string* err);
  rt::Tensor* BuildLayer(rt::Graph& g, rt::Tensor* x, int layer, const std::vector<int32_t>& pad,
                         std::string* err);

  PitchMethod method_ = PitchMethod::CrepeTiny;
  CrepeConfig cfg_;
  io::PthCheckpoint ckpt_;
  bool loaded_ = false;
  // Dithered cent table for the centroid (built once at Load when dither_decode is set).
  std::vector<float> cent_table_;
};

class PitchEstimatorCrepe final : public IPitchEstimator {
 public:
  PitchEstimatorCrepe() = default;
  explicit PitchEstimatorCrepe(PitchMethod method) : model_(method), method_(method) {}

  bool Load(const std::string& checkpoint_path, bool cast_to_f32 = true,
            std::string* err = nullptr) override {
    return model_.Load(checkpoint_path, CrepeConfig{}, cast_to_f32, err);
  }
  PitchMethod method() const override { return method_; }
  const char* name() const override {
    return method_ == PitchMethod::CrepeFull ? "crepe-full" : "crepe-tiny";
  }
  bool loaded() const override { return model_.loaded(); }
  bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                  std::vector<float>* out_f0, float threshold = 0.21f,
                  std::string* err = nullptr) override {
    return model_.EstimateF0(pcm_16k, num_samples, backend, out_f0, threshold, err);
  }
  float default_threshold() const override { return 0.21f; }

 private:
  CrepeModel model_;
  PitchMethod method_ = PitchMethod::CrepeTiny;
};

}  // namespace rvc::models
