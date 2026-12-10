#pragma once

#include <cstdint>
#include <string>

#include "io/pth_loader.h"
#include "rt/backend.h"
#include "rt/graph.h"
#include "rt/tensor.h"

namespace rvc::models {

struct HubertConfig {
  int hidden_size = 768;
  int num_heads = 12;
  int num_conv_layers = 7;
  int pos_conv_kernel = 128;
  int pos_conv_groups = 16;
  int output_layer = 12;       // 12 for RVC v2 (768-dim), 9 for RVC v1
  bool use_final_proj = false; // false for RVC v2, true for RVC v1 (256-dim)
  float layer_norm_eps = 1e-5f;

  static HubertConfig ForRvcV2() { return HubertConfig{}; }
  static HubertConfig ForRvcV1() {
    HubertConfig c;
    c.output_layer = 9;
    c.use_final_proj = true;
    return c;
  }
};

// ContentVec / HuBERT feature encoder built purely on the backend-agnostic rvc_rt graph.
class HubertModel {
 public:
  // Loads weights directly from a PyTorch .bin/.pth/.pt checkpoint.
  bool Load(const std::string& checkpoint_path, const HubertConfig& cfg = HubertConfig::ForRvcV2(),
            bool cast_to_f32 = true, std::string* err = nullptr);

  // Builds the forward compute graph for `audio_16k` of shape [B, 1, L] (FP32, 16 kHz)
  // and returns the output feature node of shape [B, T, D] (D=768 for v2, 256 for v1).
  rt::Tensor* BuildGraph(rt::Graph& g, rt::Tensor* audio_16k, std::string* err = nullptr);

  // Convenience helper: builds and executes the graph on `backend`, returning an owned host tensor.
  bool Forward(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
               rt::Tensor* out_features, std::string* err = nullptr);

  const HubertConfig& config() const { return cfg_; }
  bool loaded() const { return loaded_; }

 private:
  rt::Tensor* ReqParam(const std::string& key, std::string* err);

  HubertConfig cfg_;
  io::PthCheckpoint ckpt_;
  bool loaded_ = false;
};

}  // namespace rvc::models
