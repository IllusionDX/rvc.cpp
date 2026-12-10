#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "rt/tensor.h"

namespace rvc::io {

struct PthLoadOptions {
  // If true, fuse pairs of `<prefix>.weight_g` + `<prefix>.weight_v` into `<prefix>.weight`
  // (FP32) for inference. Leave false to preserve raw parameters for training/inspection.
  bool fuse_weight_norm = false;

  // If true, upcast F16/BF16 parameter tensors to F32 on load (useful for CPU reference).
  bool cast_float_to_f32 = false;
};

struct RvcCheckpointMeta {
  bool has_config = false;
  int32_t version = 0;       // 1 or 2 (0 = unspecified in file)
  int32_t sample_rate = 0;   // 32000, 40000, 48000 (0 = unspecified)
  int32_t use_f0 = -1;       // 0 or 1 (-1 = unspecified)
  std::vector<int64_t> config_ints;
};

class PthCheckpoint {
 public:
  bool Load(const std::string& path, const PthLoadOptions& opts = {}, std::string* err = nullptr);

  // Validates explicit user configuration (version, sample_rate, use_f0) against checkpoint
  // metadata and tensor shapes (e.g. enc_p.emb_phone.weight, dec.ups.*).
  bool ValidateRvcConfig(int32_t version, int32_t sample_rate, int32_t use_f0,
                         std::string* err = nullptr) const;

  const rt::Tensor* Find(const std::string& name) const;
  rt::Tensor* Find(const std::string& name);

  size_t tensor_count() const { return tensors_.size(); }
  const std::unordered_map<std::string, rt::Tensor>& tensors() const { return tensors_; }
  const RvcCheckpointMeta& meta() const { return meta_; }

  // Fuses all `<prefix>.weight_g` + `<prefix>.weight_v` pairs into `<prefix>.weight` (F32).
  // Returns the number of fused pairs.
  size_t FuseWeightNorm(bool remove_originals = true);

 private:
  std::unordered_map<std::string, rt::Tensor> tensors_;
  RvcCheckpointMeta meta_;
};

}  // namespace rvc::io
