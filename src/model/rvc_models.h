#pragma once

#include <string>

#include "core/common.h"

namespace rvc {

// File paths for the networks of the RVC v2 pipeline.
struct ModelPaths {
  std::string content_encoder;  // ContentVec/HuBERT (.bin / .pth)
  std::string pitch_estimator;  // RMVPE (.pt)
  std::string generator;        // SynthesizerTrnMs768NSFsid (.pth)
  std::string feature_index;    // optional FAISS .index
};

class RvcModels {
 public:
  bool Load(const ModelPaths& paths);
  bool ready() const { return ready_; }

 private:
  bool ready_ = false;
};

}  // namespace rvc
