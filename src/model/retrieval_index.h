#pragma once

#include <memory>
#include <string>

#include "core/common.h"

namespace rvc {

// True when the binary was built with FAISS retrieval support.
bool RetrievalAvailable();

// RVC feature retrieval over a FAISS index of content features.
// Query frames are blended with the weighted average of their nearest
// neighbours, then mixed with the original features using `index_rate`.
class RetrievalIndex {
 public:
  RetrievalIndex();
  ~RetrievalIndex();

  RetrievalIndex(const RetrievalIndex&) = delete;
  RetrievalIndex& operator=(const RetrievalIndex&) = delete;

  bool Load(const std::string& index_path);
  bool loaded() const;

  // Blends retrieval into `features` (row-major, frames x dim) in place.
  void Retrieve(f32* features, int frames, int dim, f32 index_rate, int k = 8) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rvc
