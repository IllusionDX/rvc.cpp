#include "model/retrieval_index.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <vector>

#include "core/log.h"

#ifdef RVC_WITH_FAISS
#include <faiss/Index.h>
#include <faiss/index_io.h>
#endif

namespace rvc {

bool RetrievalAvailable() {
#ifdef RVC_WITH_FAISS
  return true;
#else
  return false;
#endif
}

struct RetrievalIndex::Impl {
#ifdef RVC_WITH_FAISS
  std::unique_ptr<faiss::Index> index;
  std::vector<f32> stored;  // all indexed vectors, reconstructed in id order
  int dim = 0;
  int count = 0;
#endif
};

RetrievalIndex::RetrievalIndex() : impl_(new Impl()) {}
RetrievalIndex::~RetrievalIndex() = default;

bool RetrievalIndex::Load(const std::string& index_path) {
#ifdef RVC_WITH_FAISS
  if (index_path.empty()) return false;
  try {
    impl_->index.reset(faiss::read_index(index_path.c_str()));
  } catch (const std::exception& e) {
    RVC_ERROR("failed to read faiss index %s: %s", index_path.c_str(), e.what());
    return false;
  }
  if (!impl_->index) {
    RVC_ERROR("null faiss index: %s", index_path.c_str());
    return false;
  }
  impl_->dim = impl_->index->d;
  impl_->count = static_cast<int>(impl_->index->ntotal);
  impl_->stored.resize(static_cast<std::size_t>(impl_->count) * impl_->dim);
  impl_->index->reconstruct_n(0, impl_->count, impl_->stored.data());
  RVC_INFO("loaded faiss index: %d vectors, dim %d", impl_->count, impl_->dim);
  return true;
#else
  (void)index_path;
  RVC_WARN("retrieval requested but FAISS is not compiled in");
  return false;
#endif
}

bool RetrievalIndex::loaded() const {
#ifdef RVC_WITH_FAISS
  return impl_ && impl_->index && impl_->count > 0;
#else
  return false;
#endif
}

void RetrievalIndex::Retrieve(f32* features, int frames, int dim, f32 index_rate, int k) const {
#ifdef RVC_WITH_FAISS
  if (!loaded() || index_rate <= 0.0f || frames <= 0) return;
  if (dim != impl_->dim) {
    RVC_ERROR("retrieval dim mismatch: features %d vs index %d", dim, impl_->dim);
    return;
  }

  const int kk = std::min(k, impl_->count);
  std::vector<f32> distances(static_cast<std::size_t>(frames) * kk);
  std::vector<faiss::idx_t> labels(static_cast<std::size_t>(frames) * kk);
  impl_->index->search(frames, features, kk, distances.data(), labels.data());

  std::vector<f32> retrieved(static_cast<std::size_t>(frames) * dim, 0.0f);
  for (int f = 0; f < frames; ++f) {
    const f32* drow = distances.data() + static_cast<std::size_t>(f) * kk;
    const faiss::idx_t* lrow = labels.data() + static_cast<std::size_t>(f) * kk;

    // weights = (1 / score)^2, normalised; mirrors RVC's numpy implementation.
    std::vector<double> weights(kk, 0.0);
    double wsum = 0.0;
    for (int j = 0; j < kk; ++j) {
      if (lrow[j] < 0) continue;
      const double score = std::max(static_cast<double>(drow[j]), 1e-9);
      weights[j] = 1.0 / (score * score);
      wsum += weights[j];
    }
    if (wsum <= 0.0) continue;

    f32* out = retrieved.data() + static_cast<std::size_t>(f) * dim;
    for (int j = 0; j < kk; ++j) {
      if (lrow[j] < 0) continue;
      const f32* vec = impl_->stored.data() + static_cast<std::size_t>(lrow[j]) * dim;
      const f32 w = static_cast<f32>(weights[j] / wsum);
      for (int c = 0; c < dim; ++c) out[c] += w * vec[c];
    }

    f32* feat = features + static_cast<std::size_t>(f) * dim;
    for (int c = 0; c < dim; ++c) {
      feat[c] = index_rate * out[c] + (1.0f - index_rate) * feat[c];
    }
  }
#else
  (void)features;
  (void)frames;
  (void)dim;
  (void)index_rate;
  (void)k;
#endif
}

}  // namespace rvc
