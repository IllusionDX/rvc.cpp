#include <cmath>
#include <cstdio>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>

#include "model/retrieval_index.h"

int main() {
  using namespace rvc;
  if (!RetrievalAvailable()) {
    std::printf("retrieval not built; skipping\n");
    return 0;
  }

  const int dim = 16;
  const int n = 64;
  std::vector<float> data(static_cast<std::size_t>(n) * dim);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < dim; ++c) {
      data[static_cast<std::size_t>(i) * dim + c] = std::sin(0.1f * (i + 1) * (c + 1));
    }
  }

  faiss::IndexFlatL2 index(dim);
  index.add(n, data.data());
  const char* path = "test_retrieval.index";
  faiss::write_index(&index, path);

  RetrievalIndex retrieval;
  if (!retrieval.Load(path)) {
    std::printf("failed to load index\n");
    return 1;
  }

  // Querying with an indexed vector at rate 1 must return that vector.
  std::vector<float> q(data.begin(), data.begin() + dim);
  retrieval.Retrieve(q.data(), 1, dim, 1.0f, 4);
  for (int c = 0; c < dim; ++c) {
    if (std::fabs(q[c] - data[c]) > 1e-3f) {
      std::printf("rate=1 mismatch at %d\n", c);
      return 1;
    }
  }

  // Rate 0.5 blends halfway, so it still matches the query vector.
  std::vector<float> q2(data.begin(), data.begin() + dim);
  retrieval.Retrieve(q2.data(), 1, dim, 0.5f, 4);
  for (int c = 0; c < dim; ++c) {
    if (std::fabs(q2[c] - data[c]) > 1e-3f) {
      std::printf("rate=0.5 mismatch at %d\n", c);
      return 1;
    }
  }

  std::printf("test_retrieval ok\n");
  return 0;
}
