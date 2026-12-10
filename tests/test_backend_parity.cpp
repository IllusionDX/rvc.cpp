#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rt/backend.h"
#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/gpu_cuda/cuda_backend.h"
#ifdef RVC_WITH_VULKAN
#include "rt/backends/gpu_vulkan/vulkan_backend.h"
#endif
#include "rt/graph.h"
#include "rt/tensor.h"

using namespace rvc::rt;

namespace {

int g_failures = 0;

Tensor MakeRand(std::initializer_list<int64_t> dims, uint64_t seed) {
  Tensor t = Tensor::CreateHost(DType::F32, dims, TensorRole::Constant);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  float* p = t.data_as<float>();
  for (int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
  return t;
}

void CheckParity(const Tensor& a, const Tensor& b, float tol, const char* label) {
  if (a.numel() != b.numel()) {
    std::fprintf(stderr, "FAIL [%s]: numel mismatch (%lld vs %lld)\n", label,
                 static_cast<long long>(a.numel()), static_cast<long long>(b.numel()));
    ++g_failures;
    return;
  }
  const float* pa = a.data_as<float>();
  const float* pb = b.data_as<float>();
  float max_err = 0.0f;
  for (int64_t i = 0; i < a.numel(); ++i) {
    const float err = std::fabs(pa[i] - pb[i]);
    if (err > max_err || std::isnan(err)) max_err = err;
  }
  std::printf("parity %-22s max_abs_err = %.2e (tol %.1e)\n", label, max_err, tol);
  if (max_err > tol || std::isnan(max_err)) {
    std::fprintf(stderr, "FAIL [%s]: max_abs_err %.2e > %.2e\n", label, max_err, tol);
    ++g_failures;
  }
}

template <typename BuildFn>
void RunOpParity(const char* label, float tol, BackendKind candidate_kind, BuildFn&& build) {
  auto ref = CreateBackend(BackendKind::CpuRef);
  auto cand = CreateBackend(candidate_kind);

  Graph g_ref, g_cand;
  Tensor* out_ref = build(g_ref);
  Tensor* out_cand = build(g_cand);
  if (!g_ref.Execute(out_ref, *ref) || !g_cand.Execute(out_cand, *cand)) {
    std::fprintf(stderr, "FAIL [%s]: execution failed\n", label);
    ++g_failures;
    return;
  }
  CheckParity(*out_ref, *out_cand, tol, label);
}

void RunBackendSuite(BackendKind kind) {
  auto cand = CreateBackend(kind);
  std::printf("Testing backend parity: %s vs cpu_ref\n", cand->name());

  {
    Tensor x = MakeRand({2, 17, 96}, 1);
    Tensor w = MakeRand({128, 96}, 2);
    Tensor b = MakeRand({128}, 3);
    RunOpParity("Linear", 1e-4f, kind, [&](Graph& g) { return g.Linear(&x, &w, &b); });
  }

  {
    Tensor a = MakeRand({1, 4, 19, 64}, 4);
    Tensor b = MakeRand({1, 4, 19, 64}, 5);
    RunOpParity("MatMul_strided", 1e-4f, kind,
                [&](Graph& g) { return g.MatMul(&a, g.Transpose(&b, 2, 3)); });
  }

  {
    Tensor x = MakeRand({1, 32, 65}, 6);
    Tensor w = MakeRand({48, 8, 7}, 7);
    Tensor b = MakeRand({48}, 8);
    RunOpParity("Conv1D_s1_dil3_g4", 1e-4f, kind,
                [&](Graph& g) { return g.Conv1D(&x, &w, &b, 1, 9, 3, 4); });
  }

  {
    Tensor x = MakeRand({1, 16, 80}, 9);
    Tensor w = MakeRand({24, 16, 10}, 10);
    Tensor b = MakeRand({24}, 11);
    RunOpParity("Conv1D_s5", 1e-4f, kind,
                [&](Graph& g) { return g.Conv1D(&x, &w, &b, 5, 0, 1, 1); });
  }

  {
    Tensor x = MakeRand({1, 32, 16}, 12);
    Tensor w = MakeRand({32, 16, 16}, 13);
    Tensor b = MakeRand({16}, 14);
    RunOpParity("ConvTranspose1D_s10", 1e-4f, kind,
                [&](Graph& g) { return g.ConvTranspose1D(&x, &w, &b, 10, 3); });
  }

  {
    Tensor x = MakeRand({1, 16, 32, 64}, 15);
    Tensor w = MakeRand({32, 16, 3, 3}, 16);
    Tensor b = MakeRand({32}, 17);
    RunOpParity("Conv2D_3x3", 1e-4f, kind,
                [&](Graph& g) { return g.Conv2D(&x, &w, &b, 1, 1, 1, 1); });
  }

  {
    Tensor x = MakeRand({1, 32, 16, 32}, 18);
    Tensor w = MakeRand({32, 16, 3, 3}, 19);
    Tensor b = MakeRand({16}, 20);
    RunOpParity("ConvTranspose2D_3x3", 1e-4f, kind,
                [&](Graph& g) { return g.ConvTranspose2D(&x, &w, &b, 2, 2, 1, 1, 1, 1); });
  }

  {
    Tensor x = MakeRand({1, 16, 16, 32}, 21);
    Tensor w = MakeRand({16}, 22);
    Tensor b = MakeRand({16}, 23);
    Tensor m = MakeRand({16}, 24);
    Tensor v = Tensor::CreateHost(DType::F32, {16}, TensorRole::Constant);
    for (int i = 0; i < 16; ++i) v.data_as<float>()[i] = 0.5f + 0.1f * i;
    RunOpParity("BatchNorm2D", 1e-5f, kind,
                [&](Graph& g) { return g.BatchNorm2D(&x, &w, &b, &m, &v, 1e-5f); });
  }

  {
    Tensor x = MakeRand({1, 12, 48}, 25);
    Tensor wih = MakeRand({96, 48}, 26), whh = MakeRand({96, 32}, 27);
    Tensor bih = MakeRand({96}, 28), bhh = MakeRand({96}, 29);
    Tensor wih_r = MakeRand({96, 48}, 30), whh_r = MakeRand({96, 32}, 31);
    Tensor bih_r = MakeRand({96}, 32), bhh_r = MakeRand({96}, 33);
    RunOpParity("BiGRU", 1e-4f, kind, [&](Graph& g) {
      return g.GRU(&x, &wih, &whh, &bih, &bhh, &wih_r, &whh_r, &bih_r, &bhh_r);
    });
  }
}

}  // namespace

int main() {
  // Skip (not run) any suite whose backend is unavailable: explicit kind construction does not
  // fall back any more, so querying an unavailable backend returns null.
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
  if (CpuNeonBackend::IsAvailable()) RunBackendSuite(BackendKind::CpuNeon);
  else std::printf("SKIP cpu_neon parity (unavailable)\n");
#else
  if (CpuAvx2Backend::IsAvailable()) RunBackendSuite(BackendKind::CpuAvx2);
  else std::printf("SKIP cpu_avx2 parity (unavailable)\n");
#endif
#ifdef RVC_WITH_VULKAN
  if (VulkanBackend::IsAvailable()) {
    RunBackendSuite(BackendKind::Vulkan);
  } else {
    std::printf("SKIP vulkan parity (unavailable)\n");
  }
#endif
  if (CudaBackend::IsAvailable()) {
    RunBackendSuite(BackendKind::Cuda);
  } else {
    std::printf("SKIP cuda parity (unavailable)\n");
  }

  if (g_failures == 0) {
    std::printf("test_backend_parity: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_backend_parity: %d FAILURES\n", g_failures);
  return 1;
}
