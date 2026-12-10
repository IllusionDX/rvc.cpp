#include <cstdio>
#include <cstring>
#include <string>

#include "rvc.h"
#include "rt/backend.h"
#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"
#include "rt/backends/gpu_cuda/cuda_backend.h"

#ifdef RVC_WITH_VULKAN
#include "rt/backends/gpu_vulkan/vulkan_backend.h"
#endif

using namespace rvc::rt;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label, const std::string& detail = "") {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s] %s\n", label, detail.c_str());
    ++g_failures;
  }
}

bool IsAvailable(BackendKind kind) {
  switch (kind) {
    case BackendKind::Cuda: return CudaBackend::IsAvailable();
#ifdef RVC_WITH_VULKAN
    case BackendKind::Vulkan: return VulkanBackend::IsAvailable();
#else
    case BackendKind::Vulkan: return false;
#endif
    case BackendKind::CpuAvx2: return CpuAvx2Backend::IsAvailable();
    case BackendKind::CpuNeon: return CpuNeonBackend::IsAvailable();
    case BackendKind::CpuRef: return true;
    default: return false;
  }
}

const char* ExpectedName(BackendKind kind) {
  switch (kind) {
    case BackendKind::CpuRef: return "cpu_ref";
    case BackendKind::CpuAvx2: return "cpu_avx2";
    case BackendKind::CpuNeon: return "cpu_neon";
    case BackendKind::Vulkan: return "vulkan";
    case BackendKind::Cuda: return "cuda";
    default: return "";
  }
}

rvc_backend_kind_t ToCBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::CpuRef: return RVC_BACKEND_CPU_REF;
    case BackendKind::CpuAvx2: return RVC_BACKEND_CPU_AVX2;
    case BackendKind::CpuNeon: return RVC_BACKEND_CPU_NEON;
    case BackendKind::Vulkan: return RVC_BACKEND_VULKAN;
    case BackendKind::DirectML: return RVC_BACKEND_DIRECTML;
    case BackendKind::Metal: return RVC_BACKEND_METAL;
    case BackendKind::Cuda: return RVC_BACKEND_CUDA;
    case BackendKind::Auto: return RVC_BACKEND_AUTO;
  }
  return RVC_BACKEND_AUTO;
}

void CheckExplicit(BackendKind kind) {
  const char* label = BackendKindName(kind);
  const bool available = IsAvailable(kind);
  std::string err;
  std::string reasons;
  auto backend = CreateBackend(kind, &err, &reasons);
  if (available) {
    ExpectTrue(backend != nullptr, label, "available backend returned null");
    if (backend) {
      ExpectTrue(backend->kind() == kind, label, "explicit backend was substituted");
      ExpectTrue(std::strcmp(backend->name(), ExpectedName(kind)) == 0, label,
                 "active backend name mismatch");
    }
    ExpectTrue(err.empty(), label, "available backend left an error: " + err);
  } else {
    ExpectTrue(backend == nullptr, label,
               "unavailable explicit backend must fail, not fall back");
    ExpectTrue(!err.empty(), label, "failed explicit backend left no reason");
    // The factory writes the same probe reason to both slots for an unavailable explicit kind.
    ExpectTrue(reasons == err, label,
               "reported reason and probe reasons differ: '" + reasons + "' vs '" + err + "'");
  }
}

void CheckCAvailability(BackendKind kind) {
  char err[1024] = {};
  const int32_t ok = rvc_backend_available(ToCBackend(kind), err, sizeof(err));
  const bool available = IsAvailable(kind);
  ExpectTrue((ok != 0) == available, BackendKindName(kind),
             available ? "C probe said unavailable" : "C probe said available");
  ExpectTrue(available || err[0] != '\0', BackendKindName(kind),
             "unavailable backend has no C reason");
}

std::string CreateReason(rvc_backend_kind_t backend) {
  rvc_model_config_t cfg;
  rvc_model_config_default(&cfg);
  cfg.backend = backend;
  cfg.version = RVC_VERSION_V2;
  cfg.sample_rate = 40000;
  cfg.use_f0 = 0;
  cfg.speaker_id = 0;
  cfg.num_threads = 0;
  cfg.hubert_path = nullptr;
  cfg.rmvpe_path = nullptr;
  cfg.generator_path = nullptr;
  cfg.index_path = nullptr;
  rvc_context_t* ctx = nullptr;
  const rvc_status_t st = rvc_create(&cfg, &ctx);
  const std::string message = st == RVC_OK ? "" : rvc_last_error(nullptr);
  if (ctx) rvc_destroy(ctx);
  return std::to_string(static_cast<int>(st)) + "|" + message;
}

}  // namespace

int main() {
  // Every explicit kind: usable backends come back as themselves, unavailable ones fail with a
  // reason instead of being silently replaced. This is the regression for the shipped bug.
  CheckExplicit(BackendKind::DirectML);
  CheckExplicit(BackendKind::Metal);
  CheckExplicit(BackendKind::Vulkan);
  CheckExplicit(BackendKind::Cuda);
  CheckExplicit(BackendKind::CpuAvx2);
  CheckExplicit(BackendKind::CpuNeon);
  CheckExplicit(BackendKind::CpuRef);

  // The C surface must agree with the C++ factory, including the reason text.
  CheckCAvailability(BackendKind::DirectML);
  CheckCAvailability(BackendKind::Metal);
  CheckCAvailability(BackendKind::Vulkan);
  CheckCAvailability(BackendKind::Cuda);
  CheckCAvailability(BackendKind::CpuAvx2);
  CheckCAvailability(BackendKind::CpuNeon);
  CheckCAvailability(BackendKind::CpuRef);

  // Auto always resolves. If it reports discarded candidates, every higher-priority kind must
  // have been probed unavailable (the reference backend is last, so reasons may be present even
  // when it is legitimately selected after every accelerated candidate fails its probe).
  {
    std::string err;
    std::string reasons;
    auto auto_backend = CreateBackend(BackendKind::Auto, &err, &reasons);
    ExpectTrue(auto_backend != nullptr, "auto", "auto returned null");
    ExpectTrue(err.empty(), "auto", "auto left an error: " + err);
    if (auto_backend) {
      const BackendKind chosen = auto_backend->kind();
      ExpectTrue(IsAvailable(chosen), "auto", "auto returned an unavailable backend");
      // Every kind ahead of the chosen one in capability order must be unavailable.
      const BackendKind order[] = {BackendKind::Cuda, BackendKind::Vulkan, BackendKind::CpuAvx2,
                                   BackendKind::CpuNeon, BackendKind::CpuRef};
      for (const BackendKind k : order) {
        if (k == chosen) break;
        ExpectTrue(!IsAvailable(k), BackendKindName(k),
                   "auto skipped an available higher-priority backend");
      }
      // And the recorded discards must name exactly those unavailable predecessors.
      for (const BackendKind k : order) {
        if (k == chosen) break;
        ExpectTrue(reasons.find(BackendKindName(k)) != std::string::npos, "auto",
                   std::string("auto reason missing '") + BackendKindName(k) + "': " + reasons);
      }
    }
  }

  // A requested unavailable backend returns RVC_ERR_BACKEND and a readable reason via
  // rvc_last_error(NULL) even though rvc_create produced no context.
  {
    const rvc_backend_kind_t unavailable[] = {RVC_BACKEND_DIRECTML, RVC_BACKEND_METAL};
    for (const rvc_backend_kind_t backend : unavailable) {
      const std::string result = CreateReason(backend);
      ExpectTrue(result.rfind("-6|", 0) == 0, "c_create_backend_error",
                 "unexpected create result: " + result);
      ExpectTrue(result.find("not implemented") != std::string::npos, "c_create_backend_error",
                 "create reason missing: " + result);
    }
  }

  // A valid explicit request succeeds and reports the same kind through the C API.
  {
    const BackendKind kind = IsAvailable(BackendKind::CpuAvx2) ? BackendKind::CpuAvx2
                                                               : BackendKind::CpuRef;
    rvc_model_config_t cfg;
    rvc_model_config_default(&cfg);
    cfg.backend = ToCBackend(kind);
    cfg.version = RVC_VERSION_V2;
    cfg.sample_rate = 40000;
    cfg.use_f0 = 0;
    cfg.hubert_path = nullptr;
    cfg.rmvpe_path = nullptr;
    cfg.generator_path = nullptr;
    cfg.index_path = nullptr;
    rvc_context_t* ctx = nullptr;
    ExpectTrue(rvc_create(&cfg, &ctx) == RVC_OK, "c_create_valid", rvc_last_error(nullptr));
    if (ctx) {
      ExpectTrue(std::strcmp(rvc_active_backend_name(ctx), ExpectedName(kind)) == 0,
                 "c_active_backend", rvc_active_backend_name(ctx));
      rvc_destroy(ctx);
    }
  }

  if (g_failures == 0) {
    std::printf("test_backend_selection: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_backend_selection: %d FAILURES\n", g_failures);
  return 1;
}
