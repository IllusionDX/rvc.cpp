#include "rt/backend.h"

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"
#include "rt/backends/gpu_cuda/cuda_backend.h"

#ifdef RVC_WITH_VULKAN
#include "rt/backends/gpu_vulkan/vulkan_backend.h"
#endif

namespace rvc::rt {

const char* BackendKindName(BackendKind kind) {
  switch (kind) {
    case BackendKind::Auto: return "auto";
    case BackendKind::CpuRef: return "cpu_ref";
    case BackendKind::CpuAvx2: return "cpu_avx2";
    case BackendKind::CpuNeon: return "cpu_neon";
    case BackendKind::Vulkan: return "vulkan";
    case BackendKind::DirectML: return "directml";
    case BackendKind::Metal: return "metal";
    case BackendKind::Cuda: return "cuda";
  }
  return "unknown";
}

namespace {

struct Candidate {
  BackendKind kind;
  bool available;
  std::string reason;
};

Candidate ProbeCandidate(BackendKind kind) {
  Candidate c{kind, false, ""};
  switch (kind) {
    case BackendKind::CpuRef:
      c.available = true;
      break;
    case BackendKind::CpuAvx2:
      c.available = CpuAvx2Backend::IsAvailable();
      if (!c.available) c.reason = "binary built without AVX2+FMA intrinsics for this ABI";
      break;
    case BackendKind::CpuNeon:
      c.available = CpuNeonBackend::IsAvailable();
      if (!c.available) c.reason = "binary built without NEON intrinsics for this ABI";
      break;
    case BackendKind::Cuda:
      c.available = CudaBackend::IsAvailable();
      if (!c.available) c.reason = CudaBackend::UnavailableError();
      break;
    case BackendKind::Vulkan:
#ifdef RVC_WITH_VULKAN
      c.available = VulkanBackend::IsAvailable();
      if (!c.available) c.reason = VulkanBackend::UnavailableError();
#else
      c.reason = "binary built without Vulkan support (-DRVC_WITH_VULKAN=OFF)";
#endif
      break;
    case BackendKind::DirectML:
    case BackendKind::Metal:
    case BackendKind::Auto:
      c.reason = "backend is not implemented yet";
      break;
  }
  return c;
}

std::unique_ptr<Backend> ConstructBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::CpuRef: return std::make_unique<CpuRefBackend>();
    case BackendKind::CpuAvx2: return std::make_unique<CpuAvx2Backend>();
    case BackendKind::CpuNeon: return std::make_unique<CpuNeonBackend>();
    case BackendKind::Cuda: return std::make_unique<CudaBackend>();
#ifdef RVC_WITH_VULKAN
    case BackendKind::Vulkan: return std::make_unique<VulkanBackend>();
#endif
    default: break;
  }
  return nullptr;
}

}  // namespace

std::unique_ptr<Backend> CreateBackend(BackendKind kind, std::string* err, std::string* reasons) {
  if (err) err->clear();
  if (reasons) reasons->clear();

  // An explicit kind must be the one requested or a hard error carrying its probe reason.
  if (kind != BackendKind::Auto) {
    const Candidate c = ProbeCandidate(kind);
    if (!c.available) {
      const std::string reason = c.reason.empty() ? "backend is not available" : c.reason;
      if (err) *err = reason;
      if (reasons) *reasons = reason;
      return nullptr;
    }
    return ConstructBackend(kind);
  }

  // Auto: fall back in capability order, recording why each candidate was discarded.
  constexpr BackendKind kOrder[] = {BackendKind::Cuda, BackendKind::Vulkan, BackendKind::CpuAvx2,
                                    BackendKind::CpuNeon, BackendKind::CpuRef};
  std::string discarded;
  for (BackendKind k : kOrder) {
    const Candidate c = ProbeCandidate(k);
    if (!c.available) {
      if (!discarded.empty()) discarded += "; ";
      discarded += BackendKindName(k);
      discarded += ": ";
      discarded += c.reason.empty() ? "backend is not available" : c.reason;
      continue;
    }
    if (reasons) *reasons = discarded;
    if (err) err->clear();
    return ConstructBackend(k);
  }
  if (err) *err = discarded;
  return nullptr;
}

}  // namespace rvc::rt
