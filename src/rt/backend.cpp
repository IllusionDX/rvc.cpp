#include "rt/backend.h"

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

namespace rvc::rt {

namespace {

std::unique_ptr<Backend> CreateBestCpuBackend() {
  if (CpuAvx2Backend::IsAvailable()) {
    return std::make_unique<CpuAvx2Backend>();
  }
  if (CpuNeonBackend::IsAvailable()) {
    return std::make_unique<CpuNeonBackend>();
  }
  return std::make_unique<CpuRefBackend>();
}

}  // namespace

std::unique_ptr<Backend> CreateBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::Auto:
      return CreateBestCpuBackend();
    case BackendKind::CpuRef:
      return std::make_unique<CpuRefBackend>();
    case BackendKind::CpuAvx2:
      if (CpuAvx2Backend::IsAvailable()) {
        return std::make_unique<CpuAvx2Backend>();
      }
      return std::make_unique<CpuRefBackend>();
    case BackendKind::CpuNeon:
      if (CpuNeonBackend::IsAvailable()) {
        return std::make_unique<CpuNeonBackend>();
      }
      return std::make_unique<CpuRefBackend>();
    case BackendKind::Vulkan:
    case BackendKind::DirectML:
    case BackendKind::Metal:
    case BackendKind::Cuda:
      // GPU backends will be registered after passing numerical parity vs CpuRef.
      return CreateBestCpuBackend();
  }
  return std::make_unique<CpuRefBackend>();
}

}  // namespace rvc::rt
