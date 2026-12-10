#include "rt/backend.h"

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

namespace rvc::rt {

std::unique_ptr<Backend> CreateBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::CpuRef:
      return std::make_unique<CpuRefBackend>();
    case BackendKind::CpuAvx2:
      if (CpuAvx2Backend::IsAvailable()) {
        return std::make_unique<CpuAvx2Backend>();
      }
      return std::make_unique<CpuRefBackend>();
    case BackendKind::Vulkan:
    case BackendKind::DirectML:
    case BackendKind::Metal:
    case BackendKind::Cuda:
      // GPU backends will be registered after passing numerical parity vs CpuRef.
      if (CpuAvx2Backend::IsAvailable()) {
        return std::make_unique<CpuAvx2Backend>();
      }
      return std::make_unique<CpuRefBackend>();
  }
  return std::make_unique<CpuRefBackend>();
}

}  // namespace rvc::rt
