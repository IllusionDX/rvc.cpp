#include "rt/backend.h"

#include "rt/backends/cpu_ref/cpu_ref_backend.h"

namespace rvc::rt {

std::unique_ptr<Backend> CreateBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::CpuRef:
    case BackendKind::CpuAvx2:
    case BackendKind::Vulkan:
    case BackendKind::DirectML:
    case BackendKind::Metal:
    case BackendKind::Cuda:
      // Additional backends will be registered after passing numerical parity vs CpuRef.
      return std::make_unique<CpuRefBackend>();
  }
  return std::make_unique<CpuRefBackend>();
}

}  // namespace rvc::rt
