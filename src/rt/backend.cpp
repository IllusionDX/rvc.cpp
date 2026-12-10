#include "rt/backend.h"

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"
#include "rt/backends/gpu_cuda/cuda_backend.h"

#ifdef RVC_WITH_VULKAN
#include "rt/backends/gpu_vulkan/vulkan_backend.h"
#endif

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

std::unique_ptr<Backend> CreateBestBackend() {
  if (CudaBackend::IsAvailable()) {
    return std::make_unique<CudaBackend>();
  }
#ifdef RVC_WITH_VULKAN
  if (VulkanBackend::IsAvailable()) {
    return std::make_unique<VulkanBackend>();
  }
#endif
  return CreateBestCpuBackend();
}

}  // namespace

std::unique_ptr<Backend> CreateBackend(BackendKind kind) {
  switch (kind) {
    case BackendKind::Auto:
      return CreateBestBackend();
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
    case BackendKind::Cuda:
      if (CudaBackend::IsAvailable()) {
        return std::make_unique<CudaBackend>();
      }
      return CreateBestCpuBackend();
    case BackendKind::Vulkan:
#ifdef RVC_WITH_VULKAN
      if (VulkanBackend::IsAvailable()) {
        return std::make_unique<VulkanBackend>();
      }
#endif
      return CreateBestCpuBackend();
    case BackendKind::DirectML:
    case BackendKind::Metal:
      return CreateBestBackend();
  }
  return std::make_unique<CpuRefBackend>();
}

}  // namespace rvc::rt
