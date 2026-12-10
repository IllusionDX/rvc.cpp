#pragma once

#include <memory>

#include "rt/backend.h"

namespace rvc::rt {

// Cross-platform Vulkan Compute backend (NVIDIA, AMD, Intel, Windows/Linux/Android).
// Caches model weights (TensorRole::Param) in device-local VRAM and dispatches compute shaders.
class VulkanBackend final : public Backend {
 public:
  VulkanBackend();
  ~VulkanBackend() override;

  static bool IsAvailable();

  BackendKind kind() const override { return BackendKind::Vulkan; }
  const char* name() const override { return "vulkan"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::rt
