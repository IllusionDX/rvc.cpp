#pragma once

#include <memory>
#include <vector>

#include "rt/backend.h"

namespace rvc::rt {

// Cross-platform Vulkan Compute backend (NVIDIA, AMD, Intel, Windows/Linux/Android).
// Caches persistent weights in DEVICE_LOCAL VRAM, mirrors the ActivationArena in VRAM,
// and batches consecutive GPU ops into single command-buffer submissions.
class VulkanBackend final : public Backend {
 public:
  VulkanBackend();
  ~VulkanBackend() override;

  static bool IsAvailable();
  // Human-readable cause cached by the availability probe. Empty if the backend is usable.
  static const char* UnavailableError();

  BackendKind kind() const override { return BackendKind::Vulkan; }
  const char* name() const override { return "vulkan"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;
  bool ExecuteGraph(const std::vector<Tensor*>& topo_nodes) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::rt
