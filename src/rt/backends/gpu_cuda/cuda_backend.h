#pragma once

#include <memory>
#include <vector>

#include "rt/backend.h"

namespace rvc::rt {

// Native NVIDIA CUDA backend loaded dynamically via CUDA Driver API + NVRTC + cuBLAS.
// Zero build-time nvcc dependency and safe runtime fallback on non-NVIDIA systems.
class CudaBackend final : public Backend {
 public:
  CudaBackend();
  ~CudaBackend() override;

  static bool IsAvailable();
  // Human-readable cause cached by the availability probe. Empty if the backend is usable.
  static const char* UnavailableError();

  BackendKind kind() const override { return BackendKind::Cuda; }
  const char* name() const override { return "cuda"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;
  bool ExecuteGraph(const std::vector<Tensor*>& topo_nodes) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::rt
