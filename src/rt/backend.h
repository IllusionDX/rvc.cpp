#pragma once

#include <memory>
#include <string>

#include "rt/tensor.h"

namespace rvc::rt {

enum class BackendKind : uint8_t {
  Auto = 0,
  CpuRef = 1,
  CpuAvx2 = 2,
  CpuNeon = 3,
  Vulkan = 4,
  DirectML = 5,
  Metal = 6,
  Cuda = 7,
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual BackendKind kind() const = 0;
  virtual const char* name() const = 0;
  virtual bool SupportsOp(OpType op) const = 0;
  virtual bool ExecuteOp(Tensor& out) = 0;

  // Optional whole-graph execution hook (enables GPU command-buffer batching & VRAM arenas).
  virtual bool ExecuteGraph(const std::vector<Tensor*>& topo_nodes) {
    for (Tensor* node : topo_nodes) {
      if (!node || node->op == OpType::None || IsViewOp(node->op)) continue;
      if (!ExecuteOp(*node)) return false;
    }
    return true;
  }
};

// Creates a backend of the requested kind. An explicit kind either yields that backend or returns
// null and writes a machine-independent reason to *err. Auto falls back in capability order and
// leaves the discarded candidates' reasons in *reasons, if non-null. Never silently substitutes
// a slower backend for an explicitly requested one (the output WAV is labelled by backend).
const char* BackendKindName(BackendKind kind);
std::unique_ptr<Backend> CreateBackend(BackendKind kind, std::string* err = nullptr,
                                       std::string* reasons = nullptr);

}  // namespace rvc::rt
