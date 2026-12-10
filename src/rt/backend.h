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
};

// Creates a backend instance by kind (falls back to CpuRef if requested is unavailable).
std::unique_ptr<Backend> CreateBackend(BackendKind kind);

}  // namespace rvc::rt
