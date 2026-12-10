#pragma once

#include "rt/backend.h"

namespace rvc::rt {

// Scalar FP32 reference backend. Every other backend is validated against this one.
class CpuRefBackend final : public Backend {
 public:
  BackendKind kind() const override { return BackendKind::CpuRef; }
  const char* name() const override { return "cpu_ref"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;
};

}  // namespace rvc::rt
