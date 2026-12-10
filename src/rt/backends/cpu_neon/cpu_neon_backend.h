#pragma once

#include "rt/backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

namespace rvc::rt {

// Accelerated CPU backend for ARM64 / ARMv7 using NEON intrinsics and OpenMP multi-threading.
// Must maintain strict numerical parity with CpuRefBackend.
class CpuNeonBackend final : public Backend {
 public:
  static bool IsAvailable();

  BackendKind kind() const override { return BackendKind::CpuNeon; }
  const char* name() const override { return "cpu_neon"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;

 private:
  CpuRefBackend ref_;
};

}  // namespace rvc::rt
