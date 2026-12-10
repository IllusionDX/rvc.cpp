#pragma once

#include "rt/backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

namespace rvc::rt {

// Accelerated CPU backend using AVX2 + FMA intrinsics and OpenMP multi-threading.
// Must maintain strict numerical parity with CpuRefBackend.
class CpuAvx2Backend final : public Backend {
 public:
  static bool IsAvailable();

  BackendKind kind() const override { return BackendKind::CpuAvx2; }
  const char* name() const override { return "cpu_avx2"; }
  bool SupportsOp(OpType op) const override;
  bool ExecuteOp(Tensor& out) override;

 private:
  CpuRefBackend ref_;
};

}  // namespace rvc::rt
