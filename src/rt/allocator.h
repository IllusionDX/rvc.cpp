#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "rt/tensor.h"

namespace rvc::rt {

// Simple arena allocator for graph activation buffers with lifetime reuse.
class ActivationArena {
 public:
  // Plans offsets for all non-view activation tensors in a topological node list
  // and backs them with a single aligned host buffer.
  // If retain_for_backward is true, activations are not aliased (keeps all for VJP).
  bool PlanAndAllocate(const std::vector<Tensor*>& topo_nodes, bool retain_for_backward = false);

  size_t total_bytes() const { return storage_ ? storage_->nbytes : 0; }
  void Reset();

 private:
  std::shared_ptr<Storage> storage_;
};

}  // namespace rvc::rt
