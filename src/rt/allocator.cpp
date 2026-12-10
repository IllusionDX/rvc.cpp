#include "rt/allocator.h"

#include <algorithm>
#include <unordered_map>

namespace rvc::rt {

namespace {

size_t AlignUp(size_t n, size_t align) {
  return (n + align - 1) & ~(align - 1);
}

struct FreeBlock {
  size_t offset;
  size_t size;
};

}  // namespace

bool ActivationArena::PlanAndAllocate(const std::vector<Tensor*>& topo_nodes,
                                      bool retain_for_backward) {
  // Compute last consumer index for every tensor in the graph, propagating through views.
  std::unordered_map<const Tensor*, size_t> last_use;
  auto trace_root = [](const Tensor* t) -> const Tensor* {
    while (t && IsViewOp(t->op) && !t->inputs.empty()) {
      t = t->inputs[0];
    }
    return t;
  };
  for (size_t idx = 0; idx < topo_nodes.size(); ++idx) {
    const Tensor* t = topo_nodes[idx];
    last_use[t] = idx;
    const Tensor* tr = trace_root(t);
    if (tr) last_use[tr] = std::max(last_use[tr], idx);
    for (const Tensor* in : t->inputs) {
      if (!in) continue;
      last_use[in] = std::max(last_use[in], idx);
      const Tensor* r = trace_root(in);
      if (r) last_use[r] = std::max(last_use[r], idx);
    }
  }
  // Keep the final output (and its root if it's a view) alive until the end.
  if (!topo_nodes.empty()) {
    const Tensor* out = topo_nodes.back();
    last_use[out] = topo_nodes.size();
    const Tensor* r = trace_root(out);
    if (r) last_use[r] = topo_nodes.size();
  }

  std::unordered_map<const Tensor*, size_t> final_offsets;
  std::unordered_map<const Tensor*, std::pair<size_t, size_t>> live_blocks;
  std::vector<FreeBlock> free_list;
  size_t high_water = 0;

  for (size_t idx = 0; idx < topo_nodes.size(); ++idx) {
    Tensor* t = topo_nodes[idx];
    if (!t) continue;
    if (t->role != TensorRole::Activation || t->op == OpType::None) continue;
    if (IsViewOp(t->op)) continue;  // Views alias their input's storage.
    if (t->has_storage()) continue;  // Pre-bound external/persistent storage.

    const size_t req = AlignUp(std::max<size_t>(t->nbytes(), 256), 256);
    size_t chosen_off = high_water;

    if (!retain_for_backward) {
      size_t best_idx = free_list.size();
      for (size_t i = 0; i < free_list.size(); ++i) {
        if (free_list[i].size >= req) {
          if (best_idx == free_list.size() || free_list[i].size < free_list[best_idx].size) {
            best_idx = i;
          }
        }
      }
      if (best_idx < free_list.size()) {
        chosen_off = free_list[best_idx].offset;
        if (free_list[best_idx].size > req) {
          free_list[best_idx].offset += req;
          free_list[best_idx].size -= req;
        } else {
          free_list.erase(free_list.begin() + static_cast<ptrdiff_t>(best_idx));
        }
      } else {
        high_water += req;
      }
    } else {
      high_water += req;
    }

    final_offsets[t] = chosen_off;
    live_blocks[t] = {chosen_off, req};

    if (!retain_for_backward) {
      for (Tensor* in : t->inputs) {
        if (!in) continue;
        const Tensor* root = trace_root(in);
        auto it = live_blocks.find(root);
        if (it != live_blocks.end() && last_use[root] <= idx) {
          free_list.push_back({it->second.first, it->second.second});
          live_blocks.erase(it);
        }
      }
    }
  }

  storage_ = Storage::AllocateHost(std::max<size_t>(high_water, 64));
  if (!storage_ || !storage_->data) return false;

  // Bind all allocated activation tensors and propagate storage to views.
  for (Tensor* t : topo_nodes) {
    if (!t || t->op == OpType::None) continue;
    if (IsViewOp(t->op)) {
      if (!t->inputs.empty() && t->inputs[0]) {
        t->storage = t->inputs[0]->storage;
        t->byte_offset = t->inputs[0]->byte_offset + t->view_rel_byte_offset;
      }
      continue;
    }
    auto it = final_offsets.find(t);
    if (it != final_offsets.end()) {
      t->storage = storage_;
      t->byte_offset = it->second;
    }
  }
  return true;
}

void ActivationArena::Reset() {
  storage_.reset();
}

}  // namespace rvc::rt
