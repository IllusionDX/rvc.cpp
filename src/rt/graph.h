#pragma once

#include <cstdint>
#include <deque>
#include <initializer_list>
#include <string>
#include <vector>

#include "rt/allocator.h"
#include "rt/tensor.h"

namespace rvc::rt {

class Backend;

// Static / reusable compute graph holding activation nodes (leaves live outside or as params).
class Graph {
 public:
  // Creates a new node owned by the graph (pointer-stable via std::deque).
  Tensor* NewNode(OpType op, DType dtype, const std::vector<int64_t>& shape,
                  std::initializer_list<Tensor*> inputs, const OpParams& params = {},
                  const std::string& name = "");

  // --- Views & layout ---
  Tensor* Reshape(Tensor* x, const std::vector<int64_t>& new_shape);
  Tensor* Transpose(Tensor* x, int dim0, int dim1);
  Tensor* Permute(Tensor* x, const std::vector<int>& order);
  Tensor* Slice(Tensor* x, int axis, int64_t start, int64_t end, int64_t step = 1);
  Tensor* Contiguous(Tensor* x);
  Tensor* Concat(const std::vector<Tensor*>& xs, int axis);
  Tensor* Split(Tensor* x, int axis, int64_t offset, int64_t length);
  Tensor* Flip(Tensor* x, int axis);
  Tensor* Pad(Tensor* x, const std::vector<int32_t>& pad_pairs, PadMode mode = PadMode::Constant,
              float value = 0.0f);
  Tensor* UpsampleNearest1D(Tensor* x, int scale_factor);

  // --- Cast & indexing ---
  Tensor* Cast(Tensor* x, DType target_dtype);
  Tensor* Embedding(Tensor* weight, Tensor* indices);

  // --- Elementwise ---
  Tensor* Add(Tensor* a, Tensor* b);
  Tensor* Sub(Tensor* a, Tensor* b);
  Tensor* Mul(Tensor* a, Tensor* b);
  Tensor* Div(Tensor* a, Tensor* b);
  Tensor* Scale(Tensor* x, float factor);
  Tensor* Exp(Tensor* x);
  Tensor* Log(Tensor* x);
  Tensor* Clamp(Tensor* x, float min_val, float max_val);

  // --- Activations ---
  Tensor* ReLU(Tensor* x);
  Tensor* LeakyReLU(Tensor* x, float negative_slope = 0.01f);
  Tensor* GELU(Tensor* x);
  Tensor* SiLU(Tensor* x);
  Tensor* GLU(Tensor* x, int axis = 1);
  Tensor* Sigmoid(Tensor* x);
  Tensor* Tanh(Tensor* x);
  Tensor* Softmax(Tensor* x, int axis = -1);

  // --- Normalization ---
  Tensor* LayerNorm(Tensor* x, Tensor* weight, Tensor* bias, float eps = 1e-5f);
  Tensor* GroupNorm(Tensor* x, int num_groups, Tensor* weight, Tensor* bias, float eps = 1e-5f);
  Tensor* BatchNorm2D(Tensor* x, Tensor* weight, Tensor* bias, Tensor* running_mean,
                      Tensor* running_var, float eps = 1e-5f);

  // --- Linear algebra ---
  Tensor* MatMul(Tensor* a, Tensor* b);
  Tensor* Linear(Tensor* x, Tensor* weight, Tensor* bias = nullptr);

  // --- Convolutions & pooling ---
  Tensor* Conv1D(Tensor* x, Tensor* weight, Tensor* bias, int stride = 1, int padding = 0,
                 int dilation = 1, int groups = 1);
  Tensor* ConvTranspose1D(Tensor* x, Tensor* weight, Tensor* bias, int stride = 1, int padding = 0,
                          int output_padding = 0, int dilation = 1, int groups = 1);
  Tensor* Conv2D(Tensor* x, Tensor* weight, Tensor* bias, int stride_h = 1, int stride_w = 1,
                 int pad_h = 0, int pad_w = 0, int dil_h = 1, int dil_w = 1, int groups = 1);
  Tensor* ConvTranspose2D(Tensor* x, Tensor* weight, Tensor* bias, int stride_h = 1,
                          int stride_w = 1, int pad_h = 0, int pad_w = 0, int out_pad_h = 0,
                          int out_pad_w = 0, int dil_h = 1, int dil_w = 1, int groups = 1);
  Tensor* AvgPool2D(Tensor* x, int kernel_h, int kernel_w, int stride_h, int stride_w,
                    int pad_h = 0, int pad_w = 0);
  Tensor* MaxPool2D(Tensor* x, int kernel_h, int kernel_w, int stride_h, int stride_w,
                    int pad_h = 0, int pad_w = 0);
  // Reduction over one axis; keepdims=0 drops the axis (ONNX ReduceMax/ReduceMean semantics).
  Tensor* ReduceMax(Tensor* x, int axis);
  Tensor* ReduceMean(Tensor* x, int axis, bool keepdims = false);

  // --- Recurrence ---
  // Batch-first GRU: x [B, T, I] -> out [B, T, D * H] where D = bidirectional ? 2 : 1.
  // weights_fwd: {w_ih, w_hh, b_ih, b_hh}; weights_bwd (optional): {w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev}
  Tensor* GRU(Tensor* x, Tensor* w_ih, Tensor* w_hh, Tensor* b_ih, Tensor* b_hh,
              Tensor* w_ih_rev = nullptr, Tensor* w_hh_rev = nullptr, Tensor* b_ih_rev = nullptr,
              Tensor* b_hh_rev = nullptr);

  // Plans memory for all nodes reachable from `output` and executes them on `backend`.
  bool Execute(Tensor* output, Backend& backend, bool retain_for_backward = false);

  const std::vector<Tensor*>& topo_order() const { return topo_; }
  size_t arena_bytes() const { return arena_.total_bytes(); }

 private:
  void BuildTopo(Tensor* output);
  std::vector<int64_t> ShapeVec(const Tensor* t) const;

  std::deque<Tensor> nodes_;
  std::vector<Tensor*> topo_;
  ActivationArena arena_;
};

}  // namespace rvc::rt
