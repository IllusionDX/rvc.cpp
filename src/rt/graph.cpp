#include "rt/graph.h"

#include <algorithm>
#include <cassert>
#include <unordered_set>

#include "rt/backend.h"

namespace rvc::rt {

namespace {

int NormalizeAxis(int axis, int ndim) {
  return axis < 0 ? axis + ndim : axis;
}

}  // namespace

std::vector<int64_t> Graph::ShapeVec(const Tensor* t) const {
  return std::vector<int64_t>(t->shape, t->shape + t->ndim);
}

Tensor* Graph::NewNode(OpType op, DType dtype, const std::vector<int64_t>& shape,
                       std::initializer_list<Tensor*> inputs, const OpParams& params,
                       const std::string& name) {
  nodes_.emplace_back();
  Tensor* t = &nodes_.back();
  t->op = op;
  t->dtype = dtype;
  t->role = TensorRole::Activation;
  t->ndim = static_cast<uint8_t>(std::min<size_t>(shape.size(), kMaxDims));
  for (uint8_t d = 0; d < t->ndim; ++d) t->shape[d] = shape[d];
  t->SetContiguousStrides();
  t->inputs.assign(inputs.begin(), inputs.end());
  t->params = params;
  t->name = name;
  return t;
}

Tensor* Graph::Reshape(Tensor* x, const std::vector<int64_t>& new_shape) {
  // If x is not contiguous, materialize it first so the view has valid contiguous strides.
  Tensor* src = x->is_contiguous() ? x : Contiguous(x);
  std::vector<int64_t> resolved = new_shape;
  int64_t known = 1;
  int neg_idx = -1;
  for (size_t i = 0; i < resolved.size(); ++i) {
    if (resolved[i] == -1) {
      neg_idx = static_cast<int>(i);
    } else {
      known *= resolved[i];
    }
  }
  if (neg_idx >= 0) {
    resolved[neg_idx] = src->numel() / known;
  }
  Tensor* out = NewNode(OpType::ViewReshape, src->dtype, resolved, {src});
  out->view_rel_byte_offset = 0;
  return out;
}

Tensor* Graph::Transpose(Tensor* x, int dim0, int dim1) {
  const int nd = x->ndim;
  dim0 = NormalizeAxis(dim0, nd);
  dim1 = NormalizeAxis(dim1, nd);
  std::vector<int> order(nd);
  for (int i = 0; i < nd; ++i) order[i] = i;
  std::swap(order[dim0], order[dim1]);
  return Permute(x, order);
}

Tensor* Graph::Permute(Tensor* x, const std::vector<int>& order) {
  const int nd = x->ndim;
  std::vector<int64_t> out_shape(nd);
  for (int i = 0; i < nd; ++i) out_shape[i] = x->shape[order[i]];
  Tensor* out = NewNode(OpType::ViewTranspose, x->dtype, out_shape, {x});
  for (int i = 0; i < nd; ++i) {
    out->stride[i] = x->stride[order[i]];
    out->params.i[i] = order[i];
  }
  out->view_rel_byte_offset = 0;
  return out;
}

Tensor* Graph::Slice(Tensor* x, int axis, int64_t start, int64_t end, int64_t step) {
  const int nd = x->ndim;
  axis = NormalizeAxis(axis, nd);
  const int64_t dim = x->shape[axis];
  if (start < 0) start += dim;
  if (end < 0) end += dim;
  start = std::clamp<int64_t>(start, 0, dim);
  end = std::clamp<int64_t>(end, start, dim);
  const int64_t len = (end - start + step - 1) / step;

  auto out_shape = ShapeVec(x);
  out_shape[axis] = len;
  Tensor* out = NewNode(OpType::ViewSlice, x->dtype, out_shape, {x});
  for (int i = 0; i < nd; ++i) out->stride[i] = x->stride[i];
  out->stride[axis] = x->stride[axis] * step;
  out->view_rel_byte_offset = static_cast<size_t>(start * x->stride[axis]);
  return out;
}

Tensor* Graph::Contiguous(Tensor* x) {
  if (x->is_contiguous()) return x;
  return NewNode(OpType::Contiguous, x->dtype, ShapeVec(x), {x});
}

Tensor* Graph::Concat(const std::vector<Tensor*>& xs, int axis) {
  assert(!xs.empty());
  const int nd = xs[0]->ndim;
  axis = NormalizeAxis(axis, nd);
  auto out_shape = ShapeVec(xs[0]);
  out_shape[axis] = 0;
  for (const Tensor* t : xs) out_shape[axis] += t->shape[axis];

  OpParams p;
  p.i[0] = axis;
  nodes_.emplace_back();
  Tensor* out = &nodes_.back();
  out->op = OpType::Concat;
  out->dtype = xs[0]->dtype;
  out->role = TensorRole::Activation;
  out->ndim = static_cast<uint8_t>(nd);
  for (int d = 0; d < nd; ++d) out->shape[d] = out_shape[d];
  out->SetContiguousStrides();
  out->inputs = xs;
  out->params = p;
  return out;
}

Tensor* Graph::Split(Tensor* x, int axis, int64_t offset, int64_t length) {
  // Express split as a zero-copy slice view along axis.
  return Slice(x, axis, offset, offset + length, 1);
}

Tensor* Graph::Flip(Tensor* x, int axis) {
  axis = NormalizeAxis(axis, x->ndim);
  OpParams p;
  p.i[0] = axis;
  return NewNode(OpType::Flip, x->dtype, ShapeVec(x), {x}, p);
}

Tensor* Graph::Pad(Tensor* x, const std::vector<int32_t>& pad_pairs, PadMode mode, float value) {
  // PyTorch convention: pad_pairs = {pad_last_left, pad_last_right, pad_second_last_left, ...}
  auto out_shape = ShapeVec(x);
  OpParams p;
  const int num_pairs = static_cast<int>(pad_pairs.size()) / 2;
  p.i[0] = num_pairs;
  p.i[1] = static_cast<int32_t>(mode);
  p.f[0] = value;
  for (int k = 0; k < num_pairs && k < 4; ++k) {
    const int axis = static_cast<int>(x->ndim) - 1 - k;
    const int32_t pl = pad_pairs[2 * k];
    const int32_t pr = pad_pairs[2 * k + 1];
    p.i[2 + 2 * k] = pl;
    p.i[3 + 2 * k] = pr;
    out_shape[axis] += pl + pr;
  }
  return NewNode(OpType::Pad, x->dtype, out_shape, {x}, p);
}

Tensor* Graph::UpsampleNearest1D(Tensor* x, int scale_factor) {
  auto out_shape = ShapeVec(x);
  out_shape.back() *= scale_factor;
  OpParams p;
  p.i[0] = scale_factor;
  return NewNode(OpType::UpsampleNearest1D, x->dtype, out_shape, {x}, p);
}

Tensor* Graph::Cast(Tensor* x, DType target_dtype) {
  if (x->dtype == target_dtype) return x;
  return NewNode(OpType::Cast, target_dtype, ShapeVec(x), {x});
}

Tensor* Graph::Embedding(Tensor* weight, Tensor* indices) {
  // weight: [V, E], indices: [...] -> out: [..., E]
  std::vector<int64_t> out_shape = ShapeVec(indices);
  out_shape.push_back(weight->shape[1]);
  return NewNode(OpType::Embedding, weight->dtype, out_shape, {weight, indices});
}

namespace {
Tensor* BinaryOp(Graph* g, OpType op, Tensor* a, Tensor* b) {
  uint8_t nd = 0;
  int64_t shape[kMaxDims] = {1, 1, 1, 1};
  const bool ok = BroadcastShapes(*a, *b, &nd, shape);
  assert(ok);
  (void)ok;
  return g->NewNode(op, a->dtype, std::vector<int64_t>(shape, shape + nd), {a, b});
}
}  // namespace

Tensor* Graph::Add(Tensor* a, Tensor* b) { return BinaryOp(this, OpType::Add, a, b); }
Tensor* Graph::Sub(Tensor* a, Tensor* b) { return BinaryOp(this, OpType::Sub, a, b); }
Tensor* Graph::Mul(Tensor* a, Tensor* b) { return BinaryOp(this, OpType::Mul, a, b); }
Tensor* Graph::Div(Tensor* a, Tensor* b) { return BinaryOp(this, OpType::Div, a, b); }

Tensor* Graph::Scale(Tensor* x, float factor) {
  OpParams p;
  p.f[0] = factor;
  return NewNode(OpType::Scale, x->dtype, ShapeVec(x), {x}, p);
}

Tensor* Graph::Exp(Tensor* x) { return NewNode(OpType::Exp, x->dtype, ShapeVec(x), {x}); }
Tensor* Graph::Log(Tensor* x) { return NewNode(OpType::Log, x->dtype, ShapeVec(x), {x}); }

Tensor* Graph::Clamp(Tensor* x, float min_val, float max_val) {
  OpParams p;
  p.f[0] = min_val;
  p.f[1] = max_val;
  return NewNode(OpType::Clamp, x->dtype, ShapeVec(x), {x}, p);
}

Tensor* Graph::ReLU(Tensor* x) { return NewNode(OpType::ReLU, x->dtype, ShapeVec(x), {x}); }

Tensor* Graph::LeakyReLU(Tensor* x, float negative_slope) {
  OpParams p;
  p.f[0] = negative_slope;
  return NewNode(OpType::LeakyReLU, x->dtype, ShapeVec(x), {x}, p);
}

Tensor* Graph::GELU(Tensor* x) { return NewNode(OpType::GELU, x->dtype, ShapeVec(x), {x}); }
Tensor* Graph::SiLU(Tensor* x) { return NewNode(OpType::SiLU, x->dtype, ShapeVec(x), {x}); }

Tensor* Graph::GLU(Tensor* x, int axis) {
  OpParams p;
  const int ax = NormalizeAxis(axis, x->ndim);
  p.i[0] = ax;
  auto shape = ShapeVec(x);
  shape[static_cast<size_t>(ax)] /= 2;
  return NewNode(OpType::GLU, x->dtype, shape, {x}, p);
}
Tensor* Graph::Sigmoid(Tensor* x) { return NewNode(OpType::Sigmoid, x->dtype, ShapeVec(x), {x}); }
Tensor* Graph::Tanh(Tensor* x) { return NewNode(OpType::Tanh, x->dtype, ShapeVec(x), {x}); }

Tensor* Graph::Softmax(Tensor* x, int axis) {
  OpParams p;
  p.i[0] = NormalizeAxis(axis, x->ndim);
  return NewNode(OpType::Softmax, x->dtype, ShapeVec(x), {x}, p);
}

Tensor* Graph::LayerNorm(Tensor* x, Tensor* weight, Tensor* bias, float eps) {
  OpParams p;
  p.f[0] = eps;
  return NewNode(OpType::LayerNorm, x->dtype, ShapeVec(x), {x, weight, bias}, p);
}

Tensor* Graph::GroupNorm(Tensor* x, int num_groups, Tensor* weight, Tensor* bias, float eps) {
  OpParams p;
  p.i[0] = num_groups;
  p.f[0] = eps;
  return NewNode(OpType::GroupNorm, x->dtype, ShapeVec(x), {x, weight, bias}, p);
}

Tensor* Graph::BatchNorm2D(Tensor* x, Tensor* weight, Tensor* bias, Tensor* running_mean,
                           Tensor* running_var, float eps) {
  OpParams p;
  p.f[0] = eps;
  return NewNode(OpType::BatchNorm2D, x->dtype, ShapeVec(x),
                 {x, weight, bias, running_mean, running_var}, p);
}

Tensor* Graph::MatMul(Tensor* a, Tensor* b) {
  assert(a->ndim >= 2 && b->ndim >= 2);
  const uint8_t nd = std::max(a->ndim, b->ndim);
  std::vector<int64_t> out_shape(nd, 1);
  // Batch dims (right-aligned up to nd - 2)
  for (int d = 0; d < nd - 2; ++d) {
    const int da = static_cast<int>(a->ndim) - 3 - d;
    const int db = static_cast<int>(b->ndim) - 3 - d;
    const int64_t sa = da >= 0 ? a->shape[da] : 1;
    const int64_t sb = db >= 0 ? b->shape[db] : 1;
    assert(sa == sb || sa == 1 || sb == 1);
    out_shape[nd - 3 - d] = std::max(sa, sb);
  }
  out_shape[nd - 2] = a->shape[a->ndim - 2];
  out_shape[nd - 1] = b->shape[b->ndim - 1];
  return NewNode(OpType::MatMul, a->dtype, out_shape, {a, b});
}

Tensor* Graph::Linear(Tensor* x, Tensor* weight, Tensor* bias) {
  // x: [..., In], weight: [Out, In], bias: [Out] (optional) -> out: [..., Out]
  auto out_shape = ShapeVec(x);
  out_shape.back() = weight->shape[0];
  return NewNode(OpType::Linear, x->dtype, out_shape, {x, weight, bias});
}

Tensor* Graph::Conv1D(Tensor* x, Tensor* weight, Tensor* bias, int stride, int padding,
                      int dilation, int groups) {
  // x: [N, Cin, L], weight: [Cout, Cin/groups, K]
  const int64_t N = x->shape[0];
  const int64_t L = x->shape[2];
  const int64_t Cout = weight->shape[0];
  const int64_t K = weight->shape[2];
  const int64_t Lout = (L + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

  OpParams p;
  p.i[0] = stride;
  p.i[1] = padding;
  p.i[2] = dilation;
  p.i[3] = groups;
  return NewNode(OpType::Conv1D, x->dtype, {N, Cout, Lout}, {x, weight, bias}, p);
}

Tensor* Graph::ConvTranspose1D(Tensor* x, Tensor* weight, Tensor* bias, int stride, int padding,
                               int output_padding, int dilation, int groups) {
  // x: [N, Cin, L], weight: [Cin, Cout/groups, K]
  const int64_t N = x->shape[0];
  const int64_t L = x->shape[2];
  const int64_t Cout = weight->shape[1] * groups;
  const int64_t K = weight->shape[2];
  const int64_t Lout = (L - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1;

  OpParams p;
  p.i[0] = stride;
  p.i[1] = padding;
  p.i[2] = output_padding;
  p.i[3] = dilation;
  p.i[4] = groups;
  return NewNode(OpType::ConvTranspose1D, x->dtype, {N, Cout, Lout}, {x, weight, bias}, p);
}

Tensor* Graph::Conv2D(Tensor* x, Tensor* weight, Tensor* bias, int stride_h, int stride_w,
                      int pad_h, int pad_w, int dil_h, int dil_w, int groups) {
  // x: [N, Cin, H, W], weight: [Cout, Cin/groups, KH, KW]
  const int64_t N = x->shape[0];
  const int64_t H = x->shape[2];
  const int64_t W = x->shape[3];
  const int64_t Cout = weight->shape[0];
  const int64_t KH = weight->shape[2];
  const int64_t KW = weight->shape[3];
  const int64_t Hout = (H + 2 * pad_h - dil_h * (KH - 1) - 1) / stride_h + 1;
  const int64_t Wout = (W + 2 * pad_w - dil_w * (KW - 1) - 1) / stride_w + 1;

  OpParams p;
  p.i[0] = stride_h;
  p.i[1] = stride_w;
  p.i[2] = pad_h;
  p.i[3] = pad_w;
  p.i[4] = dil_h;
  p.i[5] = dil_w;
  p.i[6] = groups;
  return NewNode(OpType::Conv2D, x->dtype, {N, Cout, Hout, Wout}, {x, weight, bias}, p);
}

Tensor* Graph::ConvTranspose2D(Tensor* x, Tensor* weight, Tensor* bias, int stride_h, int stride_w,
                               int pad_h, int pad_w, int out_pad_h, int out_pad_w, int dil_h,
                               int dil_w, int groups) {
  const int64_t N = x->shape[0];
  const int64_t H = x->shape[2];
  const int64_t W = x->shape[3];
  const int64_t Cout = weight->shape[1] * groups;
  const int64_t KH = weight->shape[2];
  const int64_t KW = weight->shape[3];
  const int64_t Hout = (H - 1) * stride_h - 2 * pad_h + dil_h * (KH - 1) + out_pad_h + 1;
  const int64_t Wout = (W - 1) * stride_w - 2 * pad_w + dil_w * (KW - 1) + out_pad_w + 1;

  OpParams p;
  p.i[0] = stride_h;
  p.i[1] = stride_w;
  p.i[2] = pad_h;
  p.i[3] = pad_w;
  p.i[4] = out_pad_h;
  p.i[5] = out_pad_w;
  p.i[6] = dil_h;
  p.i[7] = dil_w;
  p.i[8] = groups;
  return NewNode(OpType::ConvTranspose2D, x->dtype, {N, Cout, Hout, Wout}, {x, weight, bias}, p);
}

Tensor* Graph::AvgPool2D(Tensor* x, int kernel_h, int kernel_w, int stride_h, int stride_w,
                         int pad_h, int pad_w) {
  const int64_t N = x->shape[0];
  const int64_t C = x->shape[1];
  const int64_t H = x->shape[2];
  const int64_t W = x->shape[3];
  const int64_t Hout = (H + 2 * pad_h - kernel_h) / stride_h + 1;
  const int64_t Wout = (W + 2 * pad_w - kernel_w) / stride_w + 1;

  OpParams p;
  p.i[0] = kernel_h;
  p.i[1] = kernel_w;
  p.i[2] = stride_h;
  p.i[3] = stride_w;
  p.i[4] = pad_h;
  p.i[5] = pad_w;
  return NewNode(OpType::AvgPool2D, x->dtype, {N, C, Hout, Wout}, {x}, p);
}

Tensor* Graph::MaxPool2D(Tensor* x, int kernel_h, int kernel_w, int stride_h, int stride_w,
                         int pad_h, int pad_w) {
  const int64_t N = x->shape[0];
  const int64_t C = x->shape[1];
  const int64_t H = x->shape[2];
  const int64_t W = x->shape[3];
  const int64_t Hout = (H + 2 * pad_h - kernel_h) / stride_h + 1;
  const int64_t Wout = (W + 2 * pad_w - kernel_w) / stride_w + 1;

  OpParams p;
  p.i[0] = kernel_h;
  p.i[1] = kernel_w;
  p.i[2] = stride_h;
  p.i[3] = stride_w;
  p.i[4] = pad_h;
  p.i[5] = pad_w;
  return NewNode(OpType::MaxPool2D, x->dtype, {N, C, Hout, Wout}, {x}, p);
}

Tensor* Graph::ReduceMax(Tensor* x, int axis) {
  OpParams p;
  const int ax = NormalizeAxis(axis, x->ndim);
  p.i[0] = ax;
  p.i[1] = 0;  // keepdims
  auto shape = ShapeVec(x);
  shape.erase(shape.begin() + ax);
  return NewNode(OpType::ReduceMax, x->dtype, shape, {x}, p);
}

Tensor* Graph::ReduceMean(Tensor* x, int axis, bool keepdims) {
  OpParams p;
  const int ax = NormalizeAxis(axis, x->ndim);
  p.i[0] = ax;
  p.i[1] = keepdims ? 1 : 0;
  auto shape = ShapeVec(x);
  if (keepdims) {
    shape[static_cast<size_t>(ax)] = 1;
  } else {
    shape.erase(shape.begin() + ax);
  }
  return NewNode(OpType::ReduceMean, x->dtype, shape, {x}, p);
}

Tensor* Graph::GRU(Tensor* x, Tensor* w_ih, Tensor* w_hh, Tensor* b_ih, Tensor* b_hh,
                   Tensor* w_ih_rev, Tensor* w_hh_rev, Tensor* b_ih_rev, Tensor* b_hh_rev) {
  const bool bidir = (w_ih_rev != nullptr && w_hh_rev != nullptr);
  const int64_t B = x->shape[0];
  const int64_t T = x->shape[1];
  const int64_t H = w_hh->shape[1];
  OpParams p;
  p.i[0] = bidir ? 1 : 0;
  return NewNode(OpType::GRU, x->dtype, {B, T, bidir ? 2 * H : H},
                 {x, w_ih, w_hh, b_ih, b_hh, w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev}, p);
}

void Graph::BuildTopo(Tensor* output) {
  topo_.clear();
  std::unordered_set<const Tensor*> visited;
  auto dfs = [&](auto& self, Tensor* node) -> void {
    if (!node || visited.count(node)) return;
    visited.insert(node);
    for (Tensor* in : node->inputs) {
      if (in && in->op != OpType::None) {
        self(self, in);
      }
    }
    topo_.push_back(node);
  };
  dfs(dfs, output);
}

bool Graph::Execute(Tensor* output, Backend& backend, bool retain_for_backward) {
  if (!output) return false;
  BuildTopo(output);
  if (!arena_.PlanAndAllocate(topo_, retain_for_backward)) return false;
  return backend.ExecuteGraph(topo_);
}

}  // namespace rvc::rt
