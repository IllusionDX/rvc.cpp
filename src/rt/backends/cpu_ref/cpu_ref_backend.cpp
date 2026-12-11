#include "rt/backends/cpu_ref/cpu_ref_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace rvc::rt {

namespace {

// Helper to iterate over all coordinates of a 1..4D tensor.
struct Coords4 {
  int64_t c[4] = {0, 0, 0, 0};
};

// Reads element from `t` given output coordinates `out_c` (with right-aligned broadcasting).
float ReadBroadcast(const Tensor& t, const int64_t out_c[4], uint8_t out_ndim) {
  int64_t tc[4] = {0, 0, 0, 0};
  const int offset = static_cast<int>(out_ndim) - static_cast<int>(t.ndim);
  for (int d = 0; d < t.ndim; ++d) {
    const int od = d + offset;
    tc[d] = (t.shape[d] == 1) ? 0 : out_c[od];
  }
  return t.ReadF32At(tc[0], tc[1], tc[2], tc[3]);
}

template <typename Fn>
void ForEachElement(const Tensor& t, Fn&& fn) {
  const int64_t d0 = t.ndim >= 1 ? t.shape[0] : 1;
  const int64_t d1 = t.ndim >= 2 ? t.shape[1] : 1;
  const int64_t d2 = t.ndim >= 3 ? t.shape[2] : 1;
  const int64_t d3 = t.ndim >= 4 ? t.shape[3] : 1;
  int64_t c[4];
  for (c[0] = 0; c[0] < d0; ++c[0]) {
    for (c[1] = 0; c[1] < d1; ++c[1]) {
      for (c[2] = 0; c[2] < d2; ++c[2]) {
        for (c[3] = 0; c[3] < d3; ++c[3]) {
          fn(c);
        }
      }
    }
  }
}

int64_t ReflectIndex(int64_t idx, int64_t size) {
  if (size <= 1) return 0;
  while (idx < 0 || idx >= size) {
    if (idx < 0) idx = -idx;
    if (idx >= size) idx = 2 * size - 2 - idx;
  }
  return idx;
}

bool ExecContiguous(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  ForEachElement(out, [&](const int64_t c[4]) {
    out.WriteF32At(in.ReadF32At(c[0], c[1], c[2], c[3]), c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecCast(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  ForEachElement(out, [&](const int64_t c[4]) {
    if (out.dtype == DType::I64 && in.dtype == DType::I32) {
      int32_t v;
      std::memcpy(&v, in.raw_ptr() + in.ByteOffsetAt(c[0], c[1], c[2], c[3]), sizeof(v));
      int64_t v64 = v;
      std::memcpy(out.raw_ptr() + out.ByteOffsetAt(c[0], c[1], c[2], c[3]), &v64, sizeof(v64));
    } else if (out.dtype == DType::I32 && in.dtype == DType::I64) {
      int64_t v64;
      std::memcpy(&v64, in.raw_ptr() + in.ByteOffsetAt(c[0], c[1], c[2], c[3]), sizeof(v64));
      int32_t v = static_cast<int32_t>(v64);
      std::memcpy(out.raw_ptr() + out.ByteOffsetAt(c[0], c[1], c[2], c[3]), &v, sizeof(v));
    } else {
      out.WriteF32At(in.ReadF32At(c[0], c[1], c[2], c[3]), c[0], c[1], c[2], c[3]);
    }
  });
  return true;
}

bool ExecConcat(Tensor& out) {
  const int axis = out.params.i[0];
  int64_t axis_offset = 0;
  for (const Tensor* in : out.inputs) {
    ForEachElement(*in, [&](const int64_t c[4]) {
      int64_t oc[4] = {c[0], c[1], c[2], c[3]};
      oc[axis] += axis_offset;
      out.WriteF32At(in->ReadF32At(c[0], c[1], c[2], c[3]), oc[0], oc[1], oc[2], oc[3]);
    });
    axis_offset += in->shape[axis];
  }
  return true;
}

bool ExecFlip(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const int axis = out.params.i[0];
  const int64_t dim = in.shape[axis];
  ForEachElement(out, [&](const int64_t c[4]) {
    int64_t ic[4] = {c[0], c[1], c[2], c[3]};
    ic[axis] = dim - 1 - c[axis];
    out.WriteF32At(in.ReadF32At(ic[0], ic[1], ic[2], ic[3]), c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecPad(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const int num_pairs = out.params.i[0];
  const auto mode = static_cast<PadMode>(out.params.i[1]);
  const float pad_val = out.params.f[0];

  int32_t pad_left[4] = {0, 0, 0, 0};
  for (int k = 0; k < num_pairs && k < 4; ++k) {
    const int axis = static_cast<int>(in.ndim) - 1 - k;
    pad_left[axis] = out.params.i[2 + 2 * k];
  }

  ForEachElement(out, [&](const int64_t c[4]) {
    int64_t ic[4] = {c[0], c[1], c[2], c[3]};
    bool oob = false;
    for (int d = 0; d < in.ndim; ++d) {
      int64_t idx = c[d] - pad_left[d];
      if (idx < 0 || idx >= in.shape[d]) {
        if (mode == PadMode::Reflect) {
          idx = ReflectIndex(idx, in.shape[d]);
        } else {
          oob = true;
          break;
        }
      }
      ic[d] = idx;
    }
    const float v = oob ? pad_val : in.ReadF32At(ic[0], ic[1], ic[2], ic[3]);
    out.WriteF32At(v, c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecUpsampleNearest1D(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const int scale = out.params.i[0];
  const int last = static_cast<int>(out.ndim) - 1;
  ForEachElement(out, [&](const int64_t c[4]) {
    int64_t ic[4] = {c[0], c[1], c[2], c[3]};
    ic[last] = c[last] / scale;
    out.WriteF32At(in.ReadF32At(ic[0], ic[1], ic[2], ic[3]), c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecEmbedding(Tensor& out) {
  const Tensor& weight = *out.inputs[0];   // [V, E]
  const Tensor& indices = *out.inputs[1];  // [...]
  const int64_t E = weight.shape[1];

  ForEachElement(indices, [&](const int64_t ic[4]) {
    int64_t idx = 0;
    const uint8_t* p = indices.raw_ptr() + indices.ByteOffsetAt(ic[0], ic[1], ic[2], ic[3]);
    if (indices.dtype == DType::I64) {
      std::memcpy(&idx, p, sizeof(idx));
    } else if (indices.dtype == DType::I32) {
      int32_t v = 0;
      std::memcpy(&v, p, sizeof(v));
      idx = v;
    } else {
      idx = static_cast<int64_t>(indices.ReadF32At(ic[0], ic[1], ic[2], ic[3]));
    }
    int64_t oc[4] = {ic[0], ic[1], ic[2], ic[3]};
    for (int64_t e = 0; e < E; ++e) {
      oc[indices.ndim] = e;
      out.WriteF32At(weight.ReadF32At(idx, e), oc[0], oc[1], oc[2], oc[3]);
    }
  });
  return true;
}

bool ExecBinary(Tensor& out, OpType op) {
  const Tensor& a = *out.inputs[0];
  const Tensor& b = *out.inputs[1];
  ForEachElement(out, [&](const int64_t c[4]) {
    const float va = ReadBroadcast(a, c, out.ndim);
    const float vb = ReadBroadcast(b, c, out.ndim);
    float r = 0.0f;
    switch (op) {
      case OpType::Add: r = va + vb; break;
      case OpType::Sub: r = va - vb; break;
      case OpType::Mul: r = va * vb; break;
      case OpType::Div: r = va / vb; break;
      default: break;
    }
    out.WriteF32At(r, c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecUnary(Tensor& out, OpType op) {
  const Tensor& in = *out.inputs[0];
  const float p0 = out.params.f[0];
  const float p1 = out.params.f[1];
  constexpr float kInvSqrt2 = 0.70710678118654752440f;

  ForEachElement(out, [&](const int64_t c[4]) {
    const float x = in.ReadF32At(c[0], c[1], c[2], c[3]);
    float y = x;
    switch (op) {
      case OpType::Scale: y = x * p0; break;
      case OpType::Exp: y = std::exp(x); break;
      case OpType::Log: y = std::log(x); break;
      case OpType::Clamp: y = std::clamp(x, p0, p1); break;
      case OpType::ReLU: y = x > 0.0f ? x : 0.0f; break;
      case OpType::LeakyReLU: y = x > 0.0f ? x : x * p0; break;
      case OpType::GELU: y = 0.5f * x * (1.0f + std::erff(x * kInvSqrt2)); break;
      case OpType::SiLU: y = x / (1.0f + std::exp(-x)); break;
      case OpType::Sigmoid: y = 1.0f / (1.0f + std::exp(-x)); break;
      case OpType::Tanh: y = std::tanh(x); break;
      default: break;
    }
    out.WriteF32At(y, c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecSoftmax(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const int axis = out.params.i[0];
  const int64_t dim = in.shape[axis];

  int64_t outer_shape[4] = {1, 1, 1, 1};
  for (int d = 0; d < in.ndim; ++d) outer_shape[d] = (d == axis) ? 1 : in.shape[d];

  std::vector<float> buf(static_cast<size_t>(dim));
  int64_t c[4];
  for (c[0] = 0; c[0] < outer_shape[0]; ++c[0]) {
    for (c[1] = 0; c[1] < outer_shape[1]; ++c[1]) {
      for (c[2] = 0; c[2] < outer_shape[2]; ++c[2]) {
        for (c[3] = 0; c[3] < outer_shape[3]; ++c[3]) {
          float mx = -std::numeric_limits<float>::infinity();
          int64_t ic[4] = {c[0], c[1], c[2], c[3]};
          for (int64_t k = 0; k < dim; ++k) {
            ic[axis] = k;
            const float v = in.ReadF32At(ic[0], ic[1], ic[2], ic[3]);
            buf[static_cast<size_t>(k)] = v;
            if (v > mx) mx = v;
          }
          double sum = 0.0;
          for (int64_t k = 0; k < dim; ++k) {
            const float e = std::exp(buf[static_cast<size_t>(k)] - mx);
            buf[static_cast<size_t>(k)] = e;
            sum += e;
          }
          const float inv = static_cast<float>(1.0 / sum);
          for (int64_t k = 0; k < dim; ++k) {
            ic[axis] = k;
            out.WriteF32At(buf[static_cast<size_t>(k)] * inv, ic[0], ic[1], ic[2], ic[3]);
          }
        }
      }
    }
  }
  return true;
}

bool ExecLayerNorm(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const Tensor* weight = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
  const Tensor* bias = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  const float eps = out.params.f[0];
  const int last = static_cast<int>(in.ndim) - 1;
  const int64_t D = in.shape[last];

  int64_t outer_shape[4] = {1, 1, 1, 1};
  for (int d = 0; d < last; ++d) outer_shape[d] = in.shape[d];

  int64_t c[4];
  for (c[0] = 0; c[0] < outer_shape[0]; ++c[0]) {
    for (c[1] = 0; c[1] < outer_shape[1]; ++c[1]) {
      for (c[2] = 0; c[2] < outer_shape[2]; ++c[2]) {
        for (c[3] = 0; c[3] < outer_shape[3]; ++c[3]) {
          double mean = 0.0;
          int64_t ic[4] = {c[0], c[1], c[2], c[3]};
          for (int64_t k = 0; k < D; ++k) {
            ic[last] = k;
            mean += in.ReadF32At(ic[0], ic[1], ic[2], ic[3]);
          }
          mean /= static_cast<double>(D);

          double var = 0.0;
          for (int64_t k = 0; k < D; ++k) {
            ic[last] = k;
            const double diff = in.ReadF32At(ic[0], ic[1], ic[2], ic[3]) - mean;
            var += diff * diff;
          }
          var /= static_cast<double>(D);
          const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));

          for (int64_t k = 0; k < D; ++k) {
            ic[last] = k;
            double v = (in.ReadF32At(ic[0], ic[1], ic[2], ic[3]) - mean) * inv_std;
            if (weight) v *= weight->ReadF32At(k);
            if (bias) v += bias->ReadF32At(k);
            out.WriteF32At(static_cast<float>(v), ic[0], ic[1], ic[2], ic[3]);
          }
        }
      }
    }
  }
  return true;
}

bool ExecGroupNorm(Tensor& out) {
  // Supports [N, C, L] (3D) and [N, C, H, W] (4D)
  const Tensor& in = *out.inputs[0];
  const Tensor* weight = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
  const Tensor* bias = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  const int64_t num_groups = out.params.i[0];
  const float eps = out.params.f[0];

  const int64_t N = in.shape[0];
  const int64_t C = in.shape[1];
  const int64_t D2 = in.ndim >= 3 ? in.shape[2] : 1;
  const int64_t D3 = in.ndim >= 4 ? in.shape[3] : 1;
  const int64_t c_per_group = C / num_groups;
  const int64_t group_numel = c_per_group * D2 * D3;

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < num_groups; ++g) {
      const int64_t c_start = g * c_per_group;
      double mean = 0.0;
      for (int64_t c = c_start; c < c_start + c_per_group; ++c) {
        for (int64_t i2 = 0; i2 < D2; ++i2) {
          for (int64_t i3 = 0; i3 < D3; ++i3) {
            mean += in.ReadF32At(n, c, i2, i3);
          }
        }
      }
      mean /= static_cast<double>(group_numel);

      double var = 0.0;
      for (int64_t c = c_start; c < c_start + c_per_group; ++c) {
        for (int64_t i2 = 0; i2 < D2; ++i2) {
          for (int64_t i3 = 0; i3 < D3; ++i3) {
            const double d = in.ReadF32At(n, c, i2, i3) - mean;
            var += d * d;
          }
        }
      }
      var /= static_cast<double>(group_numel);
      const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));

      for (int64_t c = c_start; c < c_start + c_per_group; ++c) {
        const double w = weight ? weight->ReadF32At(c) : 1.0;
        const double b = bias ? bias->ReadF32At(c) : 0.0;
        for (int64_t i2 = 0; i2 < D2; ++i2) {
          for (int64_t i3 = 0; i3 < D3; ++i3) {
            const double v = (in.ReadF32At(n, c, i2, i3) - mean) * inv_std * w + b;
            out.WriteF32At(static_cast<float>(v), n, c, i2, i3);
          }
        }
      }
    }
  }
  return true;
}

bool ExecBatchNorm2D(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const Tensor* weight = out.inputs[1];
  const Tensor* bias = out.inputs[2];
  const Tensor& mean = *out.inputs[3];
  const Tensor& var = *out.inputs[4];
  const float eps = out.params.f[0];

  const int64_t N = in.shape[0];
  const int64_t C = in.shape[1];
  const int64_t H = in.shape[2];
  const int64_t W = in.shape[3];

  for (int64_t c = 0; c < C; ++c) {
    const double m = mean.ReadF32At(c);
    const double inv_std = 1.0 / std::sqrt(static_cast<double>(var.ReadF32At(c)) + eps);
    const double w = weight ? weight->ReadF32At(c) : 1.0;
    const double b = bias ? bias->ReadF32At(c) : 0.0;
    const double scale = inv_std * w;
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t x = 0; x < W; ++x) {
          const double v = (in.ReadF32At(n, c, h, x) - m) * scale + b;
          out.WriteF32At(static_cast<float>(v), n, c, h, x);
        }
      }
    }
  }
  return true;
}

bool ExecMatMul(Tensor& out) {
  const Tensor& a = *out.inputs[0];
  const Tensor& b = *out.inputs[1];
  const int64_t M = a.shape[a.ndim - 2];
  const int64_t K = a.shape[a.ndim - 1];
  const int64_t N = b.shape[b.ndim - 1];

  const int64_t b0 = out.ndim >= 3 ? out.shape[0] : 1;
  const int64_t b1 = out.ndim >= 4 ? out.shape[1] : 1;

  auto get_a = [&](int64_t i0, int64_t i1, int64_t m, int64_t k) -> float {
    if (a.ndim == 2) return a.ReadF32At(m, k);
    if (a.ndim == 3) {
      const int64_t bi = (out.ndim == 3) ? i0 : i1;
      return a.ReadF32At(a.shape[0] == 1 ? 0 : bi, m, k);
    }
    return a.ReadF32At(a.shape[0] == 1 ? 0 : i0, a.shape[1] == 1 ? 0 : i1, m, k);
  };
  auto get_b = [&](int64_t i0, int64_t i1, int64_t k, int64_t n) -> float {
    if (b.ndim == 2) return b.ReadF32At(k, n);
    if (b.ndim == 3) {
      const int64_t bi = (out.ndim == 3) ? i0 : i1;
      return b.ReadF32At(b.shape[0] == 1 ? 0 : bi, k, n);
    }
    return b.ReadF32At(b.shape[0] == 1 ? 0 : i0, b.shape[1] == 1 ? 0 : i1, k, n);
  };
  auto set_out = [&](int64_t i0, int64_t i1, int64_t m, int64_t n, float v) {
    if (out.ndim == 2) out.WriteF32At(v, m, n);
    else if (out.ndim == 3) out.WriteF32At(v, i0, m, n);
    else out.WriteF32At(v, i0, i1, m, n);
  };

  for (int64_t i0 = 0; i0 < b0; ++i0) {
    for (int64_t i1 = 0; i1 < b1; ++i1) {
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            acc += static_cast<double>(get_a(i0, i1, m, k)) *
                   static_cast<double>(get_b(i0, i1, k, n));
          }
          set_out(i0, i1, m, n, static_cast<float>(acc));
        }
      }
    }
  }
  return true;
}

bool ExecLinear(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];  // [Out, In]
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;

  const int64_t Out = w.shape[0];
  const int64_t In = w.shape[1];
  const int last = static_cast<int>(x.ndim) - 1;

  int64_t outer[4] = {1, 1, 1, 1};
  for (int d = 0; d < last; ++d) outer[d] = x.shape[d];

  int64_t c[4];
  for (c[0] = 0; c[0] < outer[0]; ++c[0]) {
    for (c[1] = 0; c[1] < outer[1]; ++c[1]) {
      for (c[2] = 0; c[2] < outer[2]; ++c[2]) {
        for (c[3] = 0; c[3] < outer[3]; ++c[3]) {
          int64_t xc[4] = {c[0], c[1], c[2], c[3]};
          int64_t oc[4] = {c[0], c[1], c[2], c[3]};
          for (int64_t o = 0; o < Out; ++o) {
            double acc = b ? static_cast<double>(b->ReadF32At(o)) : 0.0;
            for (int64_t k = 0; k < In; ++k) {
              xc[last] = k;
              acc += static_cast<double>(x.ReadF32At(xc[0], xc[1], xc[2], xc[3])) *
                     static_cast<double>(w.ReadF32At(o, k));
            }
            oc[last] = o;
            out.WriteF32At(static_cast<float>(acc), oc[0], oc[1], oc[2], oc[3]);
          }
        }
      }
    }
  }
  return true;
}

bool ExecConv1D(Tensor& out) {
  const Tensor& x = *out.inputs[0];  // [N, Cin, L]
  const Tensor& w = *out.inputs[1];  // [Cout, Cin/G, K]
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;

  const int64_t stride = out.params.i[0];
  const int64_t pad = out.params.i[1];
  const int64_t dil = out.params.i[2];
  const int64_t groups = out.params.i[3];

  const int64_t N = x.shape[0];
  const int64_t Cin = x.shape[1];
  const int64_t Lin = x.shape[2];
  const int64_t Cout = w.shape[0];
  const int64_t K = w.shape[2];
  const int64_t Lout = out.shape[2];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t co = 0; co < cout_per_g; ++co) {
        const int64_t c_out = g * cout_per_g + co;
        const double bias_val = b ? static_cast<double>(b->ReadF32At(c_out)) : 0.0;
        for (int64_t l = 0; l < Lout; ++l) {
          double acc = bias_val;
          for (int64_t ci = 0; ci < cin_per_g; ++ci) {
            const int64_t c_in = g * cin_per_g + ci;
            for (int64_t k = 0; k < K; ++k) {
              const int64_t il = l * stride - pad + k * dil;
              if (il >= 0 && il < Lin) {
                acc += static_cast<double>(x.ReadF32At(n, c_in, il)) *
                       static_cast<double>(w.ReadF32At(c_out, ci, k));
              }
            }
          }
          out.WriteF32At(static_cast<float>(acc), n, c_out, l);
        }
      }
    }
  }
  return true;
}

bool ExecConvTranspose1D(Tensor& out) {
  const Tensor& x = *out.inputs[0];  // [N, Cin, Lin]
  const Tensor& w = *out.inputs[1];  // [Cin, Cout/G, K]
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;

  const int64_t stride = out.params.i[0];
  const int64_t pad = out.params.i[1];
  const int64_t dil = out.params.i[3];
  const int64_t groups = out.params.i[4];

  const int64_t N = x.shape[0];
  const int64_t Cin = x.shape[1];
  const int64_t Lin = x.shape[2];
  const int64_t Cout = out.shape[1];
  const int64_t Lout = out.shape[2];
  const int64_t K = w.shape[2];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  // Initialize output with bias (or zero)
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c_out = 0; c_out < Cout; ++c_out) {
      const float bv = b ? b->ReadF32At(c_out) : 0.0f;
      for (int64_t l = 0; l < Lout; ++l) {
        out.WriteF32At(bv, n, c_out, l);
      }
    }
  }

  // Scatter-accumulate
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t ci = 0; ci < cin_per_g; ++ci) {
        const int64_t c_in = g * cin_per_g + ci;
        for (int64_t il = 0; il < Lin; ++il) {
          const double xv = static_cast<double>(x.ReadF32At(n, c_in, il));
          for (int64_t co = 0; co < cout_per_g; ++co) {
            const int64_t c_out = g * cout_per_g + co;
            for (int64_t k = 0; k < K; ++k) {
              const int64_t ol = il * stride - pad + k * dil;
              if (ol >= 0 && ol < Lout) {
                const double cur = static_cast<double>(out.ReadF32At(n, c_out, ol));
                const double prod = xv * static_cast<double>(w.ReadF32At(c_in, co, k));
                out.WriteF32At(static_cast<float>(cur + prod), n, c_out, ol);
              }
            }
          }
        }
      }
    }
  }
  return true;
}

bool ExecConv2D(Tensor& out) {
  const Tensor& x = *out.inputs[0];  // [N, Cin, H, W]
  const Tensor& w = *out.inputs[1];  // [Cout, Cin/G, KH, KW]
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;

  const int64_t sh = out.params.i[0], sw = out.params.i[1];
  const int64_t ph = out.params.i[2], pw = out.params.i[3];
  const int64_t dh = out.params.i[4], dw = out.params.i[5];
  const int64_t groups = out.params.i[6];

  const int64_t N = x.shape[0], Cin = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Cout = w.shape[0], KH = w.shape[2], KW = w.shape[3];
  const int64_t Hout = out.shape[2], Wout = out.shape[3];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t co = 0; co < cout_per_g; ++co) {
        const int64_t c_out = g * cout_per_g + co;
        const double bv = b ? static_cast<double>(b->ReadF32At(c_out)) : 0.0;
        for (int64_t oh = 0; oh < Hout; ++oh) {
          for (int64_t ow = 0; ow < Wout; ++ow) {
            double acc = bv;
            for (int64_t ci = 0; ci < cin_per_g; ++ci) {
              const int64_t c_in = g * cin_per_g + ci;
              for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t ih = oh * sh - ph + kh * dh;
                if (ih < 0 || ih >= Hin) continue;
                for (int64_t kw = 0; kw < KW; ++kw) {
                  const int64_t iw = ow * sw - pw + kw * dw;
                  if (iw < 0 || iw >= Win) continue;
                  acc += static_cast<double>(x.ReadF32At(n, c_in, ih, iw)) *
                         static_cast<double>(w.ReadF32At(c_out, ci, kh, kw));
                }
              }
            }
            out.WriteF32At(static_cast<float>(acc), n, c_out, oh, ow);
          }
        }
      }
    }
  }
  return true;
}

bool ExecConvTranspose2D(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;

  const int64_t sh = out.params.i[0], sw = out.params.i[1];
  const int64_t ph = out.params.i[2], pw = out.params.i[3];
  const int64_t dh = out.params.i[6], dw = out.params.i[7];
  const int64_t groups = out.params.i[8];

  const int64_t N = x.shape[0], Cin = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Cout = out.shape[1], Hout = out.shape[2], Wout = out.shape[3];
  const int64_t KH = w.shape[2], KW = w.shape[3];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c_out = 0; c_out < Cout; ++c_out) {
      const float bv = b ? b->ReadF32At(c_out) : 0.0f;
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          out.WriteF32At(bv, n, c_out, oh, ow);
        }
      }
    }
  }

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t ci = 0; ci < cin_per_g; ++ci) {
        const int64_t c_in = g * cin_per_g + ci;
        for (int64_t ih = 0; ih < Hin; ++ih) {
          for (int64_t iw = 0; iw < Win; ++iw) {
            const double xv = static_cast<double>(x.ReadF32At(n, c_in, ih, iw));
            for (int64_t co = 0; co < cout_per_g; ++co) {
              const int64_t c_out = g * cout_per_g + co;
              for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t oh = ih * sh - ph + kh * dh;
                if (oh < 0 || oh >= Hout) continue;
                for (int64_t kw = 0; kw < KW; ++kw) {
                  const int64_t ow = iw * sw - pw + kw * dw;
                  if (ow < 0 || ow >= Wout) continue;
                  const double cur = static_cast<double>(out.ReadF32At(n, c_out, oh, ow));
                  const double prod = xv * static_cast<double>(w.ReadF32At(c_in, co, kh, kw));
                  out.WriteF32At(static_cast<float>(cur + prod), n, c_out, oh, ow);
                }
              }
            }
          }
        }
      }
    }
  }
  return true;
}

bool ExecAvgPool2D(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const int64_t kh = out.params.i[0], kw = out.params.i[1];
  const int64_t sh = out.params.i[2], sw = out.params.i[3];
  const int64_t ph = out.params.i[4], pw = out.params.i[5];

  const int64_t N = x.shape[0], C = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Hout = out.shape[2], Wout = out.shape[3];
  const double denom = static_cast<double>(kh * kw);  // PyTorch count_include_pad=True default

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          double sum = 0.0;
          for (int64_t i = 0; i < kh; ++i) {
            const int64_t ih = oh * sh - ph + i;
            if (ih < 0 || ih >= Hin) continue;
            for (int64_t j = 0; j < kw; ++j) {
              const int64_t iw = ow * sw - pw + j;
              if (iw < 0 || iw >= Win) continue;
              sum += x.ReadF32At(n, c, ih, iw);
            }
          }
          out.WriteF32At(static_cast<float>(sum / denom), n, c, oh, ow);
        }
      }
    }
  }
  return true;
}

void RunGruDirection(const Tensor& x, const Tensor& w_ih, const Tensor& w_hh, const Tensor* b_ih,
                     const Tensor* b_hh, Tensor& out, bool reverse, int64_t out_offset) {
  const int64_t B = x.shape[0];
  const int64_t T = x.shape[1];
  const int64_t I = x.shape[2];
  const int64_t H = w_hh.shape[1];

  std::vector<double> h_prev(static_cast<size_t>(H), 0.0);
  std::vector<double> gi(static_cast<size_t>(3 * H), 0.0);
  std::vector<double> gh(static_cast<size_t>(3 * H), 0.0);

  auto sigmoid = [](double v) -> double { return 1.0 / (1.0 + std::exp(-v)); };

  for (int64_t b = 0; b < B; ++b) {
    std::fill(h_prev.begin(), h_prev.end(), 0.0);
    for (int64_t step = 0; step < T; ++step) {
      const int64_t t = reverse ? (T - 1 - step) : step;
      for (int64_t g = 0; g < 3 * H; ++g) {
        double si = b_ih ? static_cast<double>(b_ih->ReadF32At(g)) : 0.0;
        for (int64_t i = 0; i < I; ++i) {
          si += static_cast<double>(w_ih.ReadF32At(g, i)) *
                static_cast<double>(x.ReadF32At(b, t, i));
        }
        gi[static_cast<size_t>(g)] = si;

        double sh = b_hh ? static_cast<double>(b_hh->ReadF32At(g)) : 0.0;
        for (int64_t j = 0; j < H; ++j) {
          sh += static_cast<double>(w_hh.ReadF32At(g, j)) * h_prev[static_cast<size_t>(j)];
        }
        gh[static_cast<size_t>(g)] = sh;
      }

      for (int64_t j = 0; j < H; ++j) {
        const size_t r_idx = static_cast<size_t>(j);
        const size_t z_idx = static_cast<size_t>(H + j);
        const size_t n_idx = static_cast<size_t>(2 * H + j);
        const double r = sigmoid(gi[r_idx] + gh[r_idx]);
        const double z = sigmoid(gi[z_idx] + gh[z_idx]);
        const double n = std::tanh(gi[n_idx] + r * gh[n_idx]);
        const double h_new = (1.0 - z) * n + z * h_prev[r_idx];
        h_prev[r_idx] = h_new;
        out.WriteF32At(static_cast<float>(h_new), b, t, out_offset + j);
      }
    }
  }
}

bool ExecGRU(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w_ih = *out.inputs[1];
  const Tensor& w_hh = *out.inputs[2];
  const Tensor* b_ih = out.inputs[3];
  const Tensor* b_hh = out.inputs[4];
  const bool bidir = (out.params.i[0] != 0);
  const int64_t H = w_hh.shape[1];

  RunGruDirection(x, w_ih, w_hh, b_ih, b_hh, out, false, 0);
  if (bidir) {
    const Tensor& w_ih_r = *out.inputs[5];
    const Tensor& w_hh_r = *out.inputs[6];
    const Tensor* b_ih_r = out.inputs[7];
    const Tensor* b_hh_r = out.inputs[8];
    RunGruDirection(x, w_ih_r, w_hh_r, b_ih_r, b_hh_r, out, true, H);
  }
  return true;
}

bool ExecReduce(Tensor& out, bool is_max) {
  const Tensor& x = *out.inputs[0];
  const int64_t axis = out.params.i[0];
  const int64_t keepdims = out.params.i[1];
  const int64_t red = x.shape[axis];

  int64_t out_dims[4] = {1, 1, 1, 1};
  int64_t out_ndim = 0;
  if (keepdims) {
    for (int d = 0; d < x.ndim; ++d) out_dims[out_ndim++] = (d == axis) ? 1 : x.shape[d];
  } else {
    for (int d = 0; d < x.ndim; ++d) {
      if (d != axis) out_dims[out_ndim++] = x.shape[d];
    }
  }
  (void)out_ndim;

  // Iterate input coordinates; map to output coordinates by dropping axis (or pinning to 0).
  int64_t total = 1;
  for (int d = 0; d < x.ndim; ++d) total *= x.shape[d];
  int64_t strides[4] = {0, 0, 0, 0};
  {
    int64_t acc = 1;
    for (int d = x.ndim - 1; d >= 0; --d) {
      strides[d] = acc;
      acc *= x.shape[d];
    }
  }
  const float* xp = x.data_as<float>();
  float* op = out.data_as<float>();

  // Zero/one-fill outputs first (only valid because arena tensors are contiguous here).
  const int64_t out_total = [&] {
    int64_t t = 1;
    for (int d = 0; d < out.ndim; ++d) t *= out.shape[d];
    return t;
  }();
  for (int64_t i = 0; i < out_total; ++i) {
    op[i] = is_max ? -std::numeric_limits<float>::infinity() : 0.0f;
  }

  for (int64_t idx = 0; idx < total; ++idx) {
    int64_t coord[4] = {0, 0, 0, 0};
    int64_t rem = idx;
    for (int d = 0; d < x.ndim; ++d) {
      coord[d] = rem / strides[d];
      rem -= coord[d] * strides[d];
    }
    int64_t ocoord[4] = {0, 0, 0, 0};
    int od = 0;
    for (int d = 0; d < x.ndim; ++d) {
      if (d == axis) {
        if (keepdims) ocoord[od++] = 0;
      } else {
        ocoord[od++] = coord[d];
      }
    }
    int64_t oidx = 0;
    {
      int64_t acc = 1;
      for (int d = out.ndim - 1; d >= 0; --d) {
        oidx += ocoord[d] * acc;
        acc *= out.shape[d];
      }
    }
    const float v = xp[idx];
    if (is_max) {
      if (v > op[oidx]) op[oidx] = v;
    } else {
      op[oidx] += v;
    }
  }
  if (!is_max && red > 0) {
    for (int64_t i = 0; i < out_total; ++i) op[i] /= static_cast<float>(red);
  }
  return true;
}

bool ExecGLU(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const int64_t axis = out.params.i[0];
  const int64_t dims[4] = {x.ndim > 0 ? x.shape[0] : 1, x.ndim > 1 ? x.shape[1] : 1,
                           x.ndim > 2 ? x.shape[2] : 1, x.ndim > 3 ? x.shape[3] : 1};
  const int64_t half = dims[axis] / 2;
  ForEachElement(out, [&](const int64_t c[4]) {
    int64_t a[4] = {c[0], c[1], c[2], c[3]};
    int64_t b[4] = {c[0], c[1], c[2], c[3]};
    a[axis] = c[axis];
    b[axis] = c[axis] + half;
    const float gate = 1.0f / (1.0f + std::exp(-x.ReadF32At(b[0], b[1], b[2], b[3])));
    out.WriteF32At(x.ReadF32At(a[0], a[1], a[2], a[3]) * gate, c[0], c[1], c[2], c[3]);
  });
  return true;
}

bool ExecMaxPool2D(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const int64_t kh = out.params.i[0], kw = out.params.i[1];
  const int64_t sh = out.params.i[2], sw = out.params.i[3];
  const int64_t ph = out.params.i[4], pw = out.params.i[5];

  const int64_t N = x.shape[0], C = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Hout = out.shape[2], Wout = out.shape[3];
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          float best = neg_inf;
          for (int64_t i = 0; i < kh; ++i) {
            const int64_t ih = oh * sh - ph + i;
            if (ih < 0 || ih >= Hin) continue;
            for (int64_t j = 0; j < kw; ++j) {
              const int64_t iw = ow * sw - pw + j;
              if (iw < 0 || iw >= Win) continue;
              best = std::max(best, x.ReadF32At(n, c, ih, iw));
            }
          }
          out.WriteF32At(best, n, c, oh, ow);
        }
      }
    }
  }
  return true;
}

}  // namespace

bool CpuRefBackend::SupportsOp(OpType op) const {
  return op != OpType::None;
}

bool CpuRefBackend::ExecuteOp(Tensor& out) {
  switch (out.op) {
    case OpType::None:
    case OpType::ViewReshape:
    case OpType::ViewTranspose:
    case OpType::ViewSlice:
      return true;
    case OpType::Contiguous: return ExecContiguous(out);
    case OpType::Cast: return ExecCast(out);
    case OpType::Concat: return ExecConcat(out);
    case OpType::Flip: return ExecFlip(out);
    case OpType::Pad: return ExecPad(out);
    case OpType::UpsampleNearest1D: return ExecUpsampleNearest1D(out);
    case OpType::Embedding: return ExecEmbedding(out);
    case OpType::Add:
    case OpType::Sub:
    case OpType::Mul:
    case OpType::Div:
      return ExecBinary(out, out.op);
    case OpType::Scale:
    case OpType::Exp:
    case OpType::Log:
    case OpType::Clamp:
    case OpType::ReLU:
    case OpType::LeakyReLU:
    case OpType::GELU:
    case OpType::SiLU:
    case OpType::Sigmoid:
    case OpType::Tanh:
      return ExecUnary(out, out.op);
    case OpType::Softmax: return ExecSoftmax(out);
    case OpType::LayerNorm: return ExecLayerNorm(out);
    case OpType::GroupNorm: return ExecGroupNorm(out);
    case OpType::BatchNorm2D: return ExecBatchNorm2D(out);
    case OpType::MatMul: return ExecMatMul(out);
    case OpType::Linear: return ExecLinear(out);
    case OpType::Conv1D: return ExecConv1D(out);
    case OpType::ConvTranspose1D: return ExecConvTranspose1D(out);
    case OpType::Conv2D: return ExecConv2D(out);
    case OpType::ConvTranspose2D: return ExecConvTranspose2D(out);
    case OpType::AvgPool2D: return ExecAvgPool2D(out);
    case OpType::MaxPool2D: return ExecMaxPool2D(out);
    case OpType::ReduceMax: return ExecReduce(out, true);
    case OpType::ReduceMean: return ExecReduce(out, false);
    case OpType::GLU: return ExecGLU(out);
    case OpType::GRU: return ExecGRU(out);
    default:
      return false;
  }
}

}  // namespace rvc::rt
