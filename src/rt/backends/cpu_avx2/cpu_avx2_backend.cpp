#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define RVC_HAS_AVX2_INTRINSICS 1
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace rvc::rt {

namespace {

#ifdef RVC_HAS_AVX2_INTRINSICS
inline float HSum256(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

inline float DotAvx2(const float* a, const float* b, int64_t n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
  }
  acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  float sum = HSum256(acc0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline void FmaddScaleAvx2(float* dst, const float* src, float w, int64_t n) {
  const __m256 vw = _mm256_set1_ps(w);
  int64_t i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_ps(dst + i,
                     _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vw, _mm256_loadu_ps(dst + i)));
    _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8), vw,
                                                  _mm256_loadu_ps(dst + i + 8)));
    _mm256_storeu_ps(dst + i + 16, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 16), vw,
                                                   _mm256_loadu_ps(dst + i + 16)));
    _mm256_storeu_ps(dst + i + 24, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 24), vw,
                                                   _mm256_loadu_ps(dst + i + 24)));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i,
                     _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vw, _mm256_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] += src[i] * w;
}
#else
inline float DotAvx2(const float* a, const float* b, int64_t n) {
  float s = 0.0f;
  for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
inline void FmaddScaleAvx2(float* dst, const float* src, float w, int64_t n) {
  for (int64_t i = 0; i < n; ++i) dst[i] += src[i] * w;
}
#endif

bool IsContigF32(const Tensor& t) {
  return t.dtype == DType::F32 && t.is_contiguous();
}

void CopyToContiguousF32(const Tensor& src, std::vector<float>* dst) {
  const int64_t total = src.numel();
  dst->resize(static_cast<size_t>(total));
  if (IsContigF32(src)) {
    std::memcpy(dst->data(), src.data_as<float>(), static_cast<size_t>(total) * sizeof(float));
    return;
  }
  const int64_t d0 = src.ndim >= 1 ? src.shape[0] : 1;
  const int64_t d1 = src.ndim >= 2 ? src.shape[1] : 1;
  const int64_t d2 = src.ndim >= 3 ? src.shape[2] : 1;
  const int64_t d3 = src.ndim >= 4 ? src.shape[3] : 1;
  size_t idx = 0;
  for (int64_t i0 = 0; i0 < d0; ++i0)
    for (int64_t i1 = 0; i1 < d1; ++i1)
      for (int64_t i2 = 0; i2 < d2; ++i2)
        for (int64_t i3 = 0; i3 < d3; ++i3)
          (*dst)[idx++] = src.ReadF32At(i0, i1, i2, i3);
}

bool ExecLinearFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];  // [Out, In]
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  if (!IsContigF32(out) || !IsContigF32(w) || (b && !IsContigF32(*b))) return false;

  std::vector<float> x_tmp;
  const float* x_ptr = nullptr;
  if (IsContigF32(x)) {
    x_ptr = x.data_as<float>();
  } else {
    CopyToContiguousF32(x, &x_tmp);
    x_ptr = x_tmp.data();
  }

  const int64_t Out = w.shape[0];
  const int64_t In = w.shape[1];
  const int64_t M = x.numel() / In;
  const float* w_ptr = w.data_as<float>();
  const float* b_ptr = b ? b->data_as<float>() : nullptr;
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t mo = 0; mo < M * Out; ++mo) {
    const int64_t m = mo / Out;
    const int64_t o = mo % Out;
    const float bias = b_ptr ? b_ptr[o] : 0.0f;
    out_ptr[mo] = bias + DotAvx2(x_ptr + m * In, w_ptr + o * In, In);
  }
  return true;
}

bool ExecMatMulFast(Tensor& out) {
  const Tensor& a = *out.inputs[0];
  const Tensor& b = *out.inputs[1];
  if (!IsContigF32(out)) return false;

  std::vector<float> a_buf, b_buf;
  const float* a_ptr = nullptr;
  const float* b_ptr = nullptr;
  if (IsContigF32(a)) {
    a_ptr = a.data_as<float>();
  } else {
    CopyToContiguousF32(a, &a_buf);
    a_ptr = a_buf.data();
  }
  if (IsContigF32(b)) {
    b_ptr = b.data_as<float>();
  } else {
    CopyToContiguousF32(b, &b_buf);
    b_ptr = b_buf.data();
  }

  const int64_t M = a.shape[a.ndim - 2];
  const int64_t K = a.shape[a.ndim - 1];
  const int64_t N = b.shape[b.ndim - 1];
  const int64_t b0 = out.ndim >= 3 ? out.shape[0] : 1;
  const int64_t b1 = out.ndim >= 4 ? out.shape[1] : 1;
  const int64_t total_batches = b0 * b1;

  auto batch_offset = [](const Tensor& t, int64_t i0, int64_t i1, uint8_t out_nd,
                         int64_t mat_elems) -> int64_t {
    if (t.ndim == 2) return 0;
    if (t.ndim == 3) {
      const int64_t bi = (out_nd == 3) ? i0 : i1;
      return (t.shape[0] == 1 ? 0 : bi) * mat_elems;
    }
    const int64_t d0 = t.shape[0] == 1 ? 0 : i0;
    const int64_t d1 = t.shape[1] == 1 ? 0 : i1;
    return (d0 * t.shape[1] + d1) * mat_elems;
  };

  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t bm = 0; bm < total_batches * M; ++bm) {
    const int64_t batch = bm / M;
    const int64_t m = bm % M;
    const int64_t i0 = batch / b1;
    const int64_t i1 = batch % b1;

    const float* a_row = a_ptr + batch_offset(a, i0, i1, out.ndim, M * K) + m * K;
    const float* b_mat = b_ptr + batch_offset(b, i0, i1, out.ndim, K * N);
    float* c_row = out_ptr + (batch * M + m) * N;
    std::memset(c_row, 0, static_cast<size_t>(N) * sizeof(float));

    for (int64_t k = 0; k < K; ++k) {
      FmaddScaleAvx2(c_row, b_mat + k * N, a_row[k], N);
    }
  }
  return true;
}

bool ExecConv1DFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  if (!IsContigF32(out) || !IsContigF32(w) || (b && !IsContigF32(*b))) return false;

  std::vector<float> x_tmp;
  const float* x_ptr = nullptr;
  if (IsContigF32(x)) {
    x_ptr = x.data_as<float>();
  } else {
    CopyToContiguousF32(x, &x_tmp);
    x_ptr = x_tmp.data();
  }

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

  const float* w_ptr = w.data_as<float>();
  const float* b_ptr = b ? b->data_as<float>() : nullptr;
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t nc = 0; nc < N * Cout; ++nc) {
    const int64_t n = nc / Cout;
    const int64_t c_out = nc % Cout;
    const int64_t g = c_out / cout_per_g;
    float* dst = out_ptr + (n * Cout + c_out) * Lout;
    const float bias = b_ptr ? b_ptr[c_out] : 0.0f;
    std::fill(dst, dst + Lout, bias);

    if (stride == 1) {
      for (int64_t ci = 0; ci < cin_per_g; ++ci) {
        const float* in_ch = x_ptr + (n * Cin + g * cin_per_g + ci) * Lin;
        const float* w_ch = w_ptr + (c_out * cin_per_g + ci) * K;
        for (int64_t k = 0; k < K; ++k) {
          const int64_t shift = k * dil - pad;
          const int64_t l_start = std::max<int64_t>(0, -shift);
          const int64_t l_end = std::min<int64_t>(Lout, Lin - shift);
          if (l_start < l_end) {
            FmaddScaleAvx2(dst + l_start, in_ch + l_start + shift, w_ch[k], l_end - l_start);
          }
        }
      }
    } else {
      for (int64_t ci = 0; ci < cin_per_g; ++ci) {
        const float* in_ch = x_ptr + (n * Cin + g * cin_per_g + ci) * Lin;
        const float* w_ch = w_ptr + (c_out * cin_per_g + ci) * K;
        for (int64_t k = 0; k < K; ++k) {
          const float wk = w_ch[k];
          const int64_t k_off = k * dil - pad;
          for (int64_t l = 0; l < Lout; ++l) {
            const int64_t il = l * stride + k_off;
            if (il >= 0 && il < Lin) dst[l] += in_ch[il] * wk;
          }
        }
      }
    }
  }
  return true;
}

bool ExecConvTranspose1DFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  if (!IsContigF32(out) || !IsContigF32(x) || !IsContigF32(w) || (b && !IsContigF32(*b))) {
    return false;
  }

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

  const float* x_ptr = x.data_as<float>();
  const float* w_ptr = w.data_as<float>();
  const float* b_ptr = b ? b->data_as<float>() : nullptr;
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t nc = 0; nc < N * Cout; ++nc) {
    const int64_t n = nc / Cout;
    const int64_t c_out = nc % Cout;
    const int64_t g = c_out / cout_per_g;
    const int64_t co = c_out % cout_per_g;

    float* dst = out_ptr + (n * Cout + c_out) * Lout;
    const float bias = b_ptr ? b_ptr[c_out] : 0.0f;
    std::fill(dst, dst + Lout, bias);

    for (int64_t ci = 0; ci < cin_per_g; ++ci) {
      const int64_t c_in = g * cin_per_g + ci;
      const float* in_ch = x_ptr + (n * Cin + c_in) * Lin;
      const float* w_ch = w_ptr + (c_in * cout_per_g + co) * K;
      if (dil == 1) {
        for (int64_t il = 0; il < Lin; ++il) {
          const float xv = in_ch[il];
          const int64_t base = il * stride - pad;
          const int64_t k_start = std::max<int64_t>(0, -base);
          const int64_t k_end = std::min<int64_t>(K, Lout - base);
          if (k_start < k_end) {
            FmaddScaleAvx2(dst + base + k_start, w_ch + k_start, xv, k_end - k_start);
          }
        }
      } else {
        for (int64_t il = 0; il < Lin; ++il) {
          const float xv = in_ch[il];
          const int64_t base = il * stride - pad;
          for (int64_t k = 0; k < K; ++k) {
            const int64_t ol = base + k * dil;
            if (ol >= 0 && ol < Lout) dst[ol] += xv * w_ch[k];
          }
        }
      }
    }
  }
  return true;
}

bool ExecConv2DFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  if (!IsContigF32(out) || !IsContigF32(x) || !IsContigF32(w) || (b && !IsContigF32(*b))) {
    return false;
  }

  const int64_t sh = out.params.i[0], sw = out.params.i[1];
  const int64_t ph = out.params.i[2], pw = out.params.i[3];
  const int64_t dh = out.params.i[4], dw = out.params.i[5];
  const int64_t groups = out.params.i[6];

  const int64_t N = x.shape[0], Cin = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Cout = w.shape[0], KH = w.shape[2], KW = w.shape[3];
  const int64_t Hout = out.shape[2], Wout = out.shape[3];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  const float* x_ptr = x.data_as<float>();
  const float* w_ptr = w.data_as<float>();
  const float* b_ptr = b ? b->data_as<float>() : nullptr;
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t nc = 0; nc < N * Cout; ++nc) {
    const int64_t n = nc / Cout;
    const int64_t c_out = nc % Cout;
    const int64_t g = c_out / cout_per_g;
    float* dst_ch = out_ptr + (n * Cout + c_out) * Hout * Wout;
    const float bias = b_ptr ? b_ptr[c_out] : 0.0f;
    std::fill(dst_ch, dst_ch + Hout * Wout, bias);

    for (int64_t ci = 0; ci < cin_per_g; ++ci) {
      const float* in_ch = x_ptr + (n * Cin + g * cin_per_g + ci) * Hin * Win;
      const float* w_ch = w_ptr + (c_out * cin_per_g + ci) * KH * KW;
      for (int64_t kh = 0; kh < KH; ++kh) {
        for (int64_t kw = 0; kw < KW; ++kw) {
          const float wval = w_ch[kh * KW + kw];
          const int64_t h_shift = kh * dh - ph;
          const int64_t w_shift = kw * dw - pw;
          for (int64_t oh = 0; oh < Hout; ++oh) {
            const int64_t ih = oh * sh + h_shift;
            if (ih < 0 || ih >= Hin) continue;
            float* dst_row = dst_ch + oh * Wout;
            const float* src_row = in_ch + ih * Win;
            if (sw == 1) {
              const int64_t ow_start = std::max<int64_t>(0, -w_shift);
              const int64_t ow_end = std::min<int64_t>(Wout, Win - w_shift);
              if (ow_start < ow_end) {
                FmaddScaleAvx2(dst_row + ow_start, src_row + ow_start + w_shift, wval,
                               ow_end - ow_start);
              }
            } else {
              for (int64_t ow = 0; ow < Wout; ++ow) {
                const int64_t iw = ow * sw + w_shift;
                if (iw >= 0 && iw < Win) dst_row[ow] += src_row[iw] * wval;
              }
            }
          }
        }
      }
    }
  }
  return true;
}

bool ExecConvTranspose2DFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w = *out.inputs[1];
  const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
  if (!IsContigF32(out) || !IsContigF32(x) || !IsContigF32(w) || (b && !IsContigF32(*b))) {
    return false;
  }

  const int64_t sh = out.params.i[0], sw = out.params.i[1];
  const int64_t ph = out.params.i[2], pw = out.params.i[3];
  const int64_t dh = out.params.i[6], dw = out.params.i[7];
  const int64_t groups = out.params.i[8];

  const int64_t N = x.shape[0], Cin = x.shape[1], Hin = x.shape[2], Win = x.shape[3];
  const int64_t Cout = out.shape[1], Hout = out.shape[2], Wout = out.shape[3];
  const int64_t KH = w.shape[2], KW = w.shape[3];
  const int64_t cin_per_g = Cin / groups;
  const int64_t cout_per_g = Cout / groups;

  const float* x_ptr = x.data_as<float>();
  const float* w_ptr = w.data_as<float>();
  const float* b_ptr = b ? b->data_as<float>() : nullptr;
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t nc = 0; nc < N * Cout; ++nc) {
    const int64_t n = nc / Cout;
    const int64_t c_out = nc % Cout;
    const int64_t g = c_out / cout_per_g;
    const int64_t co = c_out % cout_per_g;

    float* dst_ch = out_ptr + (n * Cout + c_out) * Hout * Wout;
    const float bias = b_ptr ? b_ptr[c_out] : 0.0f;
    std::fill(dst_ch, dst_ch + Hout * Wout, bias);

    for (int64_t ci = 0; ci < cin_per_g; ++ci) {
      const int64_t c_in = g * cin_per_g + ci;
      const float* in_ch = x_ptr + (n * Cin + c_in) * Hin * Win;
      const float* w_ch = w_ptr + (c_in * cout_per_g + co) * KH * KW;
      for (int64_t ih = 0; ih < Hin; ++ih) {
        const float* in_row = in_ch + ih * Win;
        for (int64_t kh = 0; kh < KH; ++kh) {
          const int64_t oh = ih * sh - ph + kh * dh;
          if (oh < 0 || oh >= Hout) continue;
          float* dst_row = dst_ch + oh * Wout;
          const float* w_row = w_ch + kh * KW;
          for (int64_t iw = 0; iw < Win; ++iw) {
            const float xv = in_row[iw];
            for (int64_t kw = 0; kw < KW; ++kw) {
              const int64_t ow = iw * sw - pw + kw * dw;
              if (ow >= 0 && ow < Wout) dst_row[ow] += xv * w_row[kw];
            }
          }
        }
      }
    }
  }
  return true;
}

void RunGruDirFast(const float* x_ptr, int64_t B, int64_t T, int64_t I, int64_t H,
                   const float* w_ih, const float* w_hh, const float* b_ih, const float* b_hh,
                   float* out_ptr, int64_t out_stride, bool reverse, int64_t out_offset) {
  std::vector<float> h_prev(static_cast<size_t>(H), 0.0f);
  std::vector<float> gi(static_cast<size_t>(3 * H), 0.0f);
  std::vector<float> gh(static_cast<size_t>(3 * H), 0.0f);

  for (int64_t b = 0; b < B; ++b) {
    std::fill(h_prev.begin(), h_prev.end(), 0.0f);
    for (int64_t step = 0; step < T; ++step) {
      const int64_t t = reverse ? (T - 1 - step) : step;
      const float* xt = x_ptr + (b * T + t) * I;

      for (int64_t g = 0; g < 3 * H; ++g) {
        gi[static_cast<size_t>(g)] =
            (b_ih ? b_ih[g] : 0.0f) + DotAvx2(w_ih + g * I, xt, I);
        gh[static_cast<size_t>(g)] =
            (b_hh ? b_hh[g] : 0.0f) + DotAvx2(w_hh + g * H, h_prev.data(), H);
      }

      float* out_t = out_ptr + (b * T + t) * out_stride + out_offset;
      for (int64_t j = 0; j < H; ++j) {
        const size_t ri = static_cast<size_t>(j);
        const size_t zi = static_cast<size_t>(H + j);
        const size_t ni = static_cast<size_t>(2 * H + j);
        const float r = 1.0f / (1.0f + std::exp(-(gi[ri] + gh[ri])));
        const float z = 1.0f / (1.0f + std::exp(-(gi[zi] + gh[zi])));
        const float n = std::tanh(gi[ni] + r * gh[ni]);
        const float h_new = (1.0f - z) * n + z * h_prev[ri];
        h_prev[ri] = h_new;
        out_t[j] = h_new;
      }
    }
  }
}

bool ExecGRUFast(Tensor& out) {
  const Tensor& x = *out.inputs[0];
  const Tensor& w_ih = *out.inputs[1];
  const Tensor& w_hh = *out.inputs[2];
  const Tensor* b_ih = out.inputs[3];
  const Tensor* b_hh = out.inputs[4];
  const bool bidir = (out.params.i[0] != 0);
  if (!IsContigF32(out) || !IsContigF32(x) || !IsContigF32(w_ih) || !IsContigF32(w_hh)) {
    return false;
  }

  const int64_t B = x.shape[0], T = x.shape[1], I = x.shape[2], H = w_hh.shape[1];
  const int64_t out_stride = out.shape[2];
  const float* x_ptr = x.data_as<float>();
  float* out_ptr = out.data_as<float>();

  if (!bidir) {
    RunGruDirFast(x_ptr, B, T, I, H, w_ih.data_as<float>(), w_hh.data_as<float>(),
                  b_ih ? b_ih->data_as<float>() : nullptr, b_hh ? b_hh->data_as<float>() : nullptr,
                  out_ptr, out_stride, false, 0);
  } else {
    const Tensor& w_ih_r = *out.inputs[5];
    const Tensor& w_hh_r = *out.inputs[6];
    const Tensor* b_ih_r = out.inputs[7];
    const Tensor* b_hh_r = out.inputs[8];
#pragma omp parallel sections
    {
#pragma omp section
      RunGruDirFast(x_ptr, B, T, I, H, w_ih.data_as<float>(), w_hh.data_as<float>(),
                    b_ih ? b_ih->data_as<float>() : nullptr,
                    b_hh ? b_hh->data_as<float>() : nullptr, out_ptr, out_stride, false, 0);
#pragma omp section
      RunGruDirFast(x_ptr, B, T, I, H, w_ih_r.data_as<float>(), w_hh_r.data_as<float>(),
                    b_ih_r ? b_ih_r->data_as<float>() : nullptr,
                    b_hh_r ? b_hh_r->data_as<float>() : nullptr, out_ptr, out_stride, true, H);
    }
  }
  return true;
}

bool ExecBatchNorm2DFast(Tensor& out) {
  const Tensor& in = *out.inputs[0];
  const Tensor* weight = out.inputs[1];
  const Tensor* bias = out.inputs[2];
  const Tensor& mean = *out.inputs[3];
  const Tensor& var = *out.inputs[4];
  if (!IsContigF32(out) || !IsContigF32(in)) return false;

  const float eps = out.params.f[0];
  const int64_t N = in.shape[0], C = in.shape[1], HW = in.shape[2] * in.shape[3];
  const float* in_ptr = in.data_as<float>();
  float* out_ptr = out.data_as<float>();

#pragma omp parallel for schedule(static)
  for (int64_t nc = 0; nc < N * C; ++nc) {
    const int64_t c = nc % C;
    const float m = mean.ReadF32At(c);
    const float scale = (weight ? weight->ReadF32At(c) : 1.0f) /
                        std::sqrt(var.ReadF32At(c) + eps);
    const float b = (bias ? bias->ReadF32At(c) : 0.0f) - m * scale;
    const float* src = in_ptr + nc * HW;
    float* dst = out_ptr + nc * HW;
    for (int64_t i = 0; i < HW; ++i) dst[i] = src[i] * scale + b;
  }
  return true;
}

bool ExecUnaryFast(Tensor& out, OpType op) {
  const Tensor& in = *out.inputs[0];
  if (!IsContigF32(out) || !IsContigF32(in)) return false;
  const int64_t n = out.numel();
  const float* src = in.data_as<float>();
  float* dst = out.data_as<float>();
  const float p0 = out.params.f[0];
  const float p1 = out.params.f[1];
  constexpr float kInvSqrt2 = 0.70710678118654752440f;

#pragma omp parallel for schedule(static) if (n >= 16384)
  for (int64_t i = 0; i < n; ++i) {
    const float x = src[i];
    switch (op) {
      case OpType::ReLU: dst[i] = x > 0.0f ? x : 0.0f; break;
      case OpType::LeakyReLU: dst[i] = x > 0.0f ? x : x * p0; break;
      case OpType::GELU: dst[i] = 0.5f * x * (1.0f + std::erff(x * kInvSqrt2)); break;
      case OpType::SiLU: dst[i] = x / (1.0f + std::exp(-x)); break;
      case OpType::Sigmoid: dst[i] = 1.0f / (1.0f + std::exp(-x)); break;
      case OpType::Tanh: dst[i] = std::tanh(x); break;
      case OpType::Scale: dst[i] = x * p0; break;
      case OpType::Exp: dst[i] = std::exp(x); break;
      case OpType::Log: dst[i] = std::log(x); break;
      case OpType::Clamp: dst[i] = std::clamp(x, p0, p1); break;
      default: dst[i] = x; break;
    }
  }
  return true;
}

bool ExecSameShapeBinaryFast(Tensor& out, OpType op) {
  const Tensor& a = *out.inputs[0];
  const Tensor& b = *out.inputs[1];
  if (!IsContigF32(out) || !IsContigF32(a) || !IsContigF32(b)) return false;
  if (a.ndim != b.ndim) return false;
  for (int d = 0; d < a.ndim; ++d) {
    if (a.shape[d] != b.shape[d]) return false;
  }
  const int64_t n = out.numel();
  const float* pa = a.data_as<float>();
  const float* pb = b.data_as<float>();
  float* po = out.data_as<float>();

#pragma omp parallel for schedule(static) if (n >= 16384)
  for (int64_t i = 0; i < n; ++i) {
    switch (op) {
      case OpType::Add: po[i] = pa[i] + pb[i]; break;
      case OpType::Sub: po[i] = pa[i] - pb[i]; break;
      case OpType::Mul: po[i] = pa[i] * pb[i]; break;
      case OpType::Div: po[i] = pa[i] / pb[i]; break;
      default: break;
    }
  }
  return true;
}

}  // namespace

bool CpuAvx2Backend::IsAvailable() {
#if defined(RVC_HAS_AVX2_INTRINSICS)
#  if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#  else
  return true;
#  endif
#else
  return false;
#endif
}

bool CpuAvx2Backend::SupportsOp(OpType op) const {
  return ref_.SupportsOp(op);
}

bool CpuAvx2Backend::ExecuteOp(Tensor& out) {
  switch (out.op) {
    case OpType::None:
    case OpType::ViewReshape:
    case OpType::ViewTranspose:
    case OpType::ViewSlice:
      return true;
    case OpType::Linear:
      if (ExecLinearFast(out)) return true;
      break;
    case OpType::MatMul:
      if (ExecMatMulFast(out)) return true;
      break;
    case OpType::Conv1D:
      if (ExecConv1DFast(out)) return true;
      break;
    case OpType::ConvTranspose1D:
      if (ExecConvTranspose1DFast(out)) return true;
      break;
    case OpType::Conv2D:
      if (ExecConv2DFast(out)) return true;
      break;
    case OpType::ConvTranspose2D:
      if (ExecConvTranspose2DFast(out)) return true;
      break;
    case OpType::GRU:
      if (ExecGRUFast(out)) return true;
      break;
    case OpType::BatchNorm2D:
      if (ExecBatchNorm2DFast(out)) return true;
      break;
    case OpType::Add:
    case OpType::Sub:
    case OpType::Mul:
    case OpType::Div:
      if (ExecSameShapeBinaryFast(out, out.op)) return true;
      break;
    case OpType::ReLU:
    case OpType::LeakyReLU:
    case OpType::GELU:
    case OpType::SiLU:
    case OpType::Sigmoid:
    case OpType::Tanh:
    case OpType::Scale:
    case OpType::Exp:
    case OpType::Log:
    case OpType::Clamp:
      if (ExecUnaryFast(out, out.op)) return true;
      break;
    default:
      break;
  }
  return ref_.ExecuteOp(out);
}

}  // namespace rvc::rt
