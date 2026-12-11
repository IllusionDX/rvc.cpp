#include "rt/backends/gpu_cuda/cuda_backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define RVC_CUDA_PLATFORM 1
#elif defined(__linux__)
#  include <dlfcn.h>
#  define RVC_CUDA_PLATFORM 1
#endif

namespace rvc::rt {

#ifdef RVC_CUDA_PLATFORM

namespace {

// Minimal CUDA Driver API / NVRTC / cuBLAS ABI definitions (no build-time CUDA headers needed).
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using nvrtcResult = int;
using nvrtcProgram = void*;
using cublasStatus_t = int;
using cublasHandle_t = void*;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr nvrtcResult NVRTC_SUCCESS = 0;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
constexpr int CUBLAS_OP_N = 0;
constexpr int CUBLAS_OP_T = 1;

#if defined(_WIN32)
using LibHandle = HMODULE;
LibHandle OpenLib(const char* name) { return LoadLibraryA(name); }
void CloseLib(LibHandle h) { if (h) FreeLibrary(h); }
void* GetSym(LibHandle h, const char* name) {
  return h ? reinterpret_cast<void*>(GetProcAddress(h, name)) : nullptr;
}
#else
using LibHandle = void*;
LibHandle OpenLib(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
void CloseLib(LibHandle h) { if (h) dlclose(h); }
void* GetSym(LibHandle h, const char* name) { return h ? dlsym(h, name) : nullptr; }
#endif

LibHandle OpenFirstLib(const std::vector<const char*>& names) {
  for (const char* n : names) {
    if (LibHandle h = OpenLib(n)) return h;
  }
  return nullptr;
}

struct CudaApi {
  LibHandle lib_cuda = nullptr;
  LibHandle lib_nvrtc = nullptr;
  LibHandle lib_cublas = nullptr;

  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuDeviceGetCount)(int*) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
  CUresult (*cuCtxDestroy)(CUcontext) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
  CUresult (*cuStreamDestroy)(CUstream) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
  CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
  CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
  CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                             unsigned, CUstream, void**, void**) = nullptr;

  nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*,
                                    const char* const*) = nullptr;
  nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
  nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
  nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
  nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;

  cublasStatus_t (*cublasCreate)(cublasHandle_t*) = nullptr;
  cublasStatus_t (*cublasDestroy)(cublasHandle_t) = nullptr;
  cublasStatus_t (*cublasSetStream)(cublasHandle_t, CUstream) = nullptr;
  cublasStatus_t (*cublasSgemm)(cublasHandle_t, int, int, int, int, int, const float*, const float*,
                                int, const float*, int, const float*, float*, int) = nullptr;
  cublasStatus_t (*cublasSgemmStridedBatched)(cublasHandle_t, int, int, int, int, int, const float*,
                                              const float*, int, long long, const float*, int,
                                              long long, const float*, float*, int, long long,
                                              int) = nullptr;

  bool Load(std::string* err = nullptr) {
#if defined(_WIN32)
    lib_cuda = OpenFirstLib({"nvcuda.dll"});
    lib_nvrtc = OpenFirstLib({"nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_110_0.dll"});
    lib_cublas = OpenFirstLib({"cublas64_12.dll", "cublas64_11.dll"});
#else
    lib_cuda = OpenFirstLib({"libcuda.so.1", "libcuda.so"});
    lib_nvrtc = OpenFirstLib({"libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"});
    lib_cublas = OpenFirstLib({"libcublas.so.12", "libcublas.so.11", "libcublas.so"});
#endif
    if (!lib_cuda || !lib_nvrtc || !lib_cublas) {
      if (err) {
        *err = "missing CUDA runtime libraries: ";
        if (!lib_cuda) *err += "driver (nvcuda.dll/libcuda) ";
        if (!lib_nvrtc) *err += "nvrtc (CUDA toolkit) ";
        if (!lib_cublas) *err += "cublas (CUDA toolkit)";
      }
      return false;
    }

    auto load_sym = [](LibHandle h, auto& fn, const char* name) -> bool {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetSym(h, name));
      return fn != nullptr;
    };

    bool ok = true;
    ok &= load_sym(lib_cuda, cuInit, "cuInit");
    ok &= load_sym(lib_cuda, cuDeviceGetCount, "cuDeviceGetCount");
    ok &= load_sym(lib_cuda, cuDeviceGet, "cuDeviceGet");
    ok &= load_sym(lib_cuda, cuCtxCreate, "cuCtxCreate_v2");
    ok &= load_sym(lib_cuda, cuCtxDestroy, "cuCtxDestroy_v2");
    ok &= load_sym(lib_cuda, cuCtxSetCurrent, "cuCtxSetCurrent");
    ok &= load_sym(lib_cuda, cuStreamCreate, "cuStreamCreate");
    ok &= load_sym(lib_cuda, cuStreamDestroy, "cuStreamDestroy_v2");
    ok &= load_sym(lib_cuda, cuStreamSynchronize, "cuStreamSynchronize");
    ok &= load_sym(lib_cuda, cuMemAlloc, "cuMemAlloc_v2");
    ok &= load_sym(lib_cuda, cuMemFree, "cuMemFree_v2");
    ok &= load_sym(lib_cuda, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    ok &= load_sym(lib_cuda, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    ok &= load_sym(lib_cuda, cuModuleLoadData, "cuModuleLoadData");
    ok &= load_sym(lib_cuda, cuModuleUnload, "cuModuleUnload");
    ok &= load_sym(lib_cuda, cuModuleGetFunction, "cuModuleGetFunction");
    ok &= load_sym(lib_cuda, cuLaunchKernel, "cuLaunchKernel");

    ok &= load_sym(lib_nvrtc, nvrtcCreateProgram, "nvrtcCreateProgram");
    ok &= load_sym(lib_nvrtc, nvrtcCompileProgram, "nvrtcCompileProgram");
    ok &= load_sym(lib_nvrtc, nvrtcGetPTXSize, "nvrtcGetPTXSize");
    ok &= load_sym(lib_nvrtc, nvrtcGetPTX, "nvrtcGetPTX");
    ok &= load_sym(lib_nvrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram");

    ok &= load_sym(lib_cublas, cublasCreate, "cublasCreate_v2");
    ok &= load_sym(lib_cublas, cublasDestroy, "cublasDestroy_v2");
    ok &= load_sym(lib_cublas, cublasSetStream, "cublasSetStream_v2");
    ok &= load_sym(lib_cublas, cublasSgemm, "cublasSgemm_v2");
    ok &= load_sym(lib_cublas, cublasSgemmStridedBatched, "cublasSgemmStridedBatched");
    return ok;
  }

  void Unload() {
    CloseLib(lib_cublas);
    CloseLib(lib_nvrtc);
    CloseLib(lib_cuda);
    lib_cublas = lib_nvrtc = lib_cuda = nullptr;
  }
};

static const char* kCudaKernelsSrc = R"CUDA(
// NVRTC does not see <math_constants.h>; define +inf ourselves.
#define RVC_INF_F __int_as_float(0x7f800000)

extern "C" {

__global__ void add_bias_2d(float* Y, const float* B, int M, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  Y[idx] += B[idx % N];
}

__global__ void conv1d_kernel(const float* X, const float* W, const float* B, float* Y,
                              int N, int Cin, int Lin, int Cout, int K, int Lout,
                              int stride, int pad, int dil, int groups, int has_bias) {
  int l = blockIdx.x * blockDim.x + threadIdx.x;
  int c_out = blockIdx.y * blockDim.y + threadIdx.y;
  int n = blockIdx.z;
  if (l >= Lout || c_out >= Cout || n >= N) return;

  int cin_per_g = Cin / groups;
  int cout_per_g = Cout / groups;
  int g = c_out / cout_per_g;
  float acc = has_bias ? B[c_out] : 0.0f;
  int in_batch = n * Cin * Lin;
  int w_base = c_out * cin_per_g * K;

  for (int ci = 0; ci < cin_per_g; ++ci) {
    const float* in_ch = X + in_batch + (g * cin_per_g + ci) * Lin;
    const float* w_ch = W + w_base + ci * K;
    for (int k = 0; k < K; ++k) {
      int il = l * stride - pad + k * dil;
      if (il >= 0 && il < Lin) acc = fmaf(in_ch[il], w_ch[k], acc);
    }
  }
  Y[(n * Cout + c_out) * Lout + l] = acc;
}

__global__ void conv_transpose1d_kernel(const float* X, const float* W, const float* B, float* Y,
                                        int N, int Cin, int Lin, int Cout, int K, int Lout,
                                        int stride, int pad, int dil, int groups, int has_bias) {
  int ol = blockIdx.x * blockDim.x + threadIdx.x;
  int c_out = blockIdx.y * blockDim.y + threadIdx.y;
  int n = blockIdx.z;
  if (ol >= Lout || c_out >= Cout || n >= N) return;

  int cin_per_g = Cin / groups;
  int cout_per_g = Cout / groups;
  int g = c_out / cout_per_g;
  int co = c_out % cout_per_g;
  float acc = has_bias ? B[c_out] : 0.0f;
  int in_batch = n * Cin * Lin;

  for (int ci = 0; ci < cin_per_g; ++ci) {
    int c_in = g * cin_per_g + ci;
    const float* in_ch = X + in_batch + c_in * Lin;
    const float* w_ch = W + (c_in * cout_per_g + co) * K;
    for (int k = 0; k < K; ++k) {
      int num = ol + pad - k * dil;
      if (num >= 0 && (num % stride) == 0) {
        int il = num / stride;
        if (il < Lin) acc = fmaf(in_ch[il], w_ch[k], acc);
      }
    }
  }
  Y[(n * Cout + c_out) * Lout + ol] = acc;
}

__global__ void conv2d_kernel(const float* X, const float* W, const float* B, float* Y,
                              int N, int Cin, int Hin, int Win, int Cout, int KH, int KW,
                              int Hout, int Wout, int sh, int sw, int ph, int pw,
                              int dh, int dw, int groups, int has_bias) {
  int ow = blockIdx.x * blockDim.x + threadIdx.x;
  int oh = blockIdx.y * blockDim.y + threadIdx.y;
  int nc = blockIdx.z;
  if (ow >= Wout || oh >= Hout || nc >= N * Cout) return;

  int n = nc / Cout;
  int c_out = nc % Cout;
  int cin_per_g = Cin / groups;
  int cout_per_g = Cout / groups;
  int g = c_out / cout_per_g;
  float acc = has_bias ? B[c_out] : 0.0f;
  int in_hw = Hin * Win;
  int w_khkw = KH * KW;

  for (int ci = 0; ci < cin_per_g; ++ci) {
    const float* in_ch = X + (n * Cin + g * cin_per_g + ci) * in_hw;
    const float* w_ch = W + (c_out * cin_per_g + ci) * w_khkw;
    for (int kh = 0; kh < KH; ++kh) {
      int ih = oh * sh - ph + kh * dh;
      if (ih < 0 || ih >= Hin) continue;
      for (int kw = 0; kw < KW; ++kw) {
        int iw = ow * sw - pw + kw * dw;
        if (iw < 0 || iw >= Win) continue;
        acc = fmaf(in_ch[ih * Win + iw], w_ch[kh * KW + kw], acc);
      }
    }
  }
  Y[nc * Hout * Wout + oh * Wout + ow] = acc;
}

__global__ void conv_transpose2d_kernel(const float* X, const float* W, const float* B, float* Y,
                                        int N, int Cin, int Hin, int Win, int Cout, int KH, int KW,
                                        int Hout, int Wout, int sh, int sw, int ph, int pw,
                                        int dh, int dw, int groups, int has_bias) {
  int ow = blockIdx.x * blockDim.x + threadIdx.x;
  int oh = blockIdx.y * blockDim.y + threadIdx.y;
  int nc = blockIdx.z;
  if (ow >= Wout || oh >= Hout || nc >= N * Cout) return;

  int n = nc / Cout;
  int c_out = nc % Cout;
  int cin_per_g = Cin / groups;
  int cout_per_g = Cout / groups;
  int g = c_out / cout_per_g;
  int co = c_out % cout_per_g;
  float acc = has_bias ? B[c_out] : 0.0f;
  int in_hw = Hin * Win;
  int w_khkw = KH * KW;

  for (int ci = 0; ci < cin_per_g; ++ci) {
    int c_in = g * cin_per_g + ci;
    const float* in_ch = X + (n * Cin + c_in) * in_hw;
    const float* w_ch = W + (c_in * cout_per_g + co) * w_khkw;
    for (int kh = 0; kh < KH; ++kh) {
      int num_h = oh + ph - kh * dh;
      if (num_h < 0 || (num_h % sh) != 0) continue;
      int ih = num_h / sh;
      if (ih >= Hin) continue;
      for (int kw = 0; kw < KW; ++kw) {
        int num_w = ow + pw - kw * dw;
        if (num_w < 0 || (num_w % sw) != 0) continue;
        int iw = num_w / sw;
        if (iw >= Win) continue;
        acc = fmaf(in_ch[ih * Win + iw], w_ch[kh * KW + kw], acc);
      }
    }
  }
  Y[nc * Hout * Wout + oh * Wout + ow] = acc;
}

__global__ void batchnorm2d_kernel(const float* X, const float* W, const float* B,
                                   const float* Mean, const float* Var, float* Y,
                                   int count, int C, int HW, float eps, int has_w, int has_b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int c = (i / HW) % C;
  float m = Mean[c];
  float v = Var[c];
  float w = has_w ? W[c] : 1.0f;
  float b = has_b ? B[c] : 0.0f;
  Y[i] = (X[i] - m) * (w * rsqrtf(v + eps)) + b;
}

__global__ void unary_kernel(const float* X, float* Y, int count, int op_id, float p0, float p1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = X[i];
  float y = x;
  if (op_id == 0) y = x > 0.0f ? x : 0.0f;
  else if (op_id == 1) y = x > 0.0f ? x : x * p0;
  else if (op_id == 2) y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  else if (op_id == 3) y = 1.0f / (1.0f + expf(-x));
  else if (op_id == 4) y = tanhf(x);
  else if (op_id == 5) y = x * p0;
  else if (op_id == 6) y = expf(x);
  else if (op_id == 7) y = logf(x);
  else if (op_id == 8) y = fminf(fmaxf(x, p0), p1);
  else if (op_id == 9) y = x / (1.0f + expf(-x));
  Y[i] = y;
}

__global__ void binary_kernel(const float* A, const float* B, float* Y,
                              int count, int op_id, int b_div) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int bi = (b_div > 1) ? (i / b_div) : i;
  float a = A[i];
  float b = B[bi];
  float y = a;
  if (op_id == 0) y = a + b;
  else if (op_id == 1) y = a - b;
  else if (op_id == 2) y = a * b;
  else if (op_id == 3) y = a / b;
  Y[i] = y;
}

// Small shape/stride metadata is passed by value as kernel parameters (no device
// uploads). Must match the host-side RvcI4 layout.
struct RvcI4 { int v[4]; };

__global__ void glu_kernel(const float* X, float* Y, int count, int axis,
                           RvcI4 odims_, RvcI4 ostrides_, RvcI4 istrides_) {
  const int* odims = odims_.v;
  const int* ostrides = ostrides_.v;
  const int* istrides = istrides_.v;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int in_base = 0;
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    const int c = (i / ostrides[d]) % odims[d];
    in_base += c * istrides[d];
  }
  const int half = odims[axis];
  const float gate = 1.0f / (1.0f + expf(-X[in_base + half * istrides[axis]]));
  Y[i] = X[in_base] * gate;
}

__global__ void reduce_kernel(const float* X, float* Y, int count, int axis, int is_max,
                              int red, RvcI4 odims_, RvcI4 ostrides_, RvcI4 istrides_) {
  const int* odims = odims_.v;
  const int* ostrides = ostrides_.v;
  const int* istrides = istrides_.v;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int base = 0;
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    const int c = (i / ostrides[d]) % odims[d];
    base += c * istrides[d];
  }
  float best = -RVC_INF_F;
  float sum = 0.0f;
  const int step = istrides[axis];
  for (int r = 0; r < red; ++r) {
    const float v = X[base + r * step];
    if (is_max) {
      best = fmaxf(best, v);
    } else {
      sum += v;
    }
  }
  Y[i] = is_max ? best : (sum / static_cast<float>(red));
}

__global__ void maxpool2d_kernel(const float* X, float* Y, int count,
                                 int N, int C, int Hin, int Win, int Hout, int Wout,
                                 int kh, int kw, int sh, int sw, int ph, int pw) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int ow = i % Wout;
  const int oh = (i / Wout) % Hout;
  const int c = (i / (Wout * Hout)) % C;
  const int n = i / (Wout * Hout * C);
  float best = -RVC_INF_F;
  for (int ki = 0; ki < kh; ++ki) {
    const int ih = oh * sh - ph + ki;
    if (ih < 0 || ih >= Hin) continue;
    for (int kj = 0; kj < kw; ++kj) {
      const int iw = ow * sw - pw + kj;
      if (iw < 0 || iw >= Win) continue;
      const int idx = ((n * C + c) * Hin + ih) * Win + iw;
      best = fmaxf(best, X[idx]);
    }
  }
  Y[i] = best;
}

__global__ void concat_kernel(const float* X, float* Y, int count, int axis,
                              int axis_offset, RvcI4 dims_, RvcI4 ostrides_) {
  const int* dims = dims_.v;
  const int* ostrides = ostrides_.v;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int rem = i;
  int out_idx = 0;
  #pragma unroll
  for (int d = 3; d >= 0; --d) {
    int c = (dims[d] > 0) ? (rem % dims[d]) : 0;
    rem = (dims[d] > 0) ? (rem / dims[d]) : 0;
    if (d == axis) c += axis_offset;
    out_idx += c * ostrides[d];
  }
  Y[out_idx] = X[i];
}

__device__ __forceinline__ int reflect_idx_cu(int idx, int n) {
  if (n <= 1) return 0;
  while (idx < 0 || idx >= n) {
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
  }
  return idx;
}

__global__ void pad_kernel(const float* X, float* Y, int count, int mode, float pad_val,
                           RvcI4 in_dims_, RvcI4 out_dims_, RvcI4 pad_left_,
                           RvcI4 in_strides_) {
  const int* in_dims = in_dims_.v;
  const int* out_dims = out_dims_.v;
  const int* pad_left = pad_left_.v;
  const int* in_strides = in_strides_.v;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int rem = i;
  int in_idx = 0;
  bool oob = false;
  #pragma unroll
  for (int d = 3; d >= 0; --d) {
    const int c = (out_dims[d] > 0) ? (rem % out_dims[d]) : 0;
    rem = (out_dims[d] > 0) ? (rem / out_dims[d]) : 0;
    int ic = c - pad_left[d];
    if (ic < 0 || ic >= in_dims[d]) {
      if (mode == 1) {
        ic = reflect_idx_cu(ic, in_dims[d]);
      } else {
        oob = true;
      }
    }
    in_idx += ic * in_strides[d];
  }
  Y[i] = oob ? pad_val : X[in_idx];
}

__global__ void flip_kernel(const float* X, float* Y, int count, int axis, int dim,
                            RvcI4 dims_, RvcI4 istrides_) {
  const int* dims = dims_.v;
  const int* istrides = istrides_.v;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int rem = i;
  int in_idx = 0;
  #pragma unroll
  for (int d = 3; d >= 0; --d) {
    int c = (dims[d] > 0) ? (rem % dims[d]) : 0;
    rem = (dims[d] > 0) ? (rem / dims[d]) : 0;
    if (d == axis) c = dim - 1 - c;
    in_idx += c * istrides[d];
  }
  Y[i] = X[in_idx];
}

__global__ void upsample1d_kernel(const float* X, float* Y, int count, int scale,
                                  int last_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int outer = i / (last_dim * scale);
  const int last_c = (i / scale) % last_dim;
  Y[i] = X[outer * last_dim + last_c];
}

__global__ void softmax_kernel(const float* X, float* Y, int outer_count, int axis,
                               int dim, RvcI4 dims_, RvcI4 istrides_) {
  const int* dims = dims_.v;
  const int* istrides = istrides_.v;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= outer_count) return;
  int base = 0;
  int rem = row;
  #pragma unroll
  for (int d = 3; d >= 0; --d) {
    const int od = (d == axis) ? 1 : dims[d];
    const int c = (od > 0) ? (rem % od) : 0;
    rem = (od > 0) ? (rem / od) : 0;
    base += c * istrides[d];
  }
  const int step = istrides[axis];
  float mx = -RVC_INF_F;
  for (int k = 0; k < dim; ++k) mx = fmaxf(mx, X[base + k * step]);
  float sum = 0.0f;
  for (int k = 0; k < dim; ++k) sum += expf(X[base + k * step] - mx);
  const float inv = 1.0f / sum;
  for (int k = 0; k < dim; ++k) {
    const int idx = base + k * step;
    Y[idx] = expf(X[idx] - mx) * inv;
  }
}

__global__ void layernorm_kernel(const float* X, const float* W, const float* B,
                                 float* Y, int outer_count, int D, float eps,
                                 int has_w, int has_b) {
  __shared__ float red[256];
  const int row = blockIdx.x;
  if (row >= outer_count) return;
  const int tid = threadIdx.x;
  const int base = row * D;
  float s = 0.0f;
  for (int k = tid; k < D; k += blockDim.x) s += X[base + k];
  const float mean = block_sum_256(s, red) / static_cast<float>(D);
  float v = 0.0f;
  for (int k = tid; k < D; k += blockDim.x) {
    const float d = X[base + k] - mean;
    v += d * d;
  }
  const float var = block_sum_256(v, red) / static_cast<float>(D);
  const float inv_std = 1.0f / sqrtf(var + eps);
  for (int k = tid; k < D; k += blockDim.x) {
    float y = (X[base + k] - mean) * inv_std;
    if (has_w) y *= W[k];
    if (has_b) y += B[k];
    Y[base + k] = y;
  }
}

// Block-wide sum over 256 threads (blockDim.x must be 256).
__device__ float block_sum_256(float v, float* red) {
  const int tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();
  return total;
}

// One block per (n, group): cooperative two-pass reduction (mean, then centered
// variance), then the block normalizes its group. O(numel) total work.
__global__ void groupnorm_kernel(const float* X, const float* W, const float* B,
                                 float* Y, int C, int D23, int num_groups,
                                 int c_per_group, int group_numel, float eps,
                                 int has_w, int has_b) {
  __shared__ float red[256];
  const int n = blockIdx.x / num_groups;
  const int g = blockIdx.x % num_groups;
  const int base = (n * C + g * c_per_group) * D23;  // group is contiguous
  float s = 0.0f;
  for (int t = threadIdx.x; t < group_numel; t += blockDim.x) s += X[base + t];
  const float mean = block_sum_256(s, red) / static_cast<float>(group_numel);
  float v = 0.0f;
  for (int t = threadIdx.x; t < group_numel; t += blockDim.x) {
    const float d = X[base + t] - mean;
    v += d * d;
  }
  const float var = block_sum_256(v, red) / static_cast<float>(group_numel);
  const float inv_std = 1.0f / sqrtf(var + eps);
  for (int t = threadIdx.x; t < group_numel; t += blockDim.x) {
    const int c = g * c_per_group + t / D23;
    const float w = has_w ? W[c] : 1.0f;
    const float b = has_b ? B[c] : 0.0f;
    Y[base + t] = (X[base + t] - mean) * inv_std * w + b;
  }
}

__global__ void avgpool2d_kernel(const float* X, float* Y, int count,
                                 int N, int C, int Hin, int Win, int Hout, int Wout,
                                 int kh, int kw, int sh, int sw, int ph, int pw) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int ow = i % Wout;
  const int oh = (i / Wout) % Hout;
  const int c = (i / (Wout * Hout)) % C;
  const int n = i / (Wout * Hout * C);
  float sum = 0.0f;
  for (int ki = 0; ki < kh; ++ki) {
    const int ih = oh * sh - ph + ki;
    if (ih < 0 || ih >= Hin) continue;
    for (int kj = 0; kj < kw; ++kj) {
      const int iw = ow * sw - pw + kj;
      if (iw < 0 || iw >= Win) continue;
      const int idx = ((n * C + c) * Hin + ih) * Win + iw;
      sum += X[idx];
    }
  }
  Y[i] = sum / static_cast<float>(kh * kw);  // count_include_pad=True, like cpu_ref
}

}
)CUDA";

bool IsContigF32(const Tensor& t) { return t.dtype == DType::F32 && t.is_contiguous(); }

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
        for (int64_t i3 = 0; i3 < d3; ++i3) (*dst)[idx++] = src.ReadF32At(i0, i1, i2, i3);
}

const Tensor* TraceRoot(const Tensor* t) {
  while (t && IsViewOp(t->op) && !t->inputs.empty()) t = t->inputs[0];
  return t;
}

unsigned DivUp(unsigned a, unsigned b) { return (a + b - 1) / b; }

int UnaryOpId(OpType op) {
  switch (op) {
    case OpType::ReLU: return 0;
    case OpType::LeakyReLU: return 1;
    case OpType::GELU: return 2;
    case OpType::Sigmoid: return 3;
    case OpType::Tanh: return 4;
    case OpType::Scale: return 5;
    case OpType::Exp: return 6;
    case OpType::Log: return 7;
    case OpType::Clamp: return 8;
    case OpType::SiLU: return 9;
    default: return -1;
  }
}

int BinaryOpId(OpType op) {
  switch (op) {
    case OpType::Add: return 0;
    case OpType::Sub: return 1;
    case OpType::Mul: return 2;
    case OpType::Div: return 3;
    default: return -1;
  }
}

bool MatchBinaryBroadcast(const Tensor& a, const Tensor& b, int* b_div) {
  if (!IsContigF32(a) || !IsContigF32(b) || a.ndim != b.ndim) return false;
  bool same = true;
  for (int d = 0; d < a.ndim; ++d) {
    if (a.shape[d] != b.shape[d]) {
      same = false;
      break;
    }
  }
  if (same) {
    *b_div = 1;
    return true;
  }
  if (a.ndim == 3 && a.shape[0] == b.shape[0] && a.shape[1] == b.shape[1] && b.shape[2] == 1) {
    *b_div = static_cast<int>(a.shape[2]);
    return true;
  }
  return false;
}

}  // namespace

struct CudaBackend::Impl {
  bool ready = false;
  CudaApi api;
  CUcontext ctx = nullptr;
  CUstream stream = nullptr;
  CUmodule mod = nullptr;
  cublasHandle_t cublas = nullptr;

  CUfunction fn_add_bias = nullptr;
  CUfunction fn_conv1d = nullptr;
  CUfunction fn_conv_t1d = nullptr;
  CUfunction fn_conv2d = nullptr;
  CUfunction fn_conv_t2d = nullptr;
  CUfunction fn_bn2d = nullptr;
  CUfunction fn_unary = nullptr;
  CUfunction fn_binary = nullptr;
  CUfunction fn_glu = nullptr;
  CUfunction fn_reduce = nullptr;
  CUfunction fn_maxpool2d = nullptr;
  CUfunction fn_concat = nullptr;
  CUfunction fn_pad = nullptr;
  CUfunction fn_flip = nullptr;
  CUfunction fn_upsample1d = nullptr;
  CUfunction fn_softmax = nullptr;
  CUfunction fn_layernorm = nullptr;
  CUfunction fn_groupnorm = nullptr;
  CUfunction fn_avgpool2d = nullptr;

  CUdeviceptr dev_arena = 0;
  size_t dev_arena_bytes = 0;
  CUdeviceptr dev_scratch = 0;
  size_t dev_scratch_bytes = 0;
  size_t scratch_cursor = 0;
  // Per-op scratch bookkeeping: inputs staged by the current op live in
  // [op_scratch_begin, scratch_cursor) and must not be overwritten or freed
  // while the op is still being recorded (see AllocScratch).
  size_t op_scratch_begin = 0;
  size_t scratch_limit = 0;
  bool op_scratch_wrapped = false;
  std::unordered_map<const Storage*, CUdeviceptr> param_cache;

  std::unique_ptr<Backend> fallback;

  Impl() {
    if (CpuAvx2Backend::IsAvailable()) fallback = std::make_unique<CpuAvx2Backend>();
    else if (CpuNeonBackend::IsAvailable()) fallback = std::make_unique<CpuNeonBackend>();
    else fallback = std::make_unique<CpuRefBackend>();
    ready = Init();
  }

  ~Impl() { Shutdown(); }

  bool Init() {
    if (!api.Load()) return false;
    if (api.cuInit(0) != CUDA_SUCCESS) return false;
    int count = 0;
    if (api.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return false;
    CUdevice dev = 0;
    if (api.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return false;
    if (api.cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) return false;
    if (api.cuStreamCreate(&stream, 0) != CUDA_SUCCESS) return false;
    if (api.cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return false;
    api.cublasSetStream(cublas, stream);

    // Compile embedded CUDA C++ kernels to PTX via NVRTC
    nvrtcProgram prog = nullptr;
    if (api.nvrtcCreateProgram(&prog, kCudaKernelsSrc, "rvc_kernels.cu", 0, nullptr, nullptr) !=
        NVRTC_SUCCESS) {
      return false;
    }
    const char* opts[] = {"--use_fast_math"};
    nvrtcResult cres = api.nvrtcCompileProgram(prog, 1, opts);
    if (cres != NVRTC_SUCCESS) {
      // Never fail silently: a broken kernel string silently demotes CUDA to the
      // CPU fallback and makes parity tests pass vacuously.
      std::fprintf(stderr, "[rvc] CUDA: NVRTC kernel compilation failed (%d); using CPU fallback\n",
                   cres);
      api.nvrtcDestroyProgram(&prog);
      return false;
    }
    size_t ptx_sz = 0;
    api.nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    api.nvrtcGetPTX(prog, ptx.data());
    api.nvrtcDestroyProgram(&prog);

    if (api.cuModuleLoadData(&mod, ptx.data()) != CUDA_SUCCESS) return false;
    if (api.cuModuleGetFunction(&fn_add_bias, mod, "add_bias_2d") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_conv1d, mod, "conv1d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_conv_t1d, mod, "conv_transpose1d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_conv2d, mod, "conv2d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_conv_t2d, mod, "conv_transpose2d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_bn2d, mod, "batchnorm2d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_unary, mod, "unary_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_binary, mod, "binary_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_glu, mod, "glu_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_reduce, mod, "reduce_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_maxpool2d, mod, "maxpool2d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_concat, mod, "concat_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_pad, mod, "pad_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_flip, mod, "flip_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_upsample1d, mod, "upsample1d_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_softmax, mod, "softmax_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_layernorm, mod, "layernorm_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_groupnorm, mod, "groupnorm_kernel") != CUDA_SUCCESS ||
        api.cuModuleGetFunction(&fn_avgpool2d, mod, "avgpool2d_kernel") != CUDA_SUCCESS) {
      return false;
    }
    return EnsureScratch(16 * 1024 * 1024);
  }

  void Shutdown() {
    if (ctx) {
      api.cuCtxSetCurrent(ctx);
      if (stream) api.cuStreamSynchronize(stream);
      for (auto& kv : param_cache) api.cuMemFree(kv.second);
      param_cache.clear();
      if (dev_arena) api.cuMemFree(dev_arena);
      if (dev_scratch) api.cuMemFree(dev_scratch);
      if (mod) api.cuModuleUnload(mod);
      if (cublas) api.cublasDestroy(cublas);
      if (stream) api.cuStreamDestroy(stream);
      api.cuCtxDestroy(ctx);
      ctx = nullptr;
    }
    api.Unload();
  }

  bool EnsureArena(size_t nbytes) {
    if (dev_arena && dev_arena_bytes >= nbytes) return true;
    if (dev_arena) api.cuMemFree(dev_arena);
    dev_arena = 0;
    dev_arena_bytes = std::max<size_t>(nbytes, 16 * 1024 * 1024);
    return api.cuMemAlloc(&dev_arena, dev_arena_bytes) == CUDA_SUCCESS;
  }

  bool EnsureScratch(size_t nbytes) {
    if (dev_scratch && dev_scratch_bytes >= nbytes) return true;
    if (dev_scratch) api.cuMemFree(dev_scratch);
    dev_scratch = 0;
    dev_scratch_bytes = std::max<size_t>(nbytes, 16 * 1024 * 1024);
    return api.cuMemAlloc(&dev_scratch, dev_scratch_bytes) == CUDA_SUCCESS;
  }

  CUdeviceptr PrepareInput(const Tensor& t, const Storage* arena_storage,
                           std::unordered_set<const Tensor*>& gpu_valid) {
    const size_t nbytes = t.nbytes();
    if (t.role == TensorRole::Param && t.storage && t.byte_offset == 0 && IsContigF32(t)) {
      auto it = param_cache.find(t.storage.get());
      if (it != param_cache.end()) return it->second;
      CUdeviceptr dp = 0;
      if (api.cuMemAlloc(&dp, std::max<size_t>(nbytes, 256)) != CUDA_SUCCESS) return 0;
      if (api.cuMemcpyHtoDAsync(dp, t.data_as<float>(), nbytes, stream) != CUDA_SUCCESS) {
        api.cuMemFree(dp);
        return 0;
      }
      param_cache[t.storage.get()] = dp;
      return dp;
    }

    const bool in_arena = (arena_storage != nullptr && t.storage.get() == arena_storage);
    const Tensor* root = TraceRoot(&t);
    if (in_arena && IsContigF32(t) && (gpu_valid.count(&t) || (root && gpu_valid.count(root)))) {
      return dev_arena + t.byte_offset;
    }

    if (in_arena && IsContigF32(t)) {
      CUdeviceptr dp = dev_arena + t.byte_offset;
      if (api.cuMemcpyHtoDAsync(dp, t.data_as<float>(), nbytes, stream) != CUDA_SUCCESS) return 0;
      gpu_valid.insert(&t);
      return dp;
    }

    const size_t aligned = (nbytes + 255) & ~size_t(255);
    CUdeviceptr dp = AllocScratch(aligned);
    if (!dp) return 0;
    if (IsContigF32(t)) {
      if (api.cuMemcpyHtoDAsync(dp, t.data_as<float>(), nbytes, stream) != CUDA_SUCCESS) return 0;
    } else {
      std::vector<float> tmp;
      CopyToContiguousF32(t, &tmp);
      // Synchronous wait after uploading temporary stack buffer
      if (api.cuMemcpyHtoDAsync(dp, tmp.data(), nbytes, stream) != CUDA_SUCCESS) return 0;
      api.cuStreamSynchronize(stream);
    }
    return dp;
  }

  // Reserves `aligned` bytes of device scratch for the op being recorded.
  // Wrapping or growing the ring is only done when it cannot clobber (or free)
  // inputs this same op already staged; otherwise returns 0 so the op falls
  // back to CPU instead of reading aliased data.
  CUdeviceptr AllocScratch(size_t aligned) {
    const size_t end = scratch_cursor + aligned;
    if (end <= dev_scratch_bytes && end <= scratch_limit) {
      CUdeviceptr dp = dev_scratch + scratch_cursor;
      scratch_cursor = end;
      return dp;
    }
    if (scratch_cursor == op_scratch_begin && !op_scratch_wrapped) {
      // Nothing staged by this op yet: safe to wrap and/or grow.
      api.cuStreamSynchronize(stream);
      if (!EnsureScratch(aligned)) return 0;
      scratch_cursor = aligned;
      op_scratch_begin = 0;
      scratch_limit = dev_scratch_bytes;
      return dev_scratch;
    }
    if (!op_scratch_wrapped && aligned <= op_scratch_begin) {
      // Wrap below this op's staged region and fence it off for the rest of the op.
      api.cuStreamSynchronize(stream);
      op_scratch_wrapped = true;
      scratch_limit = op_scratch_begin;
      scratch_cursor = aligned;
      return dev_scratch;
    }
    return 0;
  }

  // Small shape/stride metadata passed by value as a kernel parameter (matches the
  // RvcI4 struct in the NVRTC source). Avoids scratch uploads, which could alias
  // earlier staged inputs of the same op when the scratch ring wraps.
  struct RvcI4 {
    int v[4];
  };
  static RvcI4 MakeI4(const int* data) {
    RvcI4 r{};
    for (int d = 0; d < 4; ++d) r.v[d] = data[d];
    return r;
  }

  bool TryRunGpuOp(Tensor& out, const Storage* arena_storage,
                   std::unordered_set<const Tensor*>& gpu_valid) {
    if (!IsContigF32(out) || out.storage.get() != arena_storage) return false;
    if (out.numel() == 0) return false;  // zero-size grids are invalid; let CPU no-op it
    op_scratch_begin = scratch_cursor;
    scratch_limit = dev_scratch_bytes;
    op_scratch_wrapped = false;
    CUdeviceptr d_out = dev_arena + out.byte_offset;

    switch (out.op) {
      case OpType::Linear: {
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = PrepareInput(w, arena_storage, gpu_valid);
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        if (!dx || !dw || (b && !db)) return false;

        const int N = static_cast<int>(w.shape[0]);
        const int K = static_cast<int>(w.shape[1]);
        const int M = static_cast<int>(x.numel() / K);
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <=>  Col-major Y^T[N,M] = W^T[N,K] @ X^T[K,M]
        if (api.cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                            reinterpret_cast<const float*>(dw), K,
                            reinterpret_cast<const float*>(dx), K, &beta,
                            reinterpret_cast<float*>(d_out), N) != CUBLAS_STATUS_SUCCESS) {
          return false;
        }
        if (b) {
          int m_arg = M, n_arg = N;
          void* args[] = {&d_out, &db, &m_arg, &n_arg};
          return api.cuLaunchKernel(fn_add_bias, DivUp(static_cast<unsigned>(M * N), 256), 1, 1,
                                    256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
        }
        return true;
      }

      case OpType::MatMul: {
        const Tensor& a = *out.inputs[0];
        const Tensor& b = *out.inputs[1];
        const int M = static_cast<int>(a.shape[a.ndim - 2]);
        const int K = static_cast<int>(a.shape[a.ndim - 1]);
        const int N = static_cast<int>(b.shape[b.ndim - 1]);
        const int b0 = out.ndim >= 3 ? static_cast<int>(out.shape[0]) : 1;
        const int b1 = out.ndim >= 4 ? static_cast<int>(out.shape[1]) : 1;
        const int total_batches = b0 * b1;
        const int64_t a_batches = a.numel() / (static_cast<int64_t>(M) * K);
        const int64_t b_batches = b.numel() / (static_cast<int64_t>(K) * N);
        if ((a_batches != 1 && a_batches != total_batches) ||
            (b_batches != 1 && b_batches != total_batches)) {
          return false;
        }
        CUdeviceptr da = PrepareInput(a, arena_storage, gpu_valid);
        CUdeviceptr db = PrepareInput(b, arena_storage, gpu_valid);
        if (!da || !db) return false;

        const float alpha = 1.0f, beta = 0.0f;
        const long long sa = (a_batches == 1) ? 0 : static_cast<long long>(M) * K;
        const long long sb = (b_batches == 1) ? 0 : static_cast<long long>(K) * N;
        const long long sc = static_cast<long long>(M) * N;
        return api.cublasSgemmStridedBatched(
                   cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                   reinterpret_cast<const float*>(db), N, sb,
                   reinterpret_cast<const float*>(da), K, sa, &beta,
                   reinterpret_cast<float*>(d_out), N, sc, total_batches) == CUBLAS_STATUS_SUCCESS;
      }

      case OpType::Conv1D:
      case OpType::ConvTranspose1D: {
        const bool transposed = (out.op == OpType::ConvTranspose1D);
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = PrepareInput(w, arena_storage, gpu_valid);
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        if (!dx || !dw || (b && !db)) return false;

        int N = static_cast<int>(x.shape[0]), Cin = static_cast<int>(x.shape[1]),
            Lin = static_cast<int>(x.shape[2]), Cout = static_cast<int>(out.shape[1]),
            K = static_cast<int>(w.shape[2]), Lout = static_cast<int>(out.shape[2]);
        int stride = out.params.i[0], pad = out.params.i[1];
        int dil = transposed ? out.params.i[3] : out.params.i[2];
        int groups = transposed ? out.params.i[4] : out.params.i[3];
        int has_b = b ? 1 : 0;

        void* args[] = {&dx, &dw, &db, &d_out, &N, &Cin, &Lin, &Cout, &K, &Lout,
                        &stride, &pad, &dil, &groups, &has_b};
        return api.cuLaunchKernel(transposed ? fn_conv_t1d : fn_conv1d,
                                  DivUp(static_cast<unsigned>(Lout), 64),
                                  DivUp(static_cast<unsigned>(Cout), 4), static_cast<unsigned>(N),
                                  64, 4, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::Conv2D:
      case OpType::ConvTranspose2D: {
        const bool transposed = (out.op == OpType::ConvTranspose2D);
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = PrepareInput(w, arena_storage, gpu_valid);
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        if (!dx || !dw || (b && !db)) return false;

        int N = static_cast<int>(x.shape[0]), Cin = static_cast<int>(x.shape[1]),
            Hin = static_cast<int>(x.shape[2]), Win = static_cast<int>(x.shape[3]),
            Cout = static_cast<int>(out.shape[1]), KH = static_cast<int>(w.shape[2]),
            KW = static_cast<int>(w.shape[3]), Hout = static_cast<int>(out.shape[2]),
            Wout = static_cast<int>(out.shape[3]);
        int sh = out.params.i[0], sw = out.params.i[1], ph = out.params.i[2], pw = out.params.i[3];
        int dh = transposed ? out.params.i[6] : out.params.i[4];
        int dw_p = transposed ? out.params.i[7] : out.params.i[5];
        int groups = transposed ? out.params.i[8] : out.params.i[6];
        int has_b = b ? 1 : 0;

        void* args[] = {&dx, &dw, &db, &d_out, &N, &Cin, &Hin, &Win, &Cout, &KH, &KW,
                        &Hout, &Wout, &sh, &sw, &ph, &pw, &dh, &dw_p, &groups, &has_b};
        return api.cuLaunchKernel(transposed ? fn_conv_t2d : fn_conv2d,
                                  DivUp(static_cast<unsigned>(Wout), 16),
                                  DivUp(static_cast<unsigned>(Hout), 16),
                                  static_cast<unsigned>(N * Cout), 16, 16, 1, 0, stream, args,
                                  nullptr) == CUDA_SUCCESS;
      }

      case OpType::BatchNorm2D: {
        const Tensor& x = *out.inputs[0];
        const Tensor* w = out.inputs[1];
        const Tensor* b = out.inputs[2];
        const Tensor& m = *out.inputs[3];
        const Tensor& v = *out.inputs[4];
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = w ? PrepareInput(*w, arena_storage, gpu_valid) : 0;
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        CUdeviceptr dm = PrepareInput(m, arena_storage, gpu_valid);
        CUdeviceptr dv = PrepareInput(v, arena_storage, gpu_valid);
        if (!dx || !dm || !dv) return false;

        int count = static_cast<int>(out.numel()), C = static_cast<int>(x.shape[1]),
            HW = static_cast<int>(x.shape[2] * x.shape[3]);
        float eps = out.params.f[0];
        int has_w = w ? 1 : 0, has_b = b ? 1 : 0;
        void* args[] = {&dx, &dw, &db, &dm, &dv, &d_out, &count, &C, &HW, &eps, &has_w, &has_b};
        return api.cuLaunchKernel(fn_bn2d, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::ReLU:
      case OpType::LeakyReLU:
      case OpType::GELU:
      case OpType::SiLU:
      case OpType::Sigmoid:
      case OpType::Tanh:
      case OpType::Scale:
      case OpType::Exp:
      case OpType::Log:
      case OpType::Clamp: {
        const Tensor& x = *out.inputs[0];
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int count = static_cast<int>(out.numel()), op_id = UnaryOpId(out.op);
        float p0 = out.params.f[0], p1 = out.params.f[1];
        void* args[] = {&dx, &d_out, &count, &op_id, &p0, &p1};
        return api.cuLaunchKernel(fn_unary, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::Add:
      case OpType::Sub:
      case OpType::Mul:
      case OpType::Div: {
        const Tensor& a = *out.inputs[0];
        const Tensor& b = *out.inputs[1];
        int b_div = 1;
        if (!MatchBinaryBroadcast(a, b, &b_div)) return false;
        CUdeviceptr da = PrepareInput(a, arena_storage, gpu_valid);
        CUdeviceptr db = PrepareInput(b, arena_storage, gpu_valid);
        if (!da || !db) return false;
        int count = static_cast<int>(out.numel()), op_id = BinaryOpId(out.op);
        void* args[] = {&da, &db, &d_out, &count, &op_id, &b_div};
        return api.cuLaunchKernel(fn_binary, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::GLU: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int axis = static_cast<int>(out.params.i[0]);
        int odims[4] = {1, 1, 1, 1};
        int istrides[4] = {1, 1, 1, 1};
        int ostrides[4] = {1, 1, 1, 1};
        int64_t iacc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          odims[d] = static_cast<int>((d == axis) ? dim / 2 : dim);
          istrides[d] = static_cast<int>(iacc);
          iacc *= dim;
        }
        int64_t oacc = 1;
        for (int d = 3; d >= 0; --d) {
          ostrides[d] = static_cast<int>(oacc);
          oacc *= odims[d];
        }
        RvcI4 d_dims = MakeI4(odims);
        RvcI4 d_ostr = MakeI4(ostrides);
        RvcI4 d_istr = MakeI4(istrides);
        int count = static_cast<int>(out.numel());
        void* args[] = {&dx, &d_out, &count, &axis, &d_dims, &d_ostr, &d_istr};
        return api.cuLaunchKernel(fn_glu, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::ReduceMax:
      case OpType::ReduceMean: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int axis = static_cast<int>(out.params.i[0]);
        int is_max = (out.op == OpType::ReduceMax) ? 1 : 0;
        int red = static_cast<int>(x.shape[axis]);
        int odims[4] = {1, 1, 1, 1};
        int istrides[4] = {1, 1, 1, 1};
        int ostrides[4] = {1, 1, 1, 1};
        int64_t iacc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          odims[d] = static_cast<int>((d == axis) ? 1 : dim);
          istrides[d] = static_cast<int>(iacc);
          iacc *= dim;
        }
        int64_t oacc = 1;
        for (int d = 3; d >= 0; --d) {
          ostrides[d] = static_cast<int>(oacc);
          oacc *= odims[d];
        }
        RvcI4 d_dims = MakeI4(odims);
        RvcI4 d_ostr = MakeI4(ostrides);
        RvcI4 d_istr = MakeI4(istrides);
        int count = static_cast<int>(out.numel());
        void* args[] = {&dx, &d_out, &count, &axis, &is_max, &red, &d_dims, &d_ostr, &d_istr};
        return api.cuLaunchKernel(fn_reduce, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::MaxPool2D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int count = static_cast<int>(out.numel());
        int N = static_cast<int>(x.shape[0]), C = static_cast<int>(x.shape[1]);
        int Hin = static_cast<int>(x.shape[2]), Win = static_cast<int>(x.shape[3]);
        int Hout = static_cast<int>(out.shape[2]), Wout = static_cast<int>(out.shape[3]);
        int kh = static_cast<int>(out.params.i[0]), kw = static_cast<int>(out.params.i[1]);
        int sh = static_cast<int>(out.params.i[2]), sw = static_cast<int>(out.params.i[3]);
        int ph = static_cast<int>(out.params.i[4]), pw = static_cast<int>(out.params.i[5]);
        void* args[] = {&dx, &d_out, &count, &N, &C, &Hin, &Win, &Hout, &Wout,
                        &kh, &kw, &sh, &sw, &ph, &pw};
        return api.cuLaunchKernel(fn_maxpool2d, DivUp(static_cast<unsigned>(count), 256), 1, 1,
                                  256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::Concat: {
        // One launch per source tensor, each with its axis offset (mirrors ExecConcat).
        int axis = static_cast<int>(out.params.i[0]);
        int ostrides[4] = {1, 1, 1, 1};
        int64_t oacc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t odim = (d < out.ndim) ? out.shape[d] : 1;
          ostrides[d] = static_cast<int>(oacc);
          oacc *= odim;
        }
        RvcI4 d_ostr = MakeI4(ostrides);
        int64_t axis_offset = 0;
        for (const Tensor* in_ptr : out.inputs) {
          const Tensor& in = *in_ptr;
          if (in.ndim != out.ndim) return false;
          if (in.numel() == 0) continue;  // empty slab: zero-size grid is invalid in CUDA
          CUdeviceptr di = PrepareInput(in, arena_storage, gpu_valid);
          if (!di) return false;
          int dims[4] = {1, 1, 1, 1};
          for (int d = 0; d < 4; ++d) {
            dims[d] = static_cast<int>((d < in.ndim) ? in.shape[d] : 1);
          }
          RvcI4 d_dims = MakeI4(dims);
          int count = static_cast<int>(in.numel());
          int offset = static_cast<int>(axis_offset);
          void* args[] = {&di, &d_out, &count, &axis, &offset, &d_dims, &d_ostr};
          if (api.cuLaunchKernel(fn_concat, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256,
                                 1, 1, 0, stream, args, nullptr) != CUDA_SUCCESS) {
            return false;
          }
          axis_offset += in.shape[axis];
        }
        return true;
      }

      case OpType::Pad: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        const int num_pairs = static_cast<int>(out.params.i[0]);
        int mode = static_cast<int>(out.params.i[1]);
        float pad_val = out.params.f[0];
        int in_dims[4] = {1, 1, 1, 1};
        int out_dims[4] = {1, 1, 1, 1};
        int pad_left[4] = {0, 0, 0, 0};
        int in_strides[4] = {1, 1, 1, 1};
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          in_dims[d] = static_cast<int>(dim);
          in_strides[d] = static_cast<int>(acc);
          acc *= dim;
        }
        for (int d = 0; d < 4; ++d) {
          out_dims[d] = static_cast<int>((d < out.ndim) ? out.shape[d] : 1);
        }
        for (int k = 0; k < num_pairs && k < 4; ++k) {
          const int paxis = static_cast<int>(x.ndim) - 1 - k;
          pad_left[paxis] = static_cast<int>(out.params.i[2 + 2 * k]);
        }
        RvcI4 d_in_dims = MakeI4(in_dims);
        RvcI4 d_out_dims = MakeI4(out_dims);
        RvcI4 d_pad_left = MakeI4(pad_left);
        RvcI4 d_in_strides = MakeI4(in_strides);
        int count = static_cast<int>(out.numel());
        void* args[] = {&dx, &d_out, &count, &mode, &pad_val,
                        &d_in_dims, &d_out_dims, &d_pad_left, &d_in_strides};
        return api.cuLaunchKernel(fn_pad, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::Flip: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int axis = static_cast<int>(out.params.i[0]);
        int dim = static_cast<int>(x.shape[axis]);
        int dims[4] = {1, 1, 1, 1};
        int istrides[4] = {1, 1, 1, 1};
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t ddim = (d < x.ndim) ? x.shape[d] : 1;
          dims[d] = static_cast<int>(ddim);
          istrides[d] = static_cast<int>(acc);
          acc *= ddim;
        }
        RvcI4 d_dims = MakeI4(dims);
        RvcI4 d_istr = MakeI4(istrides);
        int count = static_cast<int>(out.numel());
        void* args[] = {&dx, &d_out, &count, &axis, &dim, &d_dims, &d_istr};
        return api.cuLaunchKernel(fn_flip, DivUp(static_cast<unsigned>(count), 256), 1, 1, 256, 1,
                                  1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::UpsampleNearest1D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int scale = static_cast<int>(out.params.i[0]);
        int last_dim = static_cast<int>(x.shape[x.ndim - 1]);
        int count = static_cast<int>(out.numel());
        void* args[] = {&dx, &d_out, &count, &scale, &last_dim};
        return api.cuLaunchKernel(fn_upsample1d, DivUp(static_cast<unsigned>(count), 256), 1, 1,
                                  256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::Softmax: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int axis = static_cast<int>(out.params.i[0]);
        int dim = static_cast<int>(x.shape[axis]);
        int outer_count = static_cast<int>(out.numel() / dim);
        int dims[4] = {1, 1, 1, 1};
        int istrides[4] = {1, 1, 1, 1};
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t ddim = (d < x.ndim) ? x.shape[d] : 1;
          dims[d] = static_cast<int>(ddim);
          istrides[d] = static_cast<int>(acc);
          acc *= ddim;
        }
        RvcI4 d_dims = MakeI4(dims);
        RvcI4 d_istr = MakeI4(istrides);
        void* args[] = {&dx, &d_out, &outer_count, &axis, &dim, &d_dims, &d_istr};
        return api.cuLaunchKernel(fn_softmax, DivUp(static_cast<unsigned>(outer_count), 256), 1,
                                  1, 256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::LayerNorm: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1) return false;
        const Tensor* w = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = w ? PrepareInput(*w, arena_storage, gpu_valid) : 0;
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        if (!dx || (w && !dw) || (b && !db)) return false;
        int D = static_cast<int>(x.shape[x.ndim - 1]);
        int outer_count = static_cast<int>(out.numel() / D);
        float eps = out.params.f[0];
        int has_w = w ? 1 : 0;
        int has_b = b ? 1 : 0;
        void* args[] = {&dx, &dw, &db, &d_out, &outer_count, &D, &eps, &has_w, &has_b};
        // One 256-thread block per row; see layernorm_kernel.
        return api.cuLaunchKernel(fn_layernorm, static_cast<unsigned>(outer_count), 1,
                                  1, 256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::GroupNorm: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 3 && x.ndim != 4) return false;
        const Tensor* w = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        CUdeviceptr dw = w ? PrepareInput(*w, arena_storage, gpu_valid) : 0;
        CUdeviceptr db = b ? PrepareInput(*b, arena_storage, gpu_valid) : 0;
        if (!dx || (w && !dw) || (b && !db)) return false;
        int num_groups = static_cast<int>(out.params.i[0]);
        if (num_groups <= 0 || x.shape[1] % num_groups != 0) return false;
        int D23 = static_cast<int>(x.shape[2]) * ((x.ndim == 4) ? static_cast<int>(x.shape[3]) : 1);
        int c_per_group = static_cast<int>(x.shape[1]) / num_groups;
        int group_numel = c_per_group * D23;
        float eps = out.params.f[0];
        int has_w = w ? 1 : 0;
        int has_b = b ? 1 : 0;
        int C = static_cast<int>(x.shape[1]);
        const unsigned blocks = static_cast<unsigned>(x.shape[0]) * static_cast<unsigned>(num_groups);
        if (blocks == 0 || group_numel == 0) return false;
        void* args[] = {&dx, &dw, &db, &d_out, &C, &D23, &num_groups,
                        &c_per_group, &group_numel, &eps, &has_w, &has_b};
        // One 256-thread block per (n, group); see groupnorm_kernel.
        return api.cuLaunchKernel(fn_groupnorm, blocks, 1, 1,
                                  256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      case OpType::AvgPool2D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 4) return false;
        CUdeviceptr dx = PrepareInput(x, arena_storage, gpu_valid);
        if (!dx) return false;
        int count = static_cast<int>(out.numel());
        int N = static_cast<int>(x.shape[0]), C = static_cast<int>(x.shape[1]);
        int Hin = static_cast<int>(x.shape[2]), Win = static_cast<int>(x.shape[3]);
        int Hout = static_cast<int>(out.shape[2]), Wout = static_cast<int>(out.shape[3]);
        int kh = static_cast<int>(out.params.i[0]), kw = static_cast<int>(out.params.i[1]);
        int sh = static_cast<int>(out.params.i[2]), sw = static_cast<int>(out.params.i[3]);
        int ph = static_cast<int>(out.params.i[4]), pw = static_cast<int>(out.params.i[5]);
        void* args[] = {&dx, &d_out, &count, &N, &C, &Hin, &Win, &Hout, &Wout,
                        &kh, &kw, &sh, &sw, &ph, &pw};
        return api.cuLaunchKernel(fn_avgpool2d, DivUp(static_cast<unsigned>(count), 256), 1, 1,
                                  256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
      }

      default:
        return false;
    }
  }

  bool ExecuteGraphCuda(const std::vector<Tensor*>& topo_nodes) {
    if (!ready || topo_nodes.empty()) {
      for (Tensor* node : topo_nodes) {
        if (!node || node->op == OpType::None || IsViewOp(node->op)) continue;
        if (!fallback->ExecuteOp(*node)) return false;
      }
      return true;
    }

    api.cuCtxSetCurrent(ctx);
    scratch_cursor = 0;

    const Storage* arena_storage = nullptr;
    for (const Tensor* node : topo_nodes) {
      if (node && node->role == TensorRole::Activation && node->op != OpType::None &&
          !IsViewOp(node->op) && node->storage) {
        arena_storage = node->storage.get();
        break;
      }
    }
    if (arena_storage && !EnsureArena(arena_storage->nbytes)) return false;

    std::unordered_set<const Tensor*> gpu_valid;
    std::unordered_set<const Tensor*> host_valid;

    auto sync_inputs_to_host = [&](const Tensor* node) -> bool {
      bool queued = false;
      for (Tensor* in : node->inputs) {
        if (!in) continue;
        Tensor* root = const_cast<Tensor*>(TraceRoot(in));
        if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
            !host_valid.count(root)) {
          if (api.cuMemcpyDtoHAsync(root->raw_ptr(), dev_arena + root->byte_offset, root->nbytes(),
                                    stream) != CUDA_SUCCESS) {
            return false;
          }
          host_valid.insert(root);
          queued = true;
        }
      }
      if (queued && api.cuStreamSynchronize(stream) != CUDA_SUCCESS) return false;
      return true;
    };

    for (Tensor* node : topo_nodes) {
      if (!node || node->op == OpType::None) continue;
      if (IsViewOp(node->op)) {
        const Tensor* root = TraceRoot(node);
        if (root && gpu_valid.count(root) && IsContigF32(*node)) gpu_valid.insert(node);
        if (root && host_valid.count(root)) host_valid.insert(node);
        continue;
      }

      bool has_noncontig_gpu = false;
      for (Tensor* in : node->inputs) {
        if (!in) continue;
        const Tensor* root = TraceRoot(in);
        if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
            !host_valid.count(root) && !IsContigF32(*in)) {
          has_noncontig_gpu = true;
        }
      }
      if (has_noncontig_gpu && !sync_inputs_to_host(node)) return false;

      if (TryRunGpuOp(*node, arena_storage, gpu_valid)) {
        gpu_valid.insert(node);
        host_valid.erase(node);
        continue;
      }

      if (!sync_inputs_to_host(node)) return false;
      if (!fallback->ExecuteOp(*node)) return false;
      host_valid.insert(node);
      gpu_valid.erase(node);
    }

    Tensor* final_out = topo_nodes.back();
    if (final_out) {
      Tensor* root = const_cast<Tensor*>(TraceRoot(final_out));
      if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
          !host_valid.count(root)) {
        if (api.cuMemcpyDtoHAsync(root->raw_ptr(), dev_arena + root->byte_offset, root->nbytes(),
                                  stream) != CUDA_SUCCESS) {
          return false;
        }
      }
    }
    return api.cuStreamSynchronize(stream) == CUDA_SUCCESS;
  }
};

CudaBackend::CudaBackend() : impl_(std::make_unique<Impl>()) {}
CudaBackend::~CudaBackend() = default;

namespace {

// Cache both the availability verdict and the reason, because a generic "unavailable" fallback
// must never hide which library or symbol failed to load.
struct Availability {
  bool available;
  std::string reason;
};

const Availability& CudaAvailability() {
  static const Availability cached = [] {
    CudaApi api;
    std::string reason;
    if (!api.Load(&reason)) {
      api.Unload();
      return Availability{false, std::move(reason)};
    }
    CUresult rc = api.cuInit(0);
    if (rc != CUDA_SUCCESS) {
      api.Unload();
      return Availability{false, "cuInit failed with driver error " + std::to_string(rc)};
    }
    int count = 0;
    rc = api.cuDeviceGetCount(&count);
    api.Unload();
    if (rc != CUDA_SUCCESS) {
      return Availability{false, "cuDeviceGetCount failed with driver error " + std::to_string(rc)};
    }
    if (count <= 0) return Availability{false, "no CUDA-capable device detected"};
    return Availability{true, ""};
  }();
  return cached;
}

}  // namespace

bool CudaBackend::IsAvailable() { return CudaAvailability().available; }
const char* CudaBackend::UnavailableError() { return CudaAvailability().reason.c_str(); }

bool CudaBackend::SupportsOp(OpType op) const { return impl_->fallback->SupportsOp(op); }
bool CudaBackend::ExecuteOp(Tensor& out) { return impl_->ExecuteGraphCuda({&out}); }
bool CudaBackend::ExecuteGraph(const std::vector<Tensor*>& topo_nodes) {
  return impl_->ExecuteGraphCuda(topo_nodes);
}

#else

struct CudaBackend::Impl {};
CudaBackend::CudaBackend() = default;
CudaBackend::~CudaBackend() = default;
bool CudaBackend::IsAvailable() { return false; }
const char* CudaBackend::UnavailableError() {
  return "platform not supported by the CUDA backend (Windows x64/Linux only)";
}
bool CudaBackend::SupportsOp(OpType) const { return false; }
bool CudaBackend::ExecuteOp(Tensor&) { return false; }
bool CudaBackend::ExecuteGraph(const std::vector<Tensor*>&) { return false; }

#endif

}  // namespace rvc::rt
