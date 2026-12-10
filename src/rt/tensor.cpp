#include "rt/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace rvc::rt {

namespace {

void* AlignedAlloc(size_t alignment, size_t size) {
  if (size == 0) size = alignment;
#if defined(_WIN32)
  return _aligned_malloc(size, alignment);
#else
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, size) != 0) return nullptr;
  return ptr;
#endif
}

void AlignedFree(void* ptr) {
  if (!ptr) return;
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

}  // namespace

float F16ToF32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;

  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t F32ToF16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
      return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));  // NaN
    }
    return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
  }
  // Round to nearest even
  const uint32_t round_bit = 0x00001000u;
  mant += round_bit;
  if (mant & 0x00800000u) {
    mant = 0;
    if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float BF16ToF32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t F32ToBF16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

Storage::~Storage() {
  if (owns_memory && data) {
    AlignedFree(data);
    data = nullptr;
  }
}

std::shared_ptr<Storage> Storage::AllocateHost(size_t nbytes) {
  auto st = std::make_shared<Storage>();
  st->data = AlignedAlloc(64, nbytes);
  st->nbytes = nbytes;
  st->backend_id = 0;
  st->owns_memory = true;
  if (st->data && nbytes > 0) {
    std::memset(st->data, 0, nbytes);
  }
  return st;
}

std::shared_ptr<Storage> Storage::WrapExternal(void* ptr, size_t nbytes, uint32_t backend_id) {
  auto st = std::make_shared<Storage>();
  st->data = ptr;
  st->nbytes = nbytes;
  st->backend_id = backend_id;
  st->owns_memory = false;
  return st;
}

int64_t Tensor::numel() const {
  if (ndim == 0) return 0;
  int64_t n = 1;
  for (uint8_t d = 0; d < ndim; ++d) n *= shape[d];
  return n;
}

size_t Tensor::nbytes() const {
  return static_cast<size_t>(numel()) * DTypeSize(dtype);
}

bool Tensor::is_contiguous() const {
  if (ndim == 0) return true;
  int64_t expected = static_cast<int64_t>(DTypeSize(dtype));
  for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
    if (shape[d] > 1 && stride[d] != expected) return false;
    expected *= shape[d];
  }
  return true;
}

uint8_t* Tensor::raw_ptr() {
  if (!storage || !storage->data) return nullptr;
  return static_cast<uint8_t*>(storage->data) + byte_offset;
}

const uint8_t* Tensor::raw_ptr() const {
  if (!storage || !storage->data) return nullptr;
  return static_cast<const uint8_t*>(storage->data) + byte_offset;
}

void Tensor::SetContiguousStrides() {
  for (int d = 0; d < kMaxDims; ++d) stride[d] = 0;
  if (ndim == 0) return;
  int64_t s = static_cast<int64_t>(DTypeSize(dtype));
  for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
    stride[d] = s;
    s *= std::max<int64_t>(shape[d], 1);
  }
}

int64_t Tensor::ByteOffsetAt(int64_t i0, int64_t i1, int64_t i2, int64_t i3) const {
  int64_t off = 0;
  if (ndim >= 1) off += i0 * stride[0];
  if (ndim >= 2) off += i1 * stride[1];
  if (ndim >= 3) off += i2 * stride[2];
  if (ndim >= 4) off += i3 * stride[3];
  return off;
}

float Tensor::ReadF32At(int64_t i0, int64_t i1, int64_t i2, int64_t i3) const {
  const uint8_t* p = raw_ptr() + ByteOffsetAt(i0, i1, i2, i3);
  switch (dtype) {
    case DType::F32: {
      float v;
      std::memcpy(&v, p, sizeof(v));
      return v;
    }
    case DType::F16: {
      uint16_t h;
      std::memcpy(&h, p, sizeof(h));
      return F16ToF32(h);
    }
    case DType::BF16: {
      uint16_t b;
      std::memcpy(&b, p, sizeof(b));
      return BF16ToF32(b);
    }
    case DType::I32: {
      int32_t v;
      std::memcpy(&v, p, sizeof(v));
      return static_cast<float>(v);
    }
    case DType::I64: {
      int64_t v;
      std::memcpy(&v, p, sizeof(v));
      return static_cast<float>(v);
    }
    case DType::U8:
      return static_cast<float>(*p);
  }
  return 0.0f;
}

void Tensor::WriteF32At(float val, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
  uint8_t* p = raw_ptr() + ByteOffsetAt(i0, i1, i2, i3);
  switch (dtype) {
    case DType::F32:
      std::memcpy(p, &val, sizeof(val));
      break;
    case DType::F16: {
      uint16_t h = F32ToF16(val);
      std::memcpy(p, &h, sizeof(h));
      break;
    }
    case DType::BF16: {
      uint16_t b = F32ToBF16(val);
      std::memcpy(p, &b, sizeof(b));
      break;
    }
    case DType::I32: {
      int32_t v = static_cast<int32_t>(val);
      std::memcpy(p, &v, sizeof(v));
      break;
    }
    case DType::I64: {
      int64_t v = static_cast<int64_t>(val);
      std::memcpy(p, &v, sizeof(v));
      break;
    }
    case DType::U8:
      *p = static_cast<uint8_t>(val);
      break;
  }
}

Tensor Tensor::CreateHost(DType dtype, std::initializer_list<int64_t> dims, TensorRole role,
                          const std::string& name) {
  return CreateHost(dtype, std::vector<int64_t>(dims), role, name);
}

Tensor Tensor::CreateHost(DType dtype, const std::vector<int64_t>& dims, TensorRole role,
                          const std::string& name) {
  Tensor t;
  t.dtype = dtype;
  t.role = role;
  t.name = name;
  t.ndim = static_cast<uint8_t>(std::min<size_t>(dims.size(), kMaxDims));
  for (uint8_t d = 0; d < t.ndim; ++d) t.shape[d] = dims[d];
  t.SetContiguousStrides();
  t.storage = Storage::AllocateHost(t.nbytes());
  return t;
}

bool BroadcastShapes(const Tensor& a, const Tensor& b, uint8_t* out_ndim,
                     int64_t out_shape[kMaxDims]) {
  const uint8_t nd = std::max(a.ndim, b.ndim);
  if (nd == 0 || nd > kMaxDims) return false;
  *out_ndim = nd;
  for (int i = 0; i < kMaxDims; ++i) out_shape[i] = 1;

  for (int d = 0; d < nd; ++d) {
    const int da = static_cast<int>(a.ndim) - 1 - d;
    const int db = static_cast<int>(b.ndim) - 1 - d;
    const int64_t sa = da >= 0 ? a.shape[da] : 1;
    const int64_t sb = db >= 0 ? b.shape[db] : 1;
    if (sa != sb && sa != 1 && sb != 1) return false;
    out_shape[nd - 1 - d] = std::max(sa, sb);
  }
  return true;
}

}  // namespace rvc::rt
