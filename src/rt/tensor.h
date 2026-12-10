#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rt/ops.h"

namespace rvc::rt {

struct Storage {
  void* data = nullptr;
  size_t nbytes = 0;
  uint32_t backend_id = 0;  // 0 = host CPU
  bool owns_memory = true;

  Storage() = default;
  ~Storage();
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  static std::shared_ptr<Storage> AllocateHost(size_t nbytes);
  static std::shared_ptr<Storage> WrapExternal(void* ptr, size_t nbytes, uint32_t backend_id = 0);
};

struct Tensor {
  DType dtype = DType::F32;
  TensorRole role = TensorRole::Activation;
  uint8_t ndim = 0;
  int64_t shape[kMaxDims] = {1, 1, 1, 1};
  int64_t stride[kMaxDims] = {0, 0, 0, 0};  // Byte strides
  size_t byte_offset = 0;
  size_t view_rel_byte_offset = 0;  // Relative offset for ViewSlice before arena binding
  std::shared_ptr<Storage> storage;

  // Graph & future autograd metadata
  OpType op = OpType::None;
  std::vector<Tensor*> inputs;
  OpParams params;
  bool requires_grad = false;
  Tensor* grad = nullptr;  // Always nullptr during inference
  std::string name;

  int64_t numel() const;
  size_t nbytes() const;
  bool is_contiguous() const;
  bool has_storage() const { return storage && storage->data != nullptr; }

  uint8_t* raw_ptr();
  const uint8_t* raw_ptr() const;

  template <typename T>
  T* data_as() {
    return reinterpret_cast<T*>(raw_ptr());
  }

  template <typename T>
  const T* data_as() const {
    return reinterpret_cast<const T*>(raw_ptr());
  }

  // Computes contiguous byte strides for current shape & dtype.
  void SetContiguousStrides();

  // Offset in bytes for a 4D (or lower) index using strides.
  int64_t ByteOffsetAt(int64_t i0, int64_t i1 = 0, int64_t i2 = 0, int64_t i3 = 0) const;

  // Read/write scalar as float32 at strided coordinates (supports F32/F16/BF16).
  float ReadF32At(int64_t i0, int64_t i1 = 0, int64_t i2 = 0, int64_t i3 = 0) const;
  void WriteF32At(float val, int64_t i0, int64_t i1 = 0, int64_t i2 = 0, int64_t i3 = 0);

  static Tensor CreateHost(DType dtype, std::initializer_list<int64_t> dims,
                           TensorRole role = TensorRole::Activation, const std::string& name = "");
  static Tensor CreateHost(DType dtype, const std::vector<int64_t>& dims,
                           TensorRole role = TensorRole::Activation, const std::string& name = "");
};

// Computes broadcast output shape for two tensors (PyTorch/NumPy right-aligned rules).
bool BroadcastShapes(const Tensor& a, const Tensor& b, uint8_t* out_ndim,
                     int64_t out_shape[kMaxDims]);

}  // namespace rvc::rt
