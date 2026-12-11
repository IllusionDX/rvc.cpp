#pragma once

#include <cstdint>

namespace rvc::rt {

constexpr int kMaxDims = 4;
constexpr int kMaxOpInputs = 10;  // BiGRU takes input + 8 weight/bias tensors (+ optional h0)

enum class DType : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  I32 = 3,
  I64 = 4,
  U8 = 5,
};

enum class TensorRole : uint8_t {
  Param = 0,       // Persistent model weights (checkpoint parameters)
  Activation = 1,  // Graph forward intermediates (reusable arena)
  Grad = 2,        // Gradients (unused / unallocated during inference)
  Constant = 3,    // Fixed constants (buffers, masks, tables)
};

enum class OpType : uint16_t {
  None = 0,

  // Views & layout
  ViewReshape,
  ViewTranspose,
  ViewSlice,
  Contiguous,
  Concat,
  Split,
  Flip,
  Pad,
  UpsampleNearest1D,

  // Casting & indexing
  Cast,
  Embedding,

  // Elementwise (with NumPy/PyTorch broadcasting)
  Add,
  Sub,
  Mul,
  Div,
  Scale,
  Exp,
  Log,
  Clamp,

  // Activations
  ReLU,
  LeakyReLU,
  GELU,
  SiLU,
  GLU,
  Sigmoid,
  Tanh,
  Softmax,

  // Normalization
  LayerNorm,
  GroupNorm,
  BatchNorm2D,

  // Linear algebra
  MatMul,
  Linear,

  // Convolutions & pooling
  Conv1D,
  ConvTranspose1D,
  Conv2D,
  ConvTranspose2D,
  AvgPool2D,
  MaxPool2D,
  ReduceMax,
  ReduceMean,

  // Recurrence
  GRU,
};

enum class PadMode : uint8_t {
  Constant = 0,
  Reflect = 1,
};

// POD attribute payload stored per graph node (kept small and backend-agnostic).
struct OpParams {
  int32_t i[10] = {0};
  float f[4] = {0.0f};
};

inline size_t DTypeSize(DType dt) {
  switch (dt) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
    case DType::I32: return 4;
    case DType::I64: return 8;
    case DType::U8: return 1;
  }
  return 0;
}

inline const char* DTypeName(DType dt) {
  switch (dt) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::BF16: return "bf16";
    case DType::I32: return "i32";
    case DType::I64: return "i64";
    case DType::U8: return "u8";
  }
  return "unknown";
}

inline const char* OpTypeName(OpType op) {
  switch (op) {
    case OpType::None: return "None";
    case OpType::ViewReshape: return "ViewReshape";
    case OpType::ViewTranspose: return "ViewTranspose";
    case OpType::ViewSlice: return "ViewSlice";
    case OpType::Contiguous: return "Contiguous";
    case OpType::Concat: return "Concat";
    case OpType::Split: return "Split";
    case OpType::Flip: return "Flip";
    case OpType::Pad: return "Pad";
    case OpType::UpsampleNearest1D: return "UpsampleNearest1D";
    case OpType::Cast: return "Cast";
    case OpType::Embedding: return "Embedding";
    case OpType::Add: return "Add";
    case OpType::Sub: return "Sub";
    case OpType::Mul: return "Mul";
    case OpType::Div: return "Div";
    case OpType::Scale: return "Scale";
    case OpType::Exp: return "Exp";
    case OpType::Log: return "Log";
    case OpType::Clamp: return "Clamp";
    case OpType::ReLU: return "ReLU";
    case OpType::LeakyReLU: return "LeakyReLU";
    case OpType::GELU: return "GELU";
    case OpType::SiLU: return "SiLU";
    case OpType::GLU: return "GLU";
    case OpType::Sigmoid: return "Sigmoid";
    case OpType::Tanh: return "Tanh";
    case OpType::Softmax: return "Softmax";
    case OpType::LayerNorm: return "LayerNorm";
    case OpType::GroupNorm: return "GroupNorm";
    case OpType::BatchNorm2D: return "BatchNorm2D";
    case OpType::MatMul: return "MatMul";
    case OpType::Linear: return "Linear";
    case OpType::Conv1D: return "Conv1D";
    case OpType::ConvTranspose1D: return "ConvTranspose1D";
    case OpType::Conv2D: return "Conv2D";
    case OpType::ConvTranspose2D: return "ConvTranspose2D";
    case OpType::AvgPool2D: return "AvgPool2D";
    case OpType::MaxPool2D: return "MaxPool2D";
    case OpType::ReduceMax: return "ReduceMax";
    case OpType::ReduceMean: return "ReduceMean";
    case OpType::GRU: return "GRU";
  }
  return "Unknown";
}

inline bool IsViewOp(OpType op) {
  return op == OpType::ViewReshape || op == OpType::ViewTranspose || op == OpType::ViewSlice;
}

// IEEE 754 binary16 / bfloat16 conversion helpers (host-portable, no intrinsics required).
float F16ToF32(uint16_t h);
uint16_t F32ToF16(float f);
float BF16ToF32(uint16_t b);
uint16_t F32ToBF16(float f);

}  // namespace rvc::rt
