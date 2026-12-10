#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "rt/backend.h"
#include "rt/graph.h"
#include "rt/tensor.h"

using namespace rvc::rt;

namespace {

int g_failures = 0;

void ExpectNear(float actual, float expected, float tol, const char* label) {
  const float diff = std::fabs(actual - expected);
  if (diff > tol || std::isnan(actual)) {
    std::fprintf(stderr, "FAIL [%s]: got %.7f expected %.7f (diff %.7f > %.7f)\n",
                 label, actual, expected, diff, tol);
    ++g_failures;
  }
}

void ExpectTrue(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s]\n", label);
    ++g_failures;
  }
}

void TestFloat16AndBF16() {
  const float vals[] = {0.0f, -0.0f, 1.0f, -2.5f, 0.0001f, 65504.0f, 3.14159f};
  for (float v : vals) {
    const float h = F16ToF32(F32ToF16(v));
    ExpectNear(h, v, std::max(1e-3f * std::fabs(v), 1e-4f), "f16_roundtrip");
    const float b = BF16ToF32(F32ToBF16(v));
    ExpectNear(b, v, std::max(1e-2f * std::fabs(v), 1e-4f), "bf16_roundtrip");
  }
}

void TestStridedViewsAndMatMul() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  Graph g;

  // a: [2, 3], b: [2, 3] -> b^T is [3, 2] (non-contiguous view) -> a @ b^T is [2, 2]
  Tensor a = Tensor::CreateHost(DType::F32, {2, 3}, TensorRole::Constant);
  Tensor b = Tensor::CreateHost(DType::F32, {2, 3}, TensorRole::Constant);
  float av[] = {1, 2, 3, 4, 5, 6};
  float bv[] = {7, 8, 9, 10, 11, 12};
  for (int i = 0; i < 6; ++i) {
    a.data_as<float>()[i] = av[i];
    b.data_as<float>()[i] = bv[i];
  }

  Tensor* bt = g.Transpose(&b, 0, 1);
  ExpectTrue(!bt->is_contiguous(), "transpose_non_contiguous");
  Tensor* c = g.MatMul(&a, bt);
  ExpectTrue(g.Execute(c, *backend), "exec_matmul_strided");

  // [1,2,3].[7,8,9]=50, [1,2,3].[10,11,12]=68, [4,5,6].[7,8,9]=122, [4,5,6].[10,11,12]=167
  ExpectNear(c->ReadF32At(0, 0), 50.0f, 1e-5f, "matmul[0,0]");
  ExpectNear(c->ReadF32At(0, 1), 68.0f, 1e-5f, "matmul[0,1]");
  ExpectNear(c->ReadF32At(1, 0), 122.0f, 1e-5f, "matmul[1,0]");
  ExpectNear(c->ReadF32At(1, 1), 167.0f, 1e-5f, "matmul[1,1]");
}

void TestBroadcastAndActivations() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  Graph g;

  Tensor x = Tensor::CreateHost(DType::F32, {2, 3}, TensorRole::Constant);
  Tensor bias = Tensor::CreateHost(DType::F32, {3}, TensorRole::Constant);
  float xv[] = {-2.0f, 0.0f, 2.0f, -1.0f, 1.0f, 3.0f};
  float bv[] = {1.0f, 0.5f, -1.0f};
  for (int i = 0; i < 6; ++i) x.data_as<float>()[i] = xv[i];
  for (int i = 0; i < 3; ++i) bias.data_as<float>()[i] = bv[i];

  Tensor* sum = g.Add(&x, &bias);
  Tensor* act = g.LeakyReLU(sum, 0.1f);
  Tensor* sm = g.Softmax(act, -1);
  ExpectTrue(g.Execute(sm, *backend), "exec_broadcast_softmax");

  // Row 0: sum = [-1.0, 0.5, 1.0] -> leaky = [-0.1, 0.5, 1.0]
  const float e0 = std::exp(-0.1f), e1 = std::exp(0.5f), e2 = std::exp(1.0f);
  const float s0 = e0 + e1 + e2;
  ExpectNear(sm->ReadF32At(0, 0), e0 / s0, 1e-5f, "softmax[0,0]");
  ExpectNear(sm->ReadF32At(0, 1), e1 / s0, 1e-5f, "softmax[0,1]");
  ExpectNear(sm->ReadF32At(0, 2), e2 / s0, 1e-5f, "softmax[0,2]");

  // Test GELU exact: GELU(1.0) = 0.5 * 1.0 * (1 + erf(1/sqrt(2))) ≈ 0.84134475
  Graph g2;
  Tensor gx = Tensor::CreateHost(DType::F32, {1}, TensorRole::Constant);
  gx.data_as<float>()[0] = 1.0f;
  Tensor* gy = g2.GELU(&gx);
  ExpectTrue(g2.Execute(gy, *backend), "exec_gelu");
  ExpectNear(gy->ReadF32At(0), 0.84134475f, 1e-5f, "gelu(1.0)");
}

void TestConv1DAndConvTranspose1D() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  Graph g;

  // x: [1, 2, 4], groups=2, K=2, dilation=2, pad=1, stride=1
  Tensor x = Tensor::CreateHost(DType::F32, {1, 2, 4}, TensorRole::Constant);
  Tensor w = Tensor::CreateHost(DType::F32, {2, 1, 2}, TensorRole::Param);
  Tensor b = Tensor::CreateHost(DType::F32, {2}, TensorRole::Param);
  for (int i = 0; i < 4; ++i) {
    x.WriteF32At(static_cast<float>(i + 1), 0, 0, i);      // [1,2,3,4]
    x.WriteF32At(static_cast<float>(10 + i), 0, 1, i);     // [10,11,12,13]
  }
  w.WriteF32At(1.0f, 0, 0, 0);
  w.WriteF32At(2.0f, 0, 0, 1);
  w.WriteF32At(-1.0f, 1, 0, 0);
  w.WriteF32At(1.0f, 1, 0, 1);
  b.WriteF32At(0.5f, 0);
  b.WriteF32At(-0.5f, 1);

  Tensor* y = g.Conv1D(&x, &w, &b, /*stride=*/1, /*padding=*/1, /*dilation=*/2, /*groups=*/2);
  ExpectTrue(g.Execute(y, *backend), "exec_conv1d_grouped_dilated");
  ExpectTrue(y->shape[2] == 4, "conv1d_lout");
  // c=0, l=0: il=-1(0)*1 + il=1(2)*2 + 0.5 = 4.5
  // c=0, l=1: il=0(1)*1 + il=2(3)*2 + 0.5 = 7.5
  ExpectNear(y->ReadF32At(0, 0, 0), 4.5f, 1e-5f, "conv1d[0,0,0]");
  ExpectNear(y->ReadF32At(0, 0, 1), 7.5f, 1e-5f, "conv1d[0,0,1]");
  // c=1, l=1: il=0(10)*(-1) + il=2(12)*1 - 0.5 = 1.5
  ExpectNear(y->ReadF32At(0, 1, 1), 1.5f, 1e-5f, "conv1d[0,1,1]");

  // ConvTranspose1D: x=[1,1,2] -> [1, 2], w=[1,1,3] -> [1,2,3], stride=2, pad=0
  Graph g2;
  Tensor tx = Tensor::CreateHost(DType::F32, {1, 1, 2}, TensorRole::Constant);
  Tensor tw = Tensor::CreateHost(DType::F32, {1, 1, 3}, TensorRole::Param);
  tx.WriteF32At(1.0f, 0, 0, 0);
  tx.WriteF32At(2.0f, 0, 0, 1);
  tw.WriteF32At(1.0f, 0, 0, 0);
  tw.WriteF32At(2.0f, 0, 0, 1);
  tw.WriteF32At(3.0f, 0, 0, 2);
  Tensor* ty = g2.ConvTranspose1D(&tx, &tw, nullptr, /*stride=*/2, /*padding=*/0);
  ExpectTrue(g2.Execute(ty, *backend), "exec_conv_transpose_1d");
  // Expected length: (2-1)*2 + 3 = 5 -> [1, 2, 3+2, 4, 6] = [1, 2, 5, 4, 6]
  ExpectTrue(ty->shape[2] == 5, "convt1d_lout");
  ExpectNear(ty->ReadF32At(0, 0, 0), 1.0f, 1e-5f, "convt1d[0]");
  ExpectNear(ty->ReadF32At(0, 0, 2), 5.0f, 1e-5f, "convt1d[2]");
  ExpectNear(ty->ReadF32At(0, 0, 4), 6.0f, 1e-5f, "convt1d[4]");
}

void TestNormsAndGRU() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  Graph g;

  // LayerNorm on [1, 4] = [1, 2, 3, 4], mean=2.5, var=1.25
  Tensor x = Tensor::CreateHost(DType::F32, {1, 4}, TensorRole::Constant);
  for (int i = 0; i < 4; ++i) x.WriteF32At(static_cast<float>(i + 1), 0, i);
  Tensor* ln = g.LayerNorm(&x, nullptr, nullptr, 1e-5f);
  ExpectTrue(g.Execute(ln, *backend), "exec_layernorm");
  const float inv = 1.0f / std::sqrt(1.25f + 1e-5f);
  ExpectNear(ln->ReadF32At(0, 0), -1.5f * inv, 1e-5f, "ln[0]");
  ExpectNear(ln->ReadF32At(0, 3), 1.5f * inv, 1e-5f, "ln[3]");

  // BiGRU with B=1, T=2, I=1, H=1, all zero hh weights -> closed-form check
  Graph g2;
  Tensor gx = Tensor::CreateHost(DType::F32, {1, 2, 1}, TensorRole::Constant);
  gx.WriteF32At(1.0f, 0, 0, 0);
  gx.WriteF32At(2.0f, 0, 1, 0);
  Tensor w_ih = Tensor::CreateHost(DType::F32, {3, 1}, TensorRole::Param);
  Tensor w_hh = Tensor::CreateHost(DType::F32, {3, 1}, TensorRole::Param);
  Tensor b_ih = Tensor::CreateHost(DType::F32, {3}, TensorRole::Param);
  Tensor b_hh = Tensor::CreateHost(DType::F32, {3}, TensorRole::Param);
  // r=0, z=0 -> sigmoid(0)=0.5; n = tanh(x * 1.0)
  w_ih.WriteF32At(1.0f, 2, 0);

  Tensor* gru_out = g2.GRU(&gx, &w_ih, &w_hh, &b_ih, &b_hh, &w_ih, &w_hh, &b_ih, &b_hh);
  ExpectTrue(g2.Execute(gru_out, *backend), "exec_bigru");
  ExpectTrue(gru_out->shape[2] == 2, "bigru_out_dim");

  // Forward t=0: h0 = 0.5 * tanh(1)
  const float f0 = 0.5f * std::tanh(1.0f);
  // Forward t=1: h1 = 0.5 * tanh(2) + 0.5 * f0
  const float f1 = 0.5f * std::tanh(2.0f) + 0.5f * f0;
  // Reverse t=1: hr1 = 0.5 * tanh(2)
  const float r1 = 0.5f * std::tanh(2.0f);
  // Reverse t=0: hr0 = 0.5 * tanh(1) + 0.5 * r1
  const float r0 = 0.5f * std::tanh(1.0f) + 0.5f * r1;

  ExpectNear(gru_out->ReadF32At(0, 0, 0), f0, 1e-5f, "bigru_fwd[0]");
  ExpectNear(gru_out->ReadF32At(0, 1, 0), f1, 1e-5f, "bigru_fwd[1]");
  ExpectNear(gru_out->ReadF32At(0, 0, 1), r0, 1e-5f, "bigru_rev[0]");
  ExpectNear(gru_out->ReadF32At(0, 1, 1), r1, 1e-5f, "bigru_rev[1]");
}

void TestPadReflectAndFlip() {
  auto backend = CreateBackend(BackendKind::CpuRef);
  Graph g;
  Tensor x = Tensor::CreateHost(DType::F32, {1, 4}, TensorRole::Constant);
  for (int i = 0; i < 4; ++i) x.WriteF32At(static_cast<float>(i + 1), 0, i);  // [1,2,3,4]
  Tensor* padded = g.Pad(&x, {2, 2}, PadMode::Reflect);  // [3,2,1,2,3,4,3,2]
  Tensor* flipped = g.Flip(padded, 1);                   // [2,3,4,3,2,1,2,3]
  ExpectTrue(g.Execute(flipped, *backend), "exec_pad_flip");
  const float exp[] = {2, 3, 4, 3, 2, 1, 2, 3};
  for (int i = 0; i < 8; ++i) {
    ExpectNear(flipped->ReadF32At(0, i), exp[i], 1e-5f, "pad_reflect_flip");
  }
}

}  // namespace

int main() {
  TestFloat16AndBF16();
  TestStridedViewsAndMatMul();
  TestBroadcastAndActivations();
  TestConv1DAndConvTranspose1D();
  TestNormsAndGRU();
  TestPadReflectAndFlip();

  if (g_failures == 0) {
    std::printf("test_rt_ops: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_rt_ops: %d FAILURES\n", g_failures);
  return 1;
}
