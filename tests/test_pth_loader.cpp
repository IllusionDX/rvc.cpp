#include <cmath>
#include <cstdio>
#include <string>

#include "io/pth_loader.h"
#include "rvc.h"

using namespace rvc::io;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label, const std::string& detail = "") {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s] %s\n", label, detail.c_str());
    ++g_failures;
  }
}

void TestGeneratorCheckpoint() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/pretrained_v2/f0G40k.pth";
  PthCheckpoint ckpt;
  std::string err;
  PthLoadOptions opts;
  opts.fuse_weight_norm = false;
  opts.cast_float_to_f32 = false;

  ExpectTrue(ckpt.Load(path, opts, &err), "load_f0G40k", err);
  std::printf("f0G40k.pth: loaded %zu tensors\n", ckpt.tensor_count());
  ExpectTrue(ckpt.tensor_count() >= 500, "f0G40k_tensor_count");

  // Validate explicit config matching & mismatch detection
  ExpectTrue(ckpt.ValidateRvcConfig(2, 40000, 1, &err), "validate_v2_40k_f0", err);
  ExpectTrue(!ckpt.ValidateRvcConfig(1, 40000, 1, &err), "reject_v1_on_v2_ckpt");
  ExpectTrue(!ckpt.ValidateRvcConfig(2, 40000, 0, &err), "reject_nof0_on_f0_ckpt");

  // Verify raw weight_g / weight_v exist before fusion, and check L2 norm after fusion
  const auto* wg = ckpt.Find("dec.resblocks.0.convs1.0.weight_g");
  const auto* wv = ckpt.Find("dec.resblocks.0.convs1.0.weight_v");
  ExpectTrue(wg != nullptr && wv != nullptr, "has_raw_weight_norm");
  float g0 = wg ? wg->ReadF32At(0, 0, 0) : 0.0f;

  const size_t fused = ckpt.FuseWeightNorm(/*remove_originals=*/true);
  std::printf("f0G40k.pth: fused %zu weight_norm pairs\n", fused);
  ExpectTrue(fused >= 50, "f0G40k_fused_count");

  const auto* w = ckpt.Find("dec.resblocks.0.convs1.0.weight");
  ExpectTrue(w != nullptr, "has_fused_weight");
  if (w) {
    // L2 norm of w[0, :, :] must equal |g0|
    double norm_sq = 0.0;
    for (int64_t ci = 0; ci < w->shape[1]; ++ci) {
      for (int64_t k = 0; k < w->shape[2]; ++k) {
        const double val = w->ReadF32At(0, ci, k);
        norm_sq += val * val;
      }
    }
    const double diff = std::fabs(std::sqrt(norm_sq) - std::fabs(g0));
    ExpectTrue(diff < 1e-4, "fused_weight_l2_matches_g");
  }
}

void TestHubertCheckpoint() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/hubert_base/pytorch_model.bin";
  PthCheckpoint ckpt;
  std::string err;
  PthLoadOptions opts;
  opts.fuse_weight_norm = true;

  ExpectTrue(ckpt.Load(path, opts, &err), "load_hubert", err);
  std::printf("hubert_base/pytorch_model.bin: loaded %zu tensors\n", ckpt.tensor_count());
  ExpectTrue(ckpt.tensor_count() >= 200, "hubert_tensor_count");

  // Verify dim=2 weight_norm fusion on positional conv embedding
  const auto* pos_w = ckpt.Find("encoder.pos_conv_embed.conv.weight");
  ExpectTrue(pos_w != nullptr, "hubert_pos_conv_fused");
  if (pos_w) {
    ExpectTrue(pos_w->ndim == 3 && pos_w->shape[0] == 768 && pos_w->shape[2] == 128,
               "hubert_pos_conv_shape");
  }
}

void TestRmvpeCheckpoint() {
  const std::string path = std::string(RVC_ASSETS_DIR) + "/rmvpe.pt";
  PthCheckpoint ckpt;
  std::string err;
  ExpectTrue(ckpt.Load(path, {}, &err), "load_rmvpe", err);
  std::printf("rmvpe.pt: loaded %zu tensors\n", ckpt.tensor_count());
  ExpectTrue(ckpt.tensor_count() >= 100, "rmvpe_tensor_count");
}

void TestCApiLifecycle() {
  rvc_model_config_t cfg;
  rvc_model_config_default(&cfg);
  const std::string gen_path = std::string(RVC_ASSETS_DIR) + "/pretrained_v2/f0G40k.pth";
  cfg.generator_path = gen_path.c_str();

  rvc_context_t* ctx = nullptr;
  rvc_status_t st = rvc_create(&cfg, &ctx);
  ExpectTrue(st == RVC_OK && ctx != nullptr, "c_api_create", rvc_status_string(st));
  rvc_destroy(ctx);
}

}  // namespace

int main() {
  TestGeneratorCheckpoint();
  TestHubertCheckpoint();
  TestRmvpeCheckpoint();
  TestCApiLifecycle();

  if (g_failures == 0) {
    std::printf("test_pth_loader: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_pth_loader: %d FAILURES\n", g_failures);
  return 1;
}
