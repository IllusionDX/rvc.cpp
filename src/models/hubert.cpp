#include "models/hubert.h"

#include <cmath>
#include <cstring>

namespace rvc::models {

namespace {

constexpr int kConvKernels[7] = {10, 3, 3, 3, 3, 2, 2};
constexpr int kConvStrides[7] = {5, 2, 2, 2, 2, 2, 2};

}  // namespace

rt::Tensor* HubertModel::ReqParam(const std::string& key, std::string* err) {
  rt::Tensor* t = ckpt_.Find(key);
  if (!t && err) {
    *err = "hubert missing required parameter: " + key;
  }
  return t;
}

bool HubertModel::Load(const std::string& checkpoint_path, const HubertConfig& cfg, bool cast_to_f32,
                       std::string* err) {
  loaded_ = false;
  cfg_ = cfg;

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = true;
  opts.cast_float_to_f32 = cast_to_f32;

  if (!ckpt_.Load(checkpoint_path, opts, err)) {
    return false;
  }

  // Sanity-check essential weights up front so missing keys fail at Load() time.
  if (!ReqParam("feature_extractor.conv_layers.0.conv.weight", err) ||
      !ReqParam("feature_projection.projection.weight", err) ||
      !ReqParam("encoder.pos_conv_embed.conv.weight", err) ||
      !ReqParam("encoder.layer_norm.weight", err)) {
    return false;
  }
  if (cfg_.use_final_proj && !ReqParam("final_proj.weight", err)) {
    return false;
  }

  loaded_ = true;
  return true;
}

rt::Tensor* HubertModel::BuildGraph(rt::Graph& g, rt::Tensor* audio_16k, std::string* err) {
  if (!loaded_) {
    if (err) *err = "hubert model is not loaded";
    return nullptr;
  }
  if (!audio_16k || audio_16k->ndim != 3 || audio_16k->shape[1] != 1) {
    if (err) *err = "hubert expects input shape [B, 1, L]";
    return nullptr;
  }

  // 1. Convolutional feature extractor (7 Conv1D layers, total stride 320 -> 50 Hz at 16 kHz).
  rt::Tensor* x = audio_16k;
  for (int i = 0; i < cfg_.num_conv_layers; ++i) {
    const std::string base = "feature_extractor.conv_layers." + std::to_string(i);
    rt::Tensor* conv_w = ReqParam(base + ".conv.weight", err);
    if (!conv_w) return nullptr;
    rt::Tensor* conv_b = ckpt_.Find(base + ".conv.bias");  // nullptr when conv_bias=false

    x = g.Conv1D(x, conv_w, conv_b, kConvStrides[i], /*padding=*/0, /*dilation=*/1, /*groups=*/1);

    // Layer 0 uses GroupNorm(num_groups=512, C=512) (equiv. to InstanceNorm1d per channel).
    if (i == 0) {
      rt::Tensor* gn_w = ReqParam(base + ".layer_norm.weight", err);
      rt::Tensor* gn_b = ReqParam(base + ".layer_norm.bias", err);
      if (!gn_w || !gn_b) return nullptr;
      x = g.GroupNorm(x, static_cast<int>(x->shape[1]), gn_w, gn_b, cfg_.layer_norm_eps);
    }
    x = g.GELU(x);
  }

  // 2. Feature projection: [B, 512, T] -> [B, T, 512] -> LayerNorm -> Linear(512 -> 768)
  x = g.Transpose(x, 1, 2);
  {
    rt::Tensor* ln_w = ReqParam("feature_projection.layer_norm.weight", err);
    rt::Tensor* ln_b = ReqParam("feature_projection.layer_norm.bias", err);
    rt::Tensor* pr_w = ReqParam("feature_projection.projection.weight", err);
    rt::Tensor* pr_b = ReqParam("feature_projection.projection.bias", err);
    if (!ln_w || !ln_b || !pr_w || !pr_b) return nullptr;

    x = g.LayerNorm(x, ln_w, ln_b, cfg_.layer_norm_eps);
    x = g.Linear(x, pr_w, pr_b);
  }

  // 3. Positional convolutional embedding (SamePadLayer for even kernel=128) + residual + LayerNorm
  const int64_t B = x->shape[0];
  const int64_t T = x->shape[1];
  const int64_t H = cfg_.hidden_size;
  const int64_t num_heads = cfg_.num_heads;
  const int64_t head_dim = H / num_heads;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  {
    rt::Tensor* pos_w = ReqParam("encoder.pos_conv_embed.conv.weight", err);
    rt::Tensor* pos_b = ReqParam("encoder.pos_conv_embed.conv.bias", err);
    rt::Tensor* enc_ln_w = ReqParam("encoder.layer_norm.weight", err);
    rt::Tensor* enc_ln_b = ReqParam("encoder.layer_norm.bias", err);
    if (!pos_w || !pos_b || !enc_ln_w || !enc_ln_b) return nullptr;

    rt::Tensor* pos = g.Transpose(x, 1, 2);  // [B, 768, T]
    pos = g.Conv1D(pos, pos_w, pos_b, /*stride=*/1, /*padding=*/cfg_.pos_conv_kernel / 2,
                   /*dilation=*/1, /*groups=*/cfg_.pos_conv_groups);
    // SamePadLayer: even kernel_size produces T+1 frames; drop the last frame.
    if (pos->shape[2] > T) {
      pos = g.Slice(pos, 2, 0, T);
    }
    pos = g.GELU(pos);
    pos = g.Transpose(pos, 1, 2);  // [B, T, 768]

    x = g.Add(x, pos);
    x = g.LayerNorm(x, enc_ln_w, enc_ln_b, cfg_.layer_norm_eps);
  }

  // 4. Transformer encoder stack (post-LN: do_stable_layer_norm = false)
  for (int layer = 0; layer < cfg_.output_layer; ++layer) {
    const std::string p = "encoder.layers." + std::to_string(layer);

    rt::Tensor* q_w = ReqParam(p + ".attention.q_proj.weight", err);
    rt::Tensor* q_b = ReqParam(p + ".attention.q_proj.bias", err);
    rt::Tensor* k_w = ReqParam(p + ".attention.k_proj.weight", err);
    rt::Tensor* k_b = ReqParam(p + ".attention.k_proj.bias", err);
    rt::Tensor* v_w = ReqParam(p + ".attention.v_proj.weight", err);
    rt::Tensor* v_b = ReqParam(p + ".attention.v_proj.bias", err);
    rt::Tensor* o_w = ReqParam(p + ".attention.out_proj.weight", err);
    rt::Tensor* o_b = ReqParam(p + ".attention.out_proj.bias", err);
    rt::Tensor* ln1_w = ReqParam(p + ".layer_norm.weight", err);
    rt::Tensor* ln1_b = ReqParam(p + ".layer_norm.bias", err);
    rt::Tensor* ff1_w = ReqParam(p + ".feed_forward.intermediate_dense.weight", err);
    rt::Tensor* ff1_b = ReqParam(p + ".feed_forward.intermediate_dense.bias", err);
    rt::Tensor* ff2_w = ReqParam(p + ".feed_forward.output_dense.weight", err);
    rt::Tensor* ff2_b = ReqParam(p + ".feed_forward.output_dense.bias", err);
    rt::Tensor* ln2_w = ReqParam(p + ".final_layer_norm.weight", err);
    rt::Tensor* ln2_b = ReqParam(p + ".final_layer_norm.bias", err);
    if (!q_w || !q_b || !k_w || !k_b || !v_w || !v_b || !o_w || !o_b || !ln1_w || !ln1_b ||
        !ff1_w || !ff1_b || !ff2_w || !ff2_b || !ln2_w || !ln2_b) {
      return nullptr;
    }

    // Multi-head self-attention
    rt::Tensor* q = g.Linear(x, q_w, q_b);
    rt::Tensor* k = g.Linear(x, k_w, k_b);
    rt::Tensor* v = g.Linear(x, v_w, v_b);

    // [B, T, H] -> [B, T, heads, head_dim] -> [B, heads, T, head_dim]
    q = g.Permute(g.Reshape(q, {B, T, num_heads, head_dim}), {0, 2, 1, 3});
    // [B, heads, head_dim, T] for Q @ K^T
    k = g.Permute(g.Reshape(k, {B, T, num_heads, head_dim}), {0, 2, 3, 1});
    v = g.Permute(g.Reshape(v, {B, T, num_heads, head_dim}), {0, 2, 1, 3});

    rt::Tensor* scores = g.Scale(g.MatMul(q, k), attn_scale);
    rt::Tensor* probs = g.Softmax(scores, -1);
    rt::Tensor* ctx = g.MatMul(probs, v);  // [B, heads, T, head_dim]

    // [B, heads, T, head_dim] -> [B, T, heads, head_dim] -> [B, T, H]
    ctx = g.Reshape(g.Permute(ctx, {0, 2, 1, 3}), {B, T, H});
    rt::Tensor* attn_out = g.Linear(ctx, o_w, o_b);

    x = g.LayerNorm(g.Add(x, attn_out), ln1_w, ln1_b, cfg_.layer_norm_eps);

    // Feed-forward network
    rt::Tensor* ff = g.Linear(g.GELU(g.Linear(x, ff1_w, ff1_b)), ff2_w, ff2_b);
    x = g.LayerNorm(g.Add(x, ff), ln2_w, ln2_b, cfg_.layer_norm_eps);
  }

  // 5. Optional final projection (RVC v1: 768 -> 256)
  if (cfg_.use_final_proj) {
    rt::Tensor* fp_w = ReqParam("final_proj.weight", err);
    rt::Tensor* fp_b = ReqParam("final_proj.bias", err);
    if (!fp_w || !fp_b) return nullptr;
    x = g.Linear(x, fp_w, fp_b);
  }

  return x;
}

bool HubertModel::Forward(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                          rt::Tensor* out_features, std::string* err) {
  if (!pcm_16k || num_samples < 400 || !out_features) {
    if (err) *err = "hubert Forward requires at least 400 samples at 16 kHz";
    return false;
  }

  rt::Tensor input = rt::Tensor::CreateHost(
      rt::DType::F32, {1, 1, static_cast<int64_t>(num_samples)}, rt::TensorRole::Constant, "pcm");
  std::memcpy(input.data_as<float>(), pcm_16k, num_samples * sizeof(float));

  rt::Graph g;
  rt::Tensor* out_node = BuildGraph(g, &input, err);
  if (!out_node) return false;

  if (!g.Execute(out_node, backend)) {
    if (err) *err = "hubert graph execution failed on backend " + std::string(backend.name());
    return false;
  }

  // Copy result out of the temporary graph arena into caller-owned tensor.
  std::vector<int64_t> out_shape(out_node->shape, out_node->shape + out_node->ndim);
  *out_features = rt::Tensor::CreateHost(rt::DType::F32, out_shape, rt::TensorRole::Activation,
                                         "hubert_features");
  for (int64_t b = 0; b < out_node->shape[0]; ++b) {
    for (int64_t t = 0; t < out_node->shape[1]; ++t) {
      for (int64_t d = 0; d < out_node->shape[2]; ++d) {
        out_features->WriteF32At(out_node->ReadF32At(b, t, d), b, t, d);
      }
    }
  }
  return true;
}

}  // namespace rvc::models
