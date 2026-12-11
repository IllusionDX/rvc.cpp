#include "models/crepe.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rvc::models {

rt::Tensor* CrepeModel::ReqParam(const std::string& key, std::string* err) {
  rt::Tensor* t = ckpt_.Find(key);
  if (!t && err) *err = "crepe missing required parameter: " + key;
  return t;
}

bool CrepeModel::Load(const std::string& checkpoint_path, const CrepeConfig& cfg,
                      bool cast_to_f32, std::string* err) {
  loaded_ = false;
  cfg_ = cfg;

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = false;
  opts.cast_float_to_f32 = cast_to_f32;
  if (!ckpt_.Load(checkpoint_path, opts, err)) return false;

  for (int i = 1; i <= 6; ++i) {
    const std::string p = "conv" + std::to_string(i);
    if (!ReqParam(p + ".weight", err) || !ReqParam(p + ".bias", err) ||
        !ReqParam(p + "_BN.weight", err) || !ReqParam(p + "_BN.bias", err) ||
        !ReqParam(p + "_BN.running_mean", err) || !ReqParam(p + "_BN.running_var", err)) {
      return false;
    }
  }
  if (!ReqParam("classifier.weight", err) || !ReqParam("classifier.bias", err)) return false;

  // Capacity is determined by the first conv's out_channels / in_features.
  rt::Tensor* conv1_w = ReqParam("conv1.weight", nullptr);
  if (!conv1_w || conv1_w->ndim != 4) {
    if (err) *err = "crepe conv1.weight must be [out, in, kh, kw]";
    return false;
  }
  const int64_t out1 = conv1_w->shape[0];
  method_ = (out1 >= 512) ? PitchMethod::CrepeFull : PitchMethod::CrepeTiny;

  // torchcrepe builds its dithered cent table once per process (cached on the function);
  // mirror that here: one draw per estimator instance, reused for every EstimateF0 call.
  cent_table_.clear();
  if (cfg_.dither_decode) {
    cent_table_ = MakeDitheredCentTable(cfg_.n_bins, cfg_.cents_per_bin, 1997.3794084376191);
  }

  loaded_ = true;
  return true;
}

// One CREPE layer: F.pad(padding) -> Conv2d -> ReLU -> BatchNorm2d(eps) -> MaxPool2d(2,1).
// Graph has no MaxPool2D op yet; the pool is expressed as a strided Slice + max is not available,
// so this is implemented in the backend-neutral way used elsewhere: pool via Slice of even rows
// is wrong for max. NOTE: see graph.cpp — a MaxPool2D op must exist for CREPE. This function
// therefore requires it; until it lands, Load() above still validates the checkpoint.
rt::Tensor* CrepeModel::BuildLayer(rt::Graph& g, rt::Tensor* x, int layer,
                                   const std::vector<int32_t>& pad, std::string* err) {
  const std::string p = "conv" + std::to_string(layer);
  rt::Tensor* w = ReqParam(p + ".weight", err);
  rt::Tensor* b = ReqParam(p + ".bias", err);
  rt::Tensor* bn_w = ReqParam(p + "_BN.weight", err);
  rt::Tensor* bn_b = ReqParam(p + "_BN.bias", err);
  rt::Tensor* bn_m = ReqParam(p + "_BN.running_mean", err);
  rt::Tensor* bn_v = ReqParam(p + "_BN.running_var", err);
  if (!w || !b || !bn_w || !bn_b || !bn_m || !bn_v) return nullptr;

  // Conv2D kernel is [out, in, 512|64, 1], stride (4,1) for layer 1 else (1,1).
  const int stride_h = (layer == 1) ? 4 : 1;
  rt::Tensor* h = x;
  if (!pad.empty()) {
    // Graph::Pad takes flat PyTorch-order pairs {last_left, last_right, second_left, ...}.
    // torchcrepe layer(): first layer (0,0,254,254), rest (0,0,31,32) in (l,r,t,b) order,
    // i.e. pad width (last axis) by (0,0) and height (second-last) by (top,bottom).
    h = g.Pad(h, {0, 0, pad[2], pad[3]}, rt::PadMode::Constant, 0.0f);
  }
  h = g.Conv2D(h, w, b, stride_h, 1, 0, 0);
  h = g.ReLU(h);
  h = g.BatchNorm2D(h, bn_w, bn_b, bn_m, bn_v, cfg_.eps);
  // MaxPool2d((2,1),(2,1)) — requires Graph::MaxPool2D (added alongside this estimator).
  h = g.MaxPool2D(h, 2, 1, 2, 1, 0, 0);
  return h;
}

bool CrepeModel::EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                            std::vector<float>* out_f0, float threshold, std::string* err) {
  if (!loaded_ || !pcm_16k || num_samples == 0 || !out_f0) {
    if (err) *err = "crepe EstimateF0 invalid arguments or model not loaded";
    return false;
  }

  const int hop = cfg_.hop_length;
  const int win = cfg_.window_size;
  const int64_t n_frames = 1 + static_cast<int64_t>(num_samples) / hop;

  // Build frames exactly as torchcrepe.preprocess(pad=True): zero-pad 512 each side,
  // window 1024 starting at frame*hop, mean-center, divide by max(1e-10, std).
  std::vector<float> frames(static_cast<size_t>(n_frames * win), 0.0f);
  for (int64_t f = 0; f < n_frames; ++f) {
    float* dst = frames.data() + static_cast<size_t>(f * win);
    const int64_t start = f * hop - win / 2;
    double mean = 0.0;
    for (int i = 0; i < win; ++i) {
      const int64_t src = start + i;
      const float v = (src >= 0 && src < static_cast<int64_t>(num_samples))
                          ? pcm_16k[static_cast<size_t>(src)]
                          : 0.0f;
      dst[i] = v;
      mean += v;
    }
    mean /= win;
    double var = 0.0;
    for (int i = 0; i < win; ++i) {
      const double d = static_cast<double>(dst[i]) - mean;
      var += d * d;
    }
    const double stddev = std::sqrt(var / win);
    const double scale = std::max(1e-10, stddev);
    for (int i = 0; i < win; ++i) dst[i] = static_cast<float>((dst[i] - mean) / scale);
  }

  rt::Tensor input = rt::Tensor::CreateHost(rt::DType::F32, {n_frames, 1, win, 1},
                                            rt::TensorRole::Constant, "crepe_frames");
  std::memcpy(input.data_as<float>(), frames.data(), frames.size() * sizeof(float));

  rt::Graph g;
  rt::Tensor* x = &input;
  x = BuildLayer(g, x, 1, {0, 0, 254, 254}, err);
  if (!x) return false;
  for (int layer = 2; layer <= 6; ++layer) {
    x = BuildLayer(g, x, layer, {0, 0, 31, 32}, err);
    if (!x) return false;
  }

  rt::Tensor* w = ReqParam("classifier.weight", err);
  rt::Tensor* b = ReqParam("classifier.bias", err);
  if (!w || !b) return false;

  // After 6 layers of MaxPool2d(2,1): height 1024 -> 2 (tiny/full both end at in_features),
  // width stays 1. Flatten [B, C, H, 1] -> [B, H*C] in (C,H) order used by torchcrepe:
  // x.permute(0,2,1,3).reshape(-1, in_features).
  x = g.Permute(x, {0, 2, 1, 3});
  const int64_t in_features = x->shape[2] * x->shape[3] * x->shape[1] / x->shape[2] * x->shape[2];
  (void)in_features;
  // Flattened size is shape[2]*shape[1] (width=1). Read it directly from the permuted shape.
  const int64_t flat = x->shape[1] * x->shape[2] * x->shape[3];
  x = g.Reshape(x, {x->shape[0], flat});
  x = g.Linear(x, w, b);
  x = g.Sigmoid(x);

  if (!g.Execute(x, backend)) {
    if (err) *err = "crepe graph execution failed";
    return false;
  }

  constexpr double kBaseCents = 1997.3794084376191;  // 1200*log2(32.70/10)
  // torchcrepe.postprocess masks bins outside [fmin, fmax] before decoding; replicate as
  // an in-band bin range (bin_lo = floor(cents(fmin)), bin_hi = ceil(cents(fmax))).
  const double cpb = static_cast<double>(cfg_.cents_per_bin);
  const int64_t bin_lo =
      static_cast<int64_t>(std::floor((1200.0 * std::log2(cfg_.fmin / 10.0) - kBaseCents) / cpb));
  const int64_t bin_hi =
      static_cast<int64_t>(std::ceil((1200.0 * std::log2(cfg_.fmax / 10.0) - kBaseCents) / cpb));
  *out_f0 = DecodeSalience(x->data_as<float>(), n_frames, cfg_.n_bins, cfg_.cents_per_bin,
                           kBaseCents, threshold, bin_lo, bin_hi,
                           cent_table_.empty() ? nullptr : cent_table_.data());
  return true;
}

}  // namespace rvc::models
