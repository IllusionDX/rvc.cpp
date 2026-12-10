#include "models/rmvpe.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/stft.h"

namespace rvc::models {

namespace {

// Librosa HTK Mel scale (htk=True, used by RMVPE MelSpectrogram)
double HzToMelHtk(double freq) {
  return 2595.0 * std::log10(1.0 + freq / 700.0);
}

double MelToHzHtk(double mel) {
  return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

int64_t ReflectIdx(int64_t idx, int64_t len) {
  if (len <= 1) return 0;
  while (idx < 0 || idx >= len) {
    if (idx < 0) idx = -idx;
    if (idx >= len) idx = 2 * len - 2 - idx;
  }
  return idx;
}

}  // namespace

void RmvpeModel::InitMelFilterbank() {
  const int n_freqs = cfg_.n_fft / 2 + 1;
  mel_basis_.assign(static_cast<size_t>(cfg_.n_mels * n_freqs), 0.0f);

  std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
  for (int i = 0; i < n_freqs; ++i) {
    fft_freqs[static_cast<size_t>(i)] =
        static_cast<double>(i) * static_cast<double>(cfg_.sample_rate) / cfg_.n_fft;
  }

  const double min_mel = HzToMelHtk(cfg_.fmin);
  const double max_mel = HzToMelHtk(cfg_.fmax);
  std::vector<double> mel_f(static_cast<size_t>(cfg_.n_mels + 2));
  for (int i = 0; i < cfg_.n_mels + 2; ++i) {
    const double m = min_mel + (max_mel - min_mel) * i / (cfg_.n_mels + 1);
    mel_f[static_cast<size_t>(i)] = MelToHzHtk(m);
  }

  for (int m = 0; m < cfg_.n_mels; ++m) {
    const double f_left = mel_f[static_cast<size_t>(m)];
    const double f_center = mel_f[static_cast<size_t>(m + 1)];
    const double f_right = mel_f[static_cast<size_t>(m + 2)];
    const double enorm = 2.0 / (f_right - f_left);  // Slaney area normalization

    for (int k = 0; k < n_freqs; ++k) {
      const double f = fft_freqs[static_cast<size_t>(k)];
      double w = 0.0;
      if (f > f_left && f <= f_center) {
        w = (f - f_left) / (f_center - f_left);
      } else if (f > f_center && f < f_right) {
        w = (f_right - f) / (f_right - f_center);
      }
      mel_basis_[static_cast<size_t>(m * n_freqs + k)] = static_cast<float>(w * enorm);
    }
  }

  hann_win_ = HannWindow(cfg_.n_fft);
}

rt::Tensor* RmvpeModel::ReqParam(const std::string& key, std::string* err) {
  rt::Tensor* t = ckpt_.Find(key);
  if (!t && err) {
    *err = "rmvpe missing required parameter: " + key;
  }
  return t;
}

bool RmvpeModel::Load(const std::string& checkpoint_path, const RmvpeConfig& cfg, bool cast_to_f32,
                      std::string* err) {
  loaded_ = false;
  cfg_ = cfg;
  InitMelFilterbank();

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = false;
  opts.cast_float_to_f32 = cast_to_f32;

  if (!ckpt_.Load(checkpoint_path, opts, err)) {
    return false;
  }

  if (!ReqParam("unet.encoder.bn.weight", err) || !ReqParam("cnn.weight", err) ||
      !ReqParam("fc.0.gru.weight_ih_l0", err) || !ReqParam("fc.1.weight", err)) {
    return false;
  }

  loaded_ = true;
  return true;
}

rt::Tensor RmvpeModel::ComputeMel(const float* pcm_16k, size_t num_samples) const {
  const int n_fft = cfg_.n_fft;
  const int hop = cfg_.hop_length;
  const int pad = n_fft / 2;
  const int n_freqs = n_fft / 2 + 1;
  const int64_t n = static_cast<int64_t>(num_samples);
  const int64_t padded_len = n + 2 * pad;
  const int64_t n_frames = 1 + (padded_len - n_fft) / hop;

  rt::Tensor mel = rt::Tensor::CreateHost(rt::DType::F32, {1, 1, n_frames, cfg_.n_mels},
                                          rt::TensorRole::Constant, "rmvpe_mel");

  std::vector<Complex> buf(static_cast<size_t>(n_fft));
  std::vector<float> mag(static_cast<size_t>(n_freqs));

  for (int64_t t = 0; t < n_frames; ++t) {
    const int64_t start = t * hop - pad;
    for (int i = 0; i < n_fft; ++i) {
      const int64_t src = ReflectIdx(start + i, n);
      buf[static_cast<size_t>(i)] = {pcm_16k[src] * hann_win_[static_cast<size_t>(i)], 0.0f};
    }
    Fft(&buf, /*inverse=*/false);
    for (int k = 0; k < n_freqs; ++k) {
      const float re = buf[static_cast<size_t>(k)].re;
      const float im = buf[static_cast<size_t>(k)].im;
      mag[static_cast<size_t>(k)] = std::sqrt(re * re + im * im);
    }

    for (int m = 0; m < cfg_.n_mels; ++m) {
      const float* row = mel_basis_.data() + static_cast<size_t>(m * n_freqs);
      double acc = 0.0;
      for (int k = 0; k < n_freqs; ++k) {
        acc += static_cast<double>(row[k]) * static_cast<double>(mag[static_cast<size_t>(k)]);
      }
      const float log_val = std::log(std::max(static_cast<float>(acc), 1e-5f));
      mel.WriteF32At(log_val, 0, 0, t, m);
    }
  }
  return mel;
}

rt::Tensor* RmvpeModel::BuildConvBlockRes(rt::Graph& g, rt::Tensor* x, const std::string& prefix,
                                          std::string* err) {
  rt::Tensor* c0_w = ReqParam(prefix + ".conv.0.weight", err);
  rt::Tensor* bn0_w = ReqParam(prefix + ".conv.1.weight", err);
  rt::Tensor* bn0_b = ReqParam(prefix + ".conv.1.bias", err);
  rt::Tensor* bn0_m = ReqParam(prefix + ".conv.1.running_mean", err);
  rt::Tensor* bn0_v = ReqParam(prefix + ".conv.1.running_var", err);

  rt::Tensor* c1_w = ReqParam(prefix + ".conv.3.weight", err);
  rt::Tensor* bn1_w = ReqParam(prefix + ".conv.4.weight", err);
  rt::Tensor* bn1_b = ReqParam(prefix + ".conv.4.bias", err);
  rt::Tensor* bn1_m = ReqParam(prefix + ".conv.4.running_mean", err);
  rt::Tensor* bn1_v = ReqParam(prefix + ".conv.4.running_var", err);

  if (!c0_w || !bn0_w || !bn0_b || !bn0_m || !bn0_v || !c1_w || !bn1_w || !bn1_b || !bn1_m ||
      !bn1_v) {
    return nullptr;
  }

  rt::Tensor* h = g.Conv2D(x, c0_w, nullptr, 1, 1, 1, 1);
  h = g.BatchNorm2D(h, bn0_w, bn0_b, bn0_m, bn0_v, cfg_.bn_eps);
  h = g.ReLU(h);

  h = g.Conv2D(h, c1_w, nullptr, 1, 1, 1, 1);
  h = g.BatchNorm2D(h, bn1_w, bn1_b, bn1_m, bn1_v, cfg_.bn_eps);
  h = g.ReLU(h);

  rt::Tensor* sc_w = ckpt_.Find(prefix + ".shortcut.weight");
  if (sc_w) {
    rt::Tensor* sc_b = ckpt_.Find(prefix + ".shortcut.bias");
    rt::Tensor* sc = g.Conv2D(x, sc_w, sc_b, 1, 1, 0, 0);
    return g.Add(h, sc);
  }
  return g.Add(h, x);
}

rt::Tensor* RmvpeModel::BuildGraph(rt::Graph& g, rt::Tensor* mel_padded, std::string* err) {
  if (!loaded_) {
    if (err) *err = "rmvpe model is not loaded";
    return nullptr;
  }
  if (!mel_padded || mel_padded->ndim != 4 || mel_padded->shape[1] != 1 ||
      mel_padded->shape[3] != cfg_.n_mels || (mel_padded->shape[2] % 32) != 0) {
    if (err) *err = "rmvpe expects padded mel shape [B, 1, T_pad (mult of 32), 128]";
    return nullptr;
  }

  // 1. Initial BatchNorm2d
  rt::Tensor* x = g.BatchNorm2D(
      mel_padded, ReqParam("unet.encoder.bn.weight", err), ReqParam("unet.encoder.bn.bias", err),
      ReqParam("unet.encoder.bn.running_mean", err), ReqParam("unet.encoder.bn.running_var", err),
      cfg_.bn_eps);
  if (!x) return nullptr;

  // 2. DeepUnet Encoder (5 stages, each 4 ConvBlockRes + AvgPool2d(2,2))
  std::vector<rt::Tensor*> skips;
  skips.reserve(static_cast<size_t>(cfg_.n_encoder_layers));
  for (int i = 0; i < cfg_.n_encoder_layers; ++i) {
    for (int b = 0; b < cfg_.n_blocks_per_layer; ++b) {
      const std::string p =
          "unet.encoder.layers." + std::to_string(i) + ".conv." + std::to_string(b);
      x = BuildConvBlockRes(g, x, p, err);
      if (!x) return nullptr;
    }
    skips.push_back(x);
    x = g.AvgPool2D(x, 2, 2, 2, 2, 0, 0);
  }

  // 3. DeepUnet Intermediate (4 stages, each 4 ConvBlockRes, no pooling)
  for (int i = 0; i < cfg_.n_intermediate_layers; ++i) {
    for (int b = 0; b < cfg_.n_blocks_per_layer; ++b) {
      const std::string p =
          "unet.intermediate.layers." + std::to_string(i) + ".conv." + std::to_string(b);
      x = BuildConvBlockRes(g, x, p, err);
      if (!x) return nullptr;
    }
  }

  // 4. DeepUnet Decoder (5 stages: ConvTranspose2d + BN + ReLU -> Concat(skip) -> 4 ConvBlockRes)
  for (int i = 0; i < cfg_.n_encoder_layers; ++i) {
    const std::string base = "unet.decoder.layers." + std::to_string(i);
    rt::Tensor* ct_w = ReqParam(base + ".conv1.0.weight", err);
    rt::Tensor* bn_w = ReqParam(base + ".conv1.1.weight", err);
    rt::Tensor* bn_b = ReqParam(base + ".conv1.1.bias", err);
    rt::Tensor* bn_m = ReqParam(base + ".conv1.1.running_mean", err);
    rt::Tensor* bn_v = ReqParam(base + ".conv1.1.running_var", err);
    if (!ct_w || !bn_w || !bn_b || !bn_m || !bn_v) return nullptr;

    // Kernel 3x3 uses pad=1, out_pad=1; kernel 2x2 uses pad=0, out_pad=0.
    const int kh = static_cast<int>(ct_w->shape[2]);
    const int pad = (kh == 3) ? 1 : 0;
    const int out_pad = (kh == 3) ? 1 : 0;

    x = g.ConvTranspose2D(x, ct_w, nullptr, 2, 2, pad, pad, out_pad, out_pad);
    x = g.BatchNorm2D(x, bn_w, bn_b, bn_m, bn_v, cfg_.bn_eps);
    x = g.ReLU(x);

    rt::Tensor* skip = skips[static_cast<size_t>(cfg_.n_encoder_layers - 1 - i)];
    x = g.Concat({x, skip}, 1);

    for (int b = 0; b < cfg_.n_blocks_per_layer; ++b) {
      x = BuildConvBlockRes(g, x, base + ".conv2." + std::to_string(b), err);
      if (!x) return nullptr;
    }
  }

  // 5. Output CNN: [B, 16, T_pad, 128] -> [B, 3, T_pad, 128] -> [B, T_pad, 384]
  rt::Tensor* cnn_w = ReqParam("cnn.weight", err);
  rt::Tensor* cnn_b = ReqParam("cnn.bias", err);
  if (!cnn_w || !cnn_b) return nullptr;
  const int cnn_pad_h = static_cast<int>(cnn_w->shape[2]) / 2;
  const int cnn_pad_w = static_cast<int>(cnn_w->shape[3]) / 2;
  x = g.Conv2D(x, cnn_w, cnn_b, 1, 1, cnn_pad_h, cnn_pad_w);

  const int64_t B = x->shape[0];
  const int64_t C = x->shape[1];
  const int64_t T_pad = x->shape[2];
  const int64_t M = x->shape[3];
  x = g.Reshape(g.Transpose(x, 1, 2), {B, T_pad, C * M});

  // 6. BiGRU + Linear(512 -> 360) + Sigmoid
  rt::Tensor* w_ih = ReqParam("fc.0.gru.weight_ih_l0", err);
  rt::Tensor* w_hh = ReqParam("fc.0.gru.weight_hh_l0", err);
  rt::Tensor* b_ih = ReqParam("fc.0.gru.bias_ih_l0", err);
  rt::Tensor* b_hh = ReqParam("fc.0.gru.bias_hh_l0", err);
  rt::Tensor* w_ih_r = ReqParam("fc.0.gru.weight_ih_l0_reverse", err);
  rt::Tensor* w_hh_r = ReqParam("fc.0.gru.weight_hh_l0_reverse", err);
  rt::Tensor* b_ih_r = ReqParam("fc.0.gru.bias_ih_l0_reverse", err);
  rt::Tensor* b_hh_r = ReqParam("fc.0.gru.bias_hh_l0_reverse", err);
  rt::Tensor* fc_w = ReqParam("fc.1.weight", err);
  rt::Tensor* fc_b = ReqParam("fc.1.bias", err);
  if (!w_ih || !w_hh || !b_ih || !b_hh || !w_ih_r || !w_hh_r || !b_ih_r || !b_hh_r || !fc_w ||
      !fc_b) {
    return nullptr;
  }

  x = g.GRU(x, w_ih, w_hh, b_ih, b_hh, w_ih_r, w_hh_r, b_ih_r, b_hh_r);
  x = g.Linear(x, fc_w, fc_b);
  x = g.Sigmoid(x);
  return x;
}

bool RmvpeModel::EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                            std::vector<float>* out_f0, float threshold, std::string* err) {
  if (!loaded_ || !pcm_16k || num_samples == 0 || !out_f0) {
    if (err) *err = "rmvpe EstimateF0 invalid arguments or model not loaded";
    return false;
  }

  rt::Tensor mel = ComputeMel(pcm_16k, num_samples);
  const int64_t n_frames = mel.shape[2];
  const int64_t pad_t = (32 - (n_frames % 32)) % 32;
  const int64_t t_pad = n_frames + pad_t;

  rt::Tensor mel_padded = rt::Tensor::CreateHost(rt::DType::F32, {1, 1, t_pad, cfg_.n_mels},
                                                 rt::TensorRole::Constant, "rmvpe_mel_pad");
  for (int64_t t = 0; t < t_pad; ++t) {
    const int64_t src_t = (t < n_frames) ? t : ReflectIdx(t, n_frames);
    for (int m = 0; m < cfg_.n_mels; ++m) {
      mel_padded.WriteF32At(mel.ReadF32At(0, 0, src_t, m), 0, 0, t, m);
    }
  }

  rt::Graph g;
  rt::Tensor* probs = BuildGraph(g, &mel_padded, err);
  if (!probs) return false;
  if (!g.Execute(probs, backend)) {
    if (err) *err = "rmvpe graph execution failed";
    return false;
  }

  // Decode 360 cent bins -> Hz (RMVPE local weighted average around argmax)
  constexpr int kNumBins = 360;
  constexpr double kBaseCents = 1997.3794084376191;
  out_f0->assign(static_cast<size_t>(n_frames), 0.0f);

  for (int64_t t = 0; t < n_frames; ++t) {
    int best = 0;
    float best_p = probs->ReadF32At(0, t, 0);
    for (int b = 1; b < kNumBins; ++b) {
      const float p = probs->ReadF32At(0, t, b);
      if (p > best_p) {
        best_p = p;
        best = b;
      }
    }
    if (best_p < threshold) {
      (*out_f0)[static_cast<size_t>(t)] = 0.0f;
      continue;
    }

    const int lo = std::max(0, best - 4);
    const int hi = std::min(kNumBins - 1, best + 4);
    double num = 0.0;
    double den = 0.0;
    for (int b = lo; b <= hi; ++b) {
      const double p = probs->ReadF32At(0, t, b);
      const double cent = 20.0 * b + kBaseCents;
      num += p * cent;
      den += p;
    }
    if (den > 0.0) {
      const double cent = num / den;
      (*out_f0)[static_cast<size_t>(t)] = static_cast<float>(10.0 * std::pow(2.0, cent / 1200.0));
    }
  }
  return true;
}

}  // namespace rvc::models
