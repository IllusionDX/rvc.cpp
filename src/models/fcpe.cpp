#include "models/fcpe.h"

#include <algorithm>
#include <cmath>

#include "core/stft.h"

namespace rvc::models {

namespace {

// Librosa mel scale (Slaney piecewise-linear/log, htk=False): the scale torchfcpe's mel
// basis uses. Verified against torchfcpe's bundled basis to <1e-6. (RMVPE uses HTK;
// FCPE does not — do not unify these.)
double HzToMelSlaney(double freq) {
  constexpr double kFMin = 0.0;
  constexpr double kFUp = 1000.0;
  constexpr double kLinearStep = 200.0 / 3.0;
  const double kLogStep = std::log(6.4) / 27.0;  // mel units per e-fold above 1 kHz
  if (freq <= kFUp) return (freq - kFMin) / kLinearStep;
  return std::log(freq / kFUp) / kLogStep + (kFUp - kFMin) / kLinearStep;
}

double MelToHzSlaney(double mel) {
  constexpr double kFMin = 0.0;
  constexpr double kFUp = 1000.0;
  constexpr double kLinearStep = 200.0 / 3.0;
  const double kLogStep = std::log(6.4) / 27.0;
  const double mel_up = (kFUp - kFMin) / kLinearStep;  // 15
  if (mel <= mel_up) return kFMin + mel * kLinearStep;
  return kFUp * std::exp((mel - mel_up) * kLogStep);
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

void FcpeModel::InitMelFilterbank() {
  const int n_freqs = cfg_.n_fft / 2 + 1;
  mel_basis_.assign(static_cast<size_t>(cfg_.n_mels * n_freqs), 0.0f);

  std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
  for (int i = 0; i < n_freqs; ++i) {
    fft_freqs[static_cast<size_t>(i)] =
        static_cast<double>(i) * static_cast<double>(cfg_.sample_rate) / cfg_.n_fft;
  }
  const double min_mel = HzToMelSlaney(cfg_.fmin);
  const double max_mel = HzToMelSlaney(cfg_.fmax);
  std::vector<double> mel_f(static_cast<size_t>(cfg_.n_mels + 2));
  for (int i = 0; i < cfg_.n_mels + 2; ++i) {
    const double m = min_mel + (max_mel - min_mel) * i / (cfg_.n_mels + 1);
    mel_f[static_cast<size_t>(i)] = MelToHzSlaney(m);
  }
  for (int m = 0; m < cfg_.n_mels; ++m) {
    const double f_left = mel_f[static_cast<size_t>(m)];
    const double f_center = mel_f[static_cast<size_t>(m + 1)];
    const double f_right = mel_f[static_cast<size_t>(m + 2)];
    const double enorm = 2.0 / (f_right - f_left);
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
  hann_win_ = HannWindow(cfg_.win_size);
}

rt::Tensor* FcpeModel::ReqParam(const std::string& key, std::string* err) {
  rt::Tensor* t = ckpt_.Find(key);
  if (!t && err) *err = "fcpe missing required parameter: " + key;
  return t;
}

bool FcpeModel::Load(const std::string& checkpoint_path, const FcpeConfig& cfg, bool cast_to_f32,
                     std::string* err) {
  loaded_ = false;
  cfg_ = cfg;
  InitMelFilterbank();

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = true;  // output_proj is weight-normed in the checkpoint
  opts.cast_float_to_f32 = cast_to_f32;
  if (!ckpt_.Load(checkpoint_path, opts, err)) return false;

  const char* required[] = {"input_stack.0.weight", "input_stack.0.bias",
                            "input_stack.1.weight", "input_stack.1.bias",
                            "input_stack.3.weight", "input_stack.3.bias",
                            "norm.weight",          "norm.bias",
                            "output_proj.weight",   "output_proj.bias"};
  for (const char* key : required) {
    if (!ReqParam(key, err)) return false;
  }
  for (int layer = 0; layer < cfg_.n_layers; ++layer) {
    const std::string p =
        "net.encoder_layers." + std::to_string(layer) + ".conformer.net.";
    const char* suffixes[] = {"0.weight", "0.bias", "2.weight", "2.bias",
                              "4.conv.weight", "4.conv.bias", "6.weight", "6.bias"};
    for (const char* s : suffixes) {
      if (!ReqParam(p + s, err)) return false;
    }
    const std::string pn = "net.encoder_layers." + std::to_string(layer) + ".norm.";
    if (!ReqParam(pn + "weight", err) || !ReqParam(pn + "bias", err)) return false;
  }

  loaded_ = true;
  return true;
}

// torchfcpe Wav2Mel: pad reflect (win-hop)/2 = 432 samples each side, uncentered STFT
// (n_fft=1024, hop=160, Hann window), magnitude sqrt(re^2+im^2+1e-9), 128 Slaney mels,
// log(max(x,1e-5)). Output keeps torchfcpe's frame count: n_frames = n//hop + 1, with the
// last frame repeated when the STFT produced one fewer (its cat-last-frame rule).
rt::Tensor FcpeModel::ComputeMel(const float* pcm_16k, size_t num_samples) const {
  const int n_fft = cfg_.n_fft;
  const int hop = cfg_.hop_length;
  const int win = cfg_.win_size;
  const int n_freqs = n_fft / 2 + 1;
  const int64_t n = static_cast<int64_t>(num_samples);
  const int pad = (win - hop) / 2;  // 432

  const int64_t stft_frames = 1 + (n + 2 * pad - win) / hop;
  const int64_t n_frames = n / hop + 1;

  rt::Tensor mel = rt::Tensor::CreateHost(rt::DType::F32, {1, n_frames, cfg_.n_mels},
                                          rt::TensorRole::Constant, "fcpe_mel");

  std::vector<Complex> buf(static_cast<size_t>(n_fft));
  std::vector<float> mag(static_cast<size_t>(n_freqs));
  std::vector<float> frame_mel(static_cast<size_t>(cfg_.n_mels), 0.0f);

  auto compute_frame = [&](int64_t t) {
    const int64_t start = t * hop - pad;
    for (int i = 0; i < n_fft; ++i) {
      const int64_t src = ReflectIdx(start + i, n);
      const float v = (i < win) ? pcm_16k[static_cast<size_t>(src)] * hann_win_[static_cast<size_t>(i)]
                                : 0.0f;
      buf[static_cast<size_t>(i)] = {v, 0.0f};
    }
    Fft(&buf, /*inverse=*/false);
    for (int k = 0; k < n_freqs; ++k) {
      const float re = buf[static_cast<size_t>(k)].re;
      const float im = buf[static_cast<size_t>(k)].im;
      mag[static_cast<size_t>(k)] = std::sqrt(re * re + im * im + 1e-9f);
    }
    for (int m = 0; m < cfg_.n_mels; ++m) {
      const float* row = mel_basis_.data() + static_cast<size_t>(m * n_freqs);
      double acc = 0.0;
      for (int k = 0; k < n_freqs; ++k) acc += static_cast<double>(row[k]) * mag[static_cast<size_t>(k)];
      frame_mel[static_cast<size_t>(m)] =
          std::log(static_cast<float>(std::max(acc, static_cast<double>(cfg_.clip_val))));
    }
  };

  for (int64_t t = 0; t < n_frames; ++t) {
    if (t < stft_frames) compute_frame(t);
    // else: repeat last frame, matching torchfcpe's cat((mel, mel[:,-1:,:]),1)
    for (int m = 0; m < cfg_.n_mels; ++m) {
      mel.WriteF32At(frame_mel[static_cast<size_t>(m)], 0, t, m);
    }
  }
  return mel;
}

// ConformerConvModule (kernel 31, expansion 2):
//   LayerNorm -> transpose -> Conv1d(dim, 2*inner, 1) -> GLU(1) -> depthwise Conv1d(k=31,
//   pad 15, groups=inner) -> SiLU -> Conv1d(inner, dim, 1) -> transpose
// The module input x is [1, T, dim]; the graph works in [1, dim, T] after transpose.
rt::Tensor* FcpeModel::BuildConvModule(rt::Graph& g, rt::Tensor* x, int layer, std::string* err) {
  const int dim = static_cast<int>(x->shape[2]);
  const std::string p = "net.encoder_layers." + std::to_string(layer) + ".conformer.net.";

  rt::Tensor* ln_w = ReqParam(p + "0.weight", err);
  rt::Tensor* ln_b = ReqParam(p + "0.bias", err);
  rt::Tensor* c1_w = ReqParam(p + "2.weight", err);
  rt::Tensor* c1_b = ReqParam(p + "2.bias", err);
  rt::Tensor* dw_w = ReqParam(p + "4.conv.weight", err);
  rt::Tensor* dw_b = ReqParam(p + "4.conv.bias", err);
  rt::Tensor* c2_w = ReqParam(p + "6.weight", err);
  rt::Tensor* c2_b = ReqParam(p + "6.bias", err);
  if (!ln_w || !ln_b || !c1_w || !c1_b || !dw_w || !dw_b || !c2_w || !c2_b) return nullptr;

  const int inner = static_cast<int>(dw_w->shape[0]);
  constexpr int kKernel = 31;
  constexpr int kPad = 15;

  rt::Tensor* h = g.LayerNorm(x, ln_w, ln_b, 1e-5f);
  h = g.Transpose(h, 1, 2);                                   // [1, dim, T]
  h = g.Conv1D(h, c1_w, c1_b, 1, 0, 1, 1);                    // [1, 2*inner, T]
  h = g.GLU(h, 1);                                            // [1, inner, T]
  h = g.Conv1D(h, dw_w, dw_b, 1, kPad, 1, inner);             // depthwise
  h = g.SiLU(h);
  h = g.Conv1D(h, c2_w, c2_b, 1, 0, 1, 1);                    // [1, dim, T]
  h = g.Transpose(h, 1, 2);                                   // [1, T, dim]
  (void)dim;
  return h;
}

bool FcpeModel::EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                           std::vector<float>* out_f0, float threshold, std::string* err) {
  if (!loaded_ || !pcm_16k || num_samples == 0 || !out_f0) {
    if (err) *err = "fcpe EstimateF0 invalid arguments or model not loaded";
    return false;
  }

  rt::Tensor mel = ComputeMel(pcm_16k, num_samples);  // [1, T, 128]
  const int64_t T = mel.shape[1];

  rt::Graph g;
  rt::Tensor* x = g.Transpose(&mel, 1, 2);  // [1, 128, T]

  // input_stack: Conv1d(128->512,k3,p1) -> GroupNorm(4) -> LeakyReLU(0.01) -> Conv1d(512->512,k3,p1)
  x = g.Conv1D(x, ReqParam("input_stack.0.weight", err), ReqParam("input_stack.0.bias", err), 1, 1);
  if (!x) return false;
  x = g.GroupNorm(x, 4, ReqParam("input_stack.1.weight", err), ReqParam("input_stack.1.bias", err), 1e-5f);
  x = g.LeakyReLU(x, 0.01f);
  x = g.Conv1D(x, ReqParam("input_stack.3.weight", err), ReqParam("input_stack.3.bias", err), 1, 1);
  if (!x) return false;
  x = g.Transpose(x, 1, 2);  // [1, T, hidden]

  // Six conv-only encoder layers: x = x + conformer(x). No attention (conv_only=True in ckpt).
  for (int layer = 0; layer < cfg_.n_layers; ++layer) {
    rt::Tensor* delta = BuildConvModule(g, x, layer, err);
    if (!delta) return false;
    x = g.Add(x, delta);
  }

  x = g.LayerNorm(x, ReqParam("norm.weight", err), ReqParam("norm.bias", err), 1e-5f);
  x = g.Linear(x, ReqParam("output_proj.weight", err), ReqParam("output_proj.bias", err));
  if (!x) return false;
  x = g.Sigmoid(x);

  if (!g.Execute(x, backend)) {
    if (err) *err = "fcpe graph execution failed";
    return false;
  }

  // FCPE bins are evenly spaced in cents between f0_min and f0_max (cent_table in the
  // checkpoint), NOT 20-cent steps from 10 Hz: step = (cent(f0_max)-cent(f0_min))/359.
  {
    const double cmin = 1200.0 * std::log2(32.70 / 10.0);
    const double cmax = 1200.0 * std::log2(1975.5 / 10.0);
    const double step = (cmax - cmin) / (cfg_.out_dims - 1);
    *out_f0 = DecodeSalience(x->data_as<float>(), T, cfg_.out_dims, static_cast<float>(step),
                             cmin, threshold);
  }
  return true;
}

}  // namespace rvc::models
