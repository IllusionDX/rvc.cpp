#include "models/swiftf0.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "core/stft.h"

namespace rvc::models {

namespace {

const rt::Tensor* FindTensor(const io::PthCheckpoint& ckpt, const char* key, std::string* err) {
  const rt::Tensor* t = ckpt.Find(key);
  if (!t && err) *err = std::string("swiftf0 missing required parameter: ") + key;
  return t;
}

std::vector<float> ToFloatVec(const rt::Tensor* t) {
  if (!t) return {};
  std::vector<float> out(static_cast<size_t>(t->numel()));
  const float* p = t->data_as<float>();
  for (size_t i = 0; i < out.size(); ++i) out[i] = p[i];
  return out;
}

std::vector<int32_t> ToInt32Vec(const rt::Tensor* t) {
  std::vector<int32_t> out;
  if (!t) return out;
  out.resize(static_cast<size_t>(t->numel()));
  if (t->dtype == rt::DType::I64) {
    const int64_t* p = t->data_as<int64_t>();
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int32_t>(p[i]);
  } else if (t->dtype == rt::DType::I32) {
    const int32_t* p = t->data_as<int32_t>();
    for (size_t i = 0; i < out.size(); ++i) out[i] = p[i];
  }
  return out;
}

}  // namespace

bool SwiftF0Model::Load(const std::string& checkpoint_path, const SwiftF0Config& cfg,
                        bool cast_to_f32, std::string* err) {
  loaded_ = false;
  cfg_ = cfg;

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = false;
  opts.cast_float_to_f32 = cast_to_f32;
  if (!ckpt_.Load(checkpoint_path, opts, err)) return false;

  const char* required[] = {"hann1", "hann2", "hann3", "mel1_idx", "mel1_val", "mel2_idx",
                            "mel2_val", "mel3_idx", "mel3_val", "bins", "logbins",
                            "v353", "v354"};
  for (const char* key : required) {
    if (!FindTensor(ckpt_, key, err)) return false;
  }
  loaded_ = true;
  return true;
}

// One log-mel stage, exactly as the ONNX graph computes it (verified against the
// reference graph to <3e-5 max abs error):
//   frame t covers original samples [t*hop - win/2, t*hop - win/2 + win), zero padded;
//   magnitude = |rFFT(windowed frame)| truncated to n_freqs bins (win/2+1);
//   mel = magnitude @ M where M is the sparse [n_freqs, 128] scatter table
//         (flat index f = freq*128 + mel, M[freq,mel] = val at that index);
//   log-mel = log(mel + 1e-8).
// Frames T = max(1, floor(n/hop)). Output is [1, 128, T] (channel-first).
rt::Tensor SwiftF0Model::StageLogMel(const float* pcm, size_t n, int n_split, int sub_len,
                                     int hop, const std::vector<float>& hann,
                                     const std::vector<int32_t>& mel_idx,
                                     const std::vector<float>& mel_val, int mel_cols) const {
  const int64_t T = std::max<int64_t>(1, static_cast<int64_t>(n) / hop);
  const int64_t win_len = static_cast<int64_t>(n_split) * sub_len;

  rt::Tensor out = rt::Tensor::CreateHost(rt::DType::F32, {1, 128, T},
                                          rt::TensorRole::Constant, "swift_mel");

  // Dense mel matrix [n_freqs, 128] reconstructed from the scatter table:
  // flat index f = freq*128 + mel (the graph's Reshape [n_freqs, 128] of the scatter buffer).
  std::vector<float> mel_mat(static_cast<size_t>(mel_cols) * 128, 0.0f);
  for (size_t i = 0; i < mel_idx.size(); ++i) mel_mat[static_cast<size_t>(mel_idx[i])] = mel_val[i];

  std::vector<Complex> buf(static_cast<size_t>(win_len));
  std::vector<float> mag(static_cast<size_t>(mel_cols), 0.0f);

  for (int64_t t = 0; t < T; ++t) {
    // Frame t covers original samples [t*hop - win/2, t*hop - win/2 + win), zero padded.
    const int64_t start = t * hop - win_len / 2;
    for (int64_t i = 0; i < win_len; ++i) {
      const int64_t src = start + i;
      const float v =
          (src >= 0 && src < static_cast<int64_t>(n)) ? pcm[static_cast<size_t>(src)] : 0.0f;
      buf[static_cast<size_t>(i)] = {v * hann[static_cast<size_t>(i)], 0.0f};
    }
    Fft(&buf, /*inverse=*/false);
    for (int k = 0; k < mel_cols; ++k) {
      const float re = buf[static_cast<size_t>(k)].re;
      const float im = buf[static_cast<size_t>(k)].im;
      mag[static_cast<size_t>(k)] = std::sqrt(re * re + im * im);
    }
    for (int m = 0; m < 128; ++m) {
      double acc = 0.0;
      for (int k = 0; k < mel_cols; ++k) {
        acc += static_cast<double>(mag[static_cast<size_t>(k)]) *
               mel_mat[static_cast<size_t>(k * 128 + m)];
      }
      const float logv = std::log(static_cast<float>(acc) + 1e-8f);
      // out is [1, 128, T]: WriteF32At indices are (batch, channel, time) with the
      // trailing 4th index dropped by ByteOffsetAt for ndim<4.
      out.WriteF32At(logv, 0, m, t);
    }
  }
  return out;
}

bool SwiftF0Model::EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                              std::vector<float>* out_f0, float threshold, std::string* err) {
  if (!loaded_ || !pcm_16k || num_samples == 0 || !out_f0) {
    if (err) *err = "swiftf0 EstimateF0 invalid arguments or model not loaded";
    return false;
  }

  const int hop = cfg_.hop;
  const int64_t T = std::max<int64_t>(1, static_cast<int64_t>(num_samples) / hop);

  // Front end: three log-mel stages (win 1024/2048/512), stacked as CNN channels.
  // mel_cols = win/2+1 for each stage (513/1025/257); n_split*sub_len = win.
  rt::Tensor mel1 = StageLogMel(pcm_16k, num_samples, 4, 256, hop,
                                ToFloatVec(FindTensor(ckpt_, "hann1", nullptr)),
                                ToInt32Vec(FindTensor(ckpt_, "mel1_idx", nullptr)),
                                ToFloatVec(FindTensor(ckpt_, "mel1_val", nullptr)), 513);
  rt::Tensor mel2 = StageLogMel(pcm_16k, num_samples, 8, 256, hop,
                                ToFloatVec(FindTensor(ckpt_, "hann2", nullptr)),
                                ToInt32Vec(FindTensor(ckpt_, "mel2_idx", nullptr)),
                                ToFloatVec(FindTensor(ckpt_, "mel2_val", nullptr)), 1025);
  rt::Tensor mel3 = StageLogMel(pcm_16k, num_samples, 2, 256, hop,
                                ToFloatVec(FindTensor(ckpt_, "hann3", nullptr)),
                                ToInt32Vec(FindTensor(ckpt_, "mel3_idx", nullptr)),
                                ToFloatVec(FindTensor(ckpt_, "mel3_val", nullptr)), 257);

  rt::Graph g;
  // StageLogMel returns [1, 128, T]; the CNN input is 4D [1, 3, 128, T] (graph v352),
  // so unsqueeze each stage before concatenating along the channel axis.
  rt::Tensor* mel_in = g.Concat({g.Reshape(&mel1, {1, 1, 128, T}),
                                 g.Reshape(&mel2, {1, 1, 128, T}),
                                 g.Reshape(&mel3, {1, 1, 128, T})},
                                1);  // [1, 3, 128, T] (graph v352)
  rt::Tensor* x = mel_in;

  auto conv = [&](rt::Tensor* in, const char* wkey, const char* bkey, int dil_h,
                  int pad_hb, int pad_he, int pad_wb, int pad_we,
                  std::string* e) -> rt::Tensor* {
    rt::Tensor* w = const_cast<rt::Tensor*>(FindTensor(ckpt_, wkey, e));
    rt::Tensor* b = const_cast<rt::Tensor*>(FindTensor(ckpt_, bkey, e));
    if (!w || !b) return nullptr;
    rt::Tensor* h = in;
    // ONNX pads are [top, left, bottom, right]; Graph::Pad wants flat PyTorch-order
    // pairs {last_left, last_right, second_left, second_right} = {W_left, W_right,
    // H_top, H_bottom}. Asymmetric pads go through an explicit Pad node.
    if (pad_hb != pad_he || pad_wb != pad_we) {
      h = g.Pad(h, {pad_wb, pad_we, pad_hb, pad_he}, rt::PadMode::Constant, 0.0f);
      pad_hb = pad_he = pad_wb = pad_we = 0;
    }
    return g.Conv2D(h, w, b, 1, 1, pad_hb, pad_wb, dil_h, 1, 1);
  };
  auto resblock = [&](rt::Tensor* in, const char* w1, const char* b1, const char* w2,
                      const char* b2, int dil_h, int phb, int phe, int pwb, int pwe) -> rt::Tensor* {
    rt::Tensor* a = conv(in, w1, b1, dil_h, phb, phe, pwb, pwe, err);
    if (!a) return nullptr;
    a = g.ReLU(a);
    rt::Tensor* b = conv(a, w2, b2, dil_h, phb, phe, pwb, pwe, err);
    if (!b) return nullptr;
    return g.ReLU(g.Add(in, b));
  };

  x = conv(x, "v353", "v354", 1, 1, 1, 1, 1, err);  // [12,3,3,3]
  if (!x) return false;
  x = g.ReLU(x);
  x = resblock(x, "v357", "v358", "v361", "v362", 1, 3, 3, 1, 1);
  if (!x) return false;
  x = resblock(x, "v366", "v367", "v370", "v371", 17, 51, 51, 0, 0);
  if (!x) return false;
  x = resblock(x, "v375", "v376", "v379", "v380", 27, 54, 54, 0, 0);
  if (!x) return false;
  x = resblock(x, "v384", "v385", "v388", "v389", 40, 40, 40, 0, 0);
  if (!x) return false;
  x = resblock(x, "v393", "v394", "v397", "v398", 48, 48, 48, 0, 0);
  if (!x) return false;
  x = resblock(x, "v402", "v403", "v406", "v407", 2, 6, 6, 1, 1);
  if (!x) return false;

  // Frequency branch: slice rows [0,96), conv [4,12,3,3] -> [1,4,95,T], conv [4,4,5,1].
  rt::Tensor* sliced = g.Slice(x, 2, 0, 96);
  // Graph pads for v413 are [top=1, left=1, bottom=0, right=1] -> (phb=1, phe=0, pwb=1, pwe=1).
  rt::Tensor* down1 = conv(sliced, "v413", "v414", 1, 1, 0, 1, 1, err);
  if (!down1) return false;
  down1 = g.ReLU(down1);  // graph v416
  rt::Tensor* down = conv(down1, "v417", "v418", 1, 2, 2, 0, 0, err);
  if (!down) return false;
  // No ReLU here: graph v419 feeds ReduceMax raw (node 327 reads v419 directly).

  // Frequency head logits [1, 1, 95, T] -> [1, T, 95]. Materialize the channel-squeezed
  // tensor contiguously first: Permute is a strided view, and `freq` is read back as a
  // flat row-major buffer below (data_as<float>()), which assumes the transposed layout
  // is already materialized in the arena.
  rt::Tensor* freq = conv(down1, "v425", "v426", 1, 0, 0, 0, 0, err);
  if (!freq) return false;
  freq = g.Reshape(freq, {1, static_cast<int64_t>(cfg_.n_bins), T});
  freq = g.Contiguous(g.Transpose(freq, 1, 2));  // [1, T, 95], materialized

  // Confidence head inputs:
  //   max over freq of `down` (v419)        -> [1, 4, T]
  //   mean over (channel,freq) of mel_in (v352, axes [1,2]) -> [1, 1, T]
  // The mean is computed on host from the stage tensors: ReduceMean over the graph's
  // mel_in concat reads back trunk values in the full swiftf0 plan (arena reuse), which
  // corrupts the confidence channel. Host computation is the same math, plan-independent.
  rt::Tensor mean_host = rt::Tensor::CreateHost(rt::DType::F32, {1, 1, 1, T},
                                                rt::TensorRole::Constant, "swift_mean");
  {
    float* dst = mean_host.data_as<float>();
    const float* p1 = mel1.data_as<float>();
    const float* p2 = mel2.data_as<float>();
    const float* p3 = mel3.data_as<float>();
    for (int64_t t = 0; t < T; ++t) {
      double acc = 0.0;
      for (int64_t m = 0; m < 128; ++m) {
        acc += p1[m * T + t] + p2[m * T + t] + p3[m * T + t];
      }
      dst[t] = static_cast<float>(acc / (3.0 * 128.0));
    }
  }
  rt::Tensor* head_max = g.ReduceMax(down, 2);
  rt::Tensor* mean2 = &mean_host;  // [1,1,1,T]
  rt::Tensor* head = g.Concat({head_max, g.Reshape(mean2, {1, 1, T})}, 1);  // [1,5,T]

  // Confidence head. The graph's Conv1d ops run on [1, 5, T] directly; our Conv2D needs
  // 4D input, so reshape to [1, 5, 1, T] and use kernel [16,5,1,3] / [1,16,1,1].
  // The checkpoint stores these kernels in 1D form ([16,5,3] / [1,16,1]); reshape the
  // weight tensors to 4D before the conv (Conv2D reads shape[2..3] as KH,KW).
  rt::Tensor* head4 = g.Reshape(head, {1, 5, 1, T});
  rt::Tensor* w430 = const_cast<rt::Tensor*>(FindTensor(ckpt_, "v430", err));
  rt::Tensor* b430 = const_cast<rt::Tensor*>(FindTensor(ckpt_, "v431", err));
  rt::Tensor* w434 = const_cast<rt::Tensor*>(FindTensor(ckpt_, "v434", err));
  rt::Tensor* b434 = const_cast<rt::Tensor*>(FindTensor(ckpt_, "v435", err));
  if (!w430 || !b430 || !w434 || !b434) return false;
  rt::Tensor* w430_4d = g.Reshape(w430, {16, 5, 1, 3});
  rt::Tensor* w434_4d = g.Reshape(w434, {1, 16, 1, 1});
  rt::Tensor* conf = g.Conv2D(head4, w430_4d, b430, 1, 1, 0, 1, 1, 1, 1);
  conf = g.ReLU(conf);
  conf = g.Conv2D(conf, w434_4d, b434, 1, 1, 0, 0, 1, 1, 1);
  conf = g.Sigmoid(conf);
  rt::Tensor* conf_flat = g.Reshape(conf, {T});  // [T]

  if (!g.Execute(freq, backend)) {
    if (err) *err = "swiftf0 frequency graph execution failed";
    return false;
  }
  // Copy freq logits to host NOW: the conf Execute below replans the arena and may reuse
  // freq's block for conf-path intermediates (observed: freq reads back as garbage).
  std::vector<float> freq_host(static_cast<size_t>(freq->numel()));
  {
    const int64_t n = freq->numel();
    for (int64_t i = 0; i < n; ++i) {
      int64_t rem = i;
      int64_t idx[4] = {0, 0, 0, 0};
      for (int d = freq->ndim - 1; d >= 0; --d) {
        idx[d] = rem % freq->shape[d];
        rem /= freq->shape[d];
      }
      freq_host[static_cast<size_t>(i)] = freq->ReadF32At(idx[0], idx[1], idx[2], idx[3]);
    }
  }

  if (!g.Execute(conf_flat, backend)) {
    if (err) *err = "swiftf0 confidence graph execution failed";
    return false;
  }

  // Decode (graph nodes 338-357, in host code where the graph does scalar work):
  //   mask bins outside [fmin, fmax] to -inf; argmax; 3-window softmax over logbins;
  //   pitch = exp(sum(w * logbins)); unvoiced where argmax bin is out-of-band,
  //   confidence < threshold, or the frame's peak < 1e-3 (digital silence gate).
  const std::vector<float> bins = ToFloatVec(FindTensor(ckpt_, "bins", nullptr));
  const std::vector<float> logbins = ToFloatVec(FindTensor(ckpt_, "logbins", nullptr));
  const float* logits = freq_host.data();
  const float* confp = conf_flat->data_as<float>();
  const int64_t nb = cfg_.n_bins;

  std::vector<float> f0_native(static_cast<size_t>(T), 0.0f);
  for (int64_t t = 0; t < T; ++t) {
    // Silence gate: peak of this frame's hop in the original signal.
    float peak = 0.0f;
    const int64_t s0 = t * hop;
    const int64_t s1 = std::min<int64_t>(s0 + hop, static_cast<int64_t>(num_samples));
    for (int64_t s = s0; s < s1; ++s) peak = std::max(peak, std::fabs(pcm_16k[static_cast<size_t>(s)]));
    if (peak < 1e-3f) continue;

    const float* row = logits + static_cast<size_t>(t * nb);
    // Graph: argmax over the UNMASKED logits decides the bin; the separate in-band mask
    // then gates voicing. (Masking first would pick a different bin when the raw peak
    // sits out of band.)
    int64_t best = 0;
    float bestv = -std::numeric_limits<float>::infinity();
    for (int64_t b = 0; b < nb; ++b) {
      if (row[b] > bestv) {
        bestv = row[b];
        best = b;
      }
    }
    const bool in_band = bins[static_cast<size_t>(best)] >= cfg_.fmin_default &&
                         bins[static_cast<size_t>(best)] <= cfg_.fmax_default;
    const float confidence = in_band ? confp[t] : 0.0f;
    if (!in_band || confidence < threshold) continue;

    // 3-window softmax around argmax over the MASKED logits (out-of-band neighbors -> -inf),
    // as in graph nodes 341-352: pad + gather + softmax + weighted logbins.
    const int64_t lo = std::max<int64_t>(0, best - 1);
    const int64_t hi = std::min<int64_t>(nb - 1, best + 1);
    double wsum = 0.0;
    double acc = 0.0;
    double mx = -std::numeric_limits<double>::infinity();
    for (int64_t b = lo; b <= hi; ++b) {
      const bool ok = bins[static_cast<size_t>(b)] >= cfg_.fmin_default &&
                      bins[static_cast<size_t>(b)] <= cfg_.fmax_default;
      if (ok) mx = std::max(mx, static_cast<double>(row[b]));
    }
    for (int64_t b = lo; b <= hi; ++b) {
      const bool ok = bins[static_cast<size_t>(b)] >= cfg_.fmin_default &&
                      bins[static_cast<size_t>(b)] <= cfg_.fmax_default;
      if (!ok) continue;
      const double w = std::exp(static_cast<double>(row[b]) - mx);
      wsum += w;
      acc += w * static_cast<double>(logbins[static_cast<size_t>(b)]);
    }
    if (wsum > 0.0) f0_native[static_cast<size_t>(t)] = static_cast<float>(std::exp(acc / wsum));
  }

  // Resample 62.5 Hz -> 100 Hz by linear interpolation over frame time (as Applio does
  // with np.interp over the native timestamps onto the 160-sample grid).
  const int64_t T100 = 1 + static_cast<int64_t>(num_samples) / 160;
  out_f0->assign(static_cast<size_t>(T100), 0.0f);
  for (int64_t i = 0; i < T100; ++i) {
    const double pos = static_cast<double>(i * 160) / static_cast<double>(hop);
    const int64_t i0 = static_cast<int64_t>(std::floor(pos));
    const double frac = pos - static_cast<double>(i0);
    const float a = (i0 >= 0 && i0 < T) ? f0_native[static_cast<size_t>(i0)] : 0.0f;
    const float b = (i0 + 1 >= 0 && i0 + 1 < T) ? f0_native[static_cast<size_t>(i0 + 1)] : 0.0f;
    (*out_f0)[static_cast<size_t>(i)] = static_cast<float>(a * (1.0 - frac) + b * frac);
  }
  return true;
}

}  // namespace rvc::models
