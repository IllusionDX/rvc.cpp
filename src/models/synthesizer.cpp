#include "models/synthesizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "dsp/f0.h"

namespace rvc::models {

namespace {

constexpr int kResBlockKernels[3] = {3, 7, 11};
constexpr int kResBlockDilations[3] = {1, 3, 5};
constexpr double kTwoPi = 6.28318530717958647692;

// VITS helper: slices/pads relative embedding [1, 2*W+1, D] to [1, 2*T-1, D].
rt::Tensor* GetRelativeEmbeddings(rt::Graph& g, rt::Tensor* emb_rel, int64_t length, int64_t W) {
  const int64_t pad_len = std::max<int64_t>(length - (W + 1), 0);
  const int64_t slice_start = std::max<int64_t>((W + 1) - length, 0);
  const int64_t slice_end = slice_start + 2 * length - 1;
  rt::Tensor* padded = emb_rel;
  if (pad_len > 0) {
    padded = g.Pad(emb_rel, {0, 0, static_cast<int32_t>(pad_len), static_cast<int32_t>(pad_len)},
                   rt::PadMode::Constant, 0.0f);
  }
  return g.Slice(padded, 1, slice_start, slice_end);
}

// VITS helper: converts [B, H, T, 2*T-1] -> [B, H, T, T].
rt::Tensor* RelToAbsPos(rt::Graph& g, rt::Tensor* x, int64_t B, int64_t H, int64_t T) {
  x = g.Pad(x, {0, 1}, rt::PadMode::Constant, 0.0f);                     // [B, H, T, 2T]
  x = g.Reshape(x, {B, H, T * 2 * T});                                   // [B, H, 2T^2]
  x = g.Pad(x, {0, static_cast<int32_t>(T - 1)}, rt::PadMode::Constant, 0.0f);
  x = g.Reshape(x, {B, H, T + 1, 2 * T - 1});                            // [B, H, T+1, 2T-1]
  x = g.Slice(x, 2, 0, T);                                               // [B, H, T, 2T-1]
  x = g.Slice(x, 3, T - 1, 2 * T - 1);                                   // [B, H, T, T]
  return x;
}

// VITS helper: converts [B, H, T, T] -> [B, H, T, 2*T-1].
rt::Tensor* AbsToRelPos(rt::Graph& g, rt::Tensor* x, int64_t B, int64_t H, int64_t T) {
  x = g.Pad(x, {0, static_cast<int32_t>(T - 1)}, rt::PadMode::Constant, 0.0f);  // [B, H, T, 2T-1]
  x = g.Reshape(x, {B, H, T * (2 * T - 1)});
  x = g.Pad(x, {0, static_cast<int32_t>(T)}, rt::PadMode::Constant, 0.0f);      // [B, H, 2T^2]
  x = g.Reshape(x, {B, H, T, 2 * T});
  x = g.Slice(x, 3, 1, 2 * T);                                                  // [B, H, T, 2T-1]
  return x;
}

// Channel-first LayerNorm on [B, C, T]: transpose -> LayerNorm(C) -> transpose back.
rt::Tensor* ChannelLayerNorm(rt::Graph& g, rt::Tensor* x, rt::Tensor* gamma, rt::Tensor* beta) {
  rt::Tensor* xt = g.Transpose(x, 1, 2);
  xt = g.LayerNorm(xt, gamma, beta, 1e-5f);
  return g.Transpose(xt, 1, 2);
}

}  // namespace

SynthesizerConfig SynthesizerConfig::ForRvc(int version, int sample_rate, bool use_f0) {
  SynthesizerConfig c;
  c.version = version;
  c.sample_rate = sample_rate;
  c.use_f0 = use_f0;
  if (sample_rate == 48000) {
    c.upsample_rates[0] = 12; c.upsample_rates[1] = 10; c.upsample_rates[2] = 2; c.upsample_rates[3] = 2;
    c.upsample_kernels[0] = 24; c.upsample_kernels[1] = 20; c.upsample_kernels[2] = 4; c.upsample_kernels[3] = 4;
  } else if (sample_rate == 32000) {
    c.upsample_rates[0] = 10; c.upsample_rates[1] = 8; c.upsample_rates[2] = 2; c.upsample_rates[3] = 2;
    c.upsample_kernels[0] = 20; c.upsample_kernels[1] = 16; c.upsample_kernels[2] = 4; c.upsample_kernels[3] = 4;
  } else {
    c.upsample_rates[0] = 10; c.upsample_rates[1] = 10; c.upsample_rates[2] = 2; c.upsample_rates[3] = 2;
    c.upsample_kernels[0] = 16; c.upsample_kernels[1] = 16; c.upsample_kernels[2] = 4; c.upsample_kernels[3] = 4;
  }
  return c;
}

rt::Tensor* SynthesizerModel::ReqParam(const std::string& key, std::string* err) {
  rt::Tensor* t = ckpt_.Find(key);
  if (!t && err) {
    *err = "synthesizer missing required parameter: " + key;
  }
  return t;
}

bool SynthesizerModel::Load(const std::string& checkpoint_path, const SynthesizerConfig& cfg,
                            bool cast_to_f32, std::string* err) {
  loaded_ = false;
  cfg_ = cfg;

  io::PthLoadOptions opts;
  opts.fuse_weight_norm = true;
  opts.cast_float_to_f32 = cast_to_f32;

  if (!ckpt_.Load(checkpoint_path, opts, err)) {
    return false;
  }
  if (!ckpt_.ValidateRvcConfig(cfg_.version, cfg_.sample_rate, cfg_.use_f0 ? 1 : 0, err)) {
    return false;
  }

  // Infer window_size from emb_rel_k if present (shape [1, 2*W+1, head_dim]).
  if (const auto* rel_k = ckpt_.Find("enc_p.encoder.attn_layers.0.emb_rel_k")) {
    if (rel_k->ndim == 3) {
      cfg_.window_size = static_cast<int>((rel_k->shape[1] - 1) / 2);
    }
  }
  // Infer exact upsample kernel sizes from dec.ups.{i}.weight if present.
  for (int i = 0; i < 4; ++i) {
    if (const auto* up_w = ckpt_.Find("dec.ups." + std::to_string(i) + ".weight")) {
      if (up_w->ndim == 3) cfg_.upsample_kernels[i] = static_cast<int>(up_w->shape[2]);
    }
  }

  if (!ReqParam("enc_p.emb_phone.weight", err) || !ReqParam("emb_g.weight", err) ||
      !ReqParam("dec.conv_pre.weight", err) || !ReqParam("dec.conv_post.weight", err)) {
    return false;
  }

  loaded_ = true;
  return true;
}

rt::Tensor* SynthesizerModel::BuildTextEncoder(rt::Graph& g, rt::Tensor* phone_100hz,
                                               rt::Tensor* pitch_coarse, std::string* err) {
  // phone_100hz: [B, T, D_phone]
  rt::Tensor* x = g.Linear(phone_100hz, ReqParam("enc_p.emb_phone.weight", err),
                           ReqParam("enc_p.emb_phone.bias", err));
  if (!x) return nullptr;

  if (cfg_.use_f0 && pitch_coarse) {
    rt::Tensor* pe = g.Embedding(ReqParam("enc_p.emb_pitch.weight", err), pitch_coarse);
    if (!pe) return nullptr;
    x = g.Add(x, pe);
  }

  x = g.Scale(x, std::sqrt(static_cast<float>(cfg_.hidden_channels)));
  x = g.LeakyReLU(x, 0.1f);
  x = g.Transpose(x, 1, 2);  // [B, 192, T]

  const int64_t B = x->shape[0];
  const int64_t C = cfg_.hidden_channels;
  const int64_t T = x->shape[2];
  const int64_t H = cfg_.n_heads;
  const int64_t Dh = C / H;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(Dh));

  for (int i = 0; i < cfg_.n_enc_layers; ++i) {
    const std::string is = std::to_string(i);
    const std::string ap = "enc_p.encoder.attn_layers." + is;
    const std::string fp = "enc_p.encoder.ffn_layers." + is;
    const std::string n1 = "enc_p.encoder.norm_layers_1." + is;
    const std::string n2 = "enc_p.encoder.norm_layers_2." + is;

    rt::Tensor* q = g.Conv1D(x, ReqParam(ap + ".conv_q.weight", err),
                             ReqParam(ap + ".conv_q.bias", err), 1, 0);
    rt::Tensor* k = g.Conv1D(x, ReqParam(ap + ".conv_k.weight", err),
                             ReqParam(ap + ".conv_k.bias", err), 1, 0);
    rt::Tensor* v = g.Conv1D(x, ReqParam(ap + ".conv_v.weight", err),
                             ReqParam(ap + ".conv_v.bias", err), 1, 0);
    rt::Tensor* emb_rel_k = ReqParam(ap + ".emb_rel_k", err);
    rt::Tensor* emb_rel_v = ReqParam(ap + ".emb_rel_v", err);
    if (!q || !k || !v || !emb_rel_k || !emb_rel_v) return nullptr;

    // [B, C, T] -> [B, H, Dh, T] -> q,v: [B, H, T, Dh], k: [B, H, Dh, T]
    q = g.Permute(g.Reshape(q, {B, H, Dh, T}), {0, 1, 3, 2});
    k = g.Reshape(k, {B, H, Dh, T});
    v = g.Permute(g.Reshape(v, {B, H, Dh, T}), {0, 1, 3, 2});

    rt::Tensor* q_scaled = g.Scale(q, inv_sqrt_d);
    rt::Tensor* scores = g.MatMul(q_scaled, k);  // [B, H, T, T]

    // Relative key bias
    rt::Tensor* rel_k = GetRelativeEmbeddings(g, emb_rel_k, T, cfg_.window_size);  // [1, 2T-1, Dh]
    rt::Tensor* rel_k_t = g.Reshape(g.Transpose(rel_k, 1, 2), {1, 1, Dh, 2 * T - 1});
    rt::Tensor* rel_logits = g.MatMul(q_scaled, rel_k_t);  // [B, H, T, 2T-1]
    scores = g.Add(scores, RelToAbsPos(g, rel_logits, B, H, T));

    rt::Tensor* p_attn = g.Softmax(scores, -1);  // [B, H, T, T]
    rt::Tensor* out = g.MatMul(p_attn, v);       // [B, H, T, Dh]

    // Relative value bias
    rt::Tensor* rel_v = GetRelativeEmbeddings(g, emb_rel_v, T, cfg_.window_size);  // [1, 2T-1, Dh]
    rt::Tensor* rel_v_4d = g.Reshape(rel_v, {1, 1, 2 * T - 1, Dh});
    rt::Tensor* rel_weights = AbsToRelPos(g, p_attn, B, H, T);  // [B, H, T, 2T-1]
    out = g.Add(out, g.MatMul(rel_weights, rel_v_4d));

    // [B, H, T, Dh] -> [B, H, Dh, T] -> [B, C, T]
    out = g.Reshape(g.Permute(out, {0, 1, 3, 2}), {B, C, T});
    out = g.Conv1D(out, ReqParam(ap + ".conv_o.weight", err),
                   ReqParam(ap + ".conv_o.bias", err), 1, 0);

    x = ChannelLayerNorm(g, g.Add(x, out), ReqParam(n1 + ".gamma", err),
                         ReqParam(n1 + ".beta", err));

    // FFN: Conv1D(k=3, pad=1) -> ReLU -> Conv1D(k=3, pad=1)
    rt::Tensor* ff = g.Conv1D(x, ReqParam(fp + ".conv_1.weight", err),
                              ReqParam(fp + ".conv_1.bias", err), 1, 1);
    ff = g.ReLU(ff);
    ff = g.Conv1D(ff, ReqParam(fp + ".conv_2.weight", err),
                  ReqParam(fp + ".conv_2.bias", err), 1, 1);

    x = ChannelLayerNorm(g, g.Add(x, ff), ReqParam(n2 + ".gamma", err),
                         ReqParam(n2 + ".beta", err));
  }

  // Project to [B, 384, T] = concat(m_p, logs_p)
  return g.Conv1D(x, ReqParam("enc_p.proj.weight", err), ReqParam("enc_p.proj.bias", err), 1, 0);
}

rt::Tensor* SynthesizerModel::BuildFlowReverse(rt::Graph& g, rt::Tensor* z_p, rt::Tensor* g_emb,
                                               std::string* err) {
  rt::Tensor* x = z_p;
  const int64_t half_c = cfg_.hidden_channels / 2;  // 96
  const int64_t wn_c = cfg_.hidden_channels;        // 192

  // Reverse through flows: Flip -> flow[6] -> Flip -> flow[4] -> Flip -> flow[2] -> Flip -> flow[0]
  for (int f = cfg_.n_flows - 1; f >= 0; --f) {
    x = g.Flip(x, 1);

    const std::string fp = "flow.flows." + std::to_string(f * 2);
    rt::Tensor* x0 = g.Split(x, 1, 0, half_c);
    rt::Tensor* x1 = g.Split(x, 1, half_c, half_c);

    rt::Tensor* h = g.Conv1D(x0, ReqParam(fp + ".pre.weight", err),
                             ReqParam(fp + ".pre.bias", err), 1, 0);
    if (!h) return nullptr;

    // WaveNet conditioning projection: [B, 256, 1] -> [B, 3 * 2 * 192, 1]
    rt::Tensor* g_cond = g.Conv1D(g_emb, ReqParam(fp + ".enc.cond_layer.weight", err),
                                  ReqParam(fp + ".enc.cond_layer.bias", err), 1, 0);
    if (!g_cond) return nullptr;

    rt::Tensor* skip_sum = nullptr;
    for (int l = 0; l < cfg_.wn_layers; ++l) {
      const std::string ls = std::to_string(l);
      rt::Tensor* h_in = g.Conv1D(h, ReqParam(fp + ".enc.in_layers." + ls + ".weight", err),
                                  ReqParam(fp + ".enc.in_layers." + ls + ".bias", err),
                                  /*stride=*/1, /*padding=*/2, /*dilation=*/1);
      rt::Tensor* g_l = g.Split(g_cond, 1, l * 2 * wn_c, 2 * wn_c);
      rt::Tensor* acts = g.Add(h_in, g_l);

      rt::Tensor* t_act = g.Tanh(g.Split(acts, 1, 0, wn_c));
      rt::Tensor* s_act = g.Sigmoid(g.Split(acts, 1, wn_c, wn_c));
      rt::Tensor* gated = g.Mul(t_act, s_act);

      rt::Tensor* res_skip =
          g.Conv1D(gated, ReqParam(fp + ".enc.res_skip_layers." + ls + ".weight", err),
                   ReqParam(fp + ".enc.res_skip_layers." + ls + ".bias", err), 1, 0);
      if (l < cfg_.wn_layers - 1) {
        rt::Tensor* res = g.Split(res_skip, 1, 0, wn_c);
        rt::Tensor* skp = g.Split(res_skip, 1, wn_c, wn_c);
        h = g.Add(h, res);
        skip_sum = skip_sum ? g.Add(skip_sum, skp) : skp;
      } else {
        skip_sum = skip_sum ? g.Add(skip_sum, res_skip) : res_skip;
      }
    }

    rt::Tensor* m = g.Conv1D(skip_sum, ReqParam(fp + ".post.weight", err),
                             ReqParam(fp + ".post.bias", err), 1, 0);
    x1 = g.Sub(x1, m);
    x = g.Concat({x0, x1}, 1);
  }
  return x;
}

rt::Tensor* SynthesizerModel::BuildNsfHiFiGan(rt::Graph& g, rt::Tensor* z, rt::Tensor* g_emb,
                                              rt::Tensor* har_source, std::string* err) {
  rt::Tensor* x = g.Conv1D(z, ReqParam("dec.conv_pre.weight", err),
                           ReqParam("dec.conv_pre.bias", err), 1, 3);
  if (!x) return nullptr;

  if (auto* cond_w = ckpt_.Find("dec.cond.weight")) {
    rt::Tensor* cond_b = ckpt_.Find("dec.cond.bias");
    x = g.Add(x, g.Conv1D(g_emb, cond_w, cond_b, 1, 0));
  }

  // Apply m_source linear + tanh to harmonic excitation if using F0
  rt::Tensor* har = nullptr;
  if (cfg_.use_f0 && har_source) {
    // har_source: [1, T_audio, 1] -> Linear(1->1) -> Tanh -> Transpose -> [1, 1, T_audio]
    rt::Tensor* lw = ReqParam("dec.m_source.l_linear.weight", err);
    rt::Tensor* lb = ReqParam("dec.m_source.l_linear.bias", err);
    if (!lw || !lb) return nullptr;
    har = g.Transpose(g.Tanh(g.Linear(har_source, lw, lb)), 1, 2);
  }

  for (int i = 0; i < 4; ++i) {
    x = g.LeakyReLU(x, 0.1f);
    const int u = cfg_.upsample_rates[i];
    const int k = cfg_.upsample_kernels[i];
    const int pad = (k - u) / 2;

    const std::string up = "dec.ups." + std::to_string(i);
    x = g.ConvTranspose1D(x, ReqParam(up + ".weight", err), ReqParam(up + ".bias", err), u, pad);

    if (har) {
      int s_rem = 1;
      for (int j = i + 1; j < 4; ++j) s_rem *= cfg_.upsample_rates[j];
      const int nc_stride = s_rem;
      const int nc_pad = (s_rem == 1) ? 0 : (s_rem / 2);
      const std::string ncp = "dec.noise_convs." + std::to_string(i);
      rt::Tensor* x_src = g.Conv1D(har, ReqParam(ncp + ".weight", err),
                                   ReqParam(ncp + ".bias", err), nc_stride, nc_pad);
      x = g.Add(x, x_src);
    }

    rt::Tensor* rb_sum = nullptr;
    for (int j = 0; j < 3; ++j) {
      const std::string rbp = "dec.resblocks." + std::to_string(i * 3 + j);
      const int rk = kResBlockKernels[j];
      rt::Tensor* xb = x;
      for (int d = 0; d < 3; ++d) {
        const int dil = kResBlockDilations[d];
        const int pad1 = (rk * dil - dil) / 2;
        const int pad2 = (rk - 1) / 2;
        const std::string ds = std::to_string(d);

        rt::Tensor* xt = g.LeakyReLU(xb, 0.1f);
        xt = g.Conv1D(xt, ReqParam(rbp + ".convs1." + ds + ".weight", err),
                      ReqParam(rbp + ".convs1." + ds + ".bias", err), 1, pad1, dil);
        xt = g.LeakyReLU(xt, 0.1f);
        xt = g.Conv1D(xt, ReqParam(rbp + ".convs2." + ds + ".weight", err),
                      ReqParam(rbp + ".convs2." + ds + ".bias", err), 1, pad2, 1);
        xb = g.Add(xb, xt);
      }
      rb_sum = rb_sum ? g.Add(rb_sum, xb) : xb;
    }
    x = g.Scale(rb_sum, 1.0f / 3.0f);
  }

  x = g.LeakyReLU(x, 0.01f);
  x = g.Conv1D(x, ReqParam("dec.conv_post.weight", err), ckpt_.Find("dec.conv_post.bias"), 1, 3);
  x = g.Tanh(x);
  return x;
}

rt::Tensor SynthesizerModel::BuildHarmonicSource(const std::vector<float>& f0_hz,
                                                 uint64_t rng_seed) const {
  const int upp = cfg_.hop_samples();
  const int64_t T_audio = static_cast<int64_t>(f0_hz.size()) * upp;
  rt::Tensor src = rt::Tensor::CreateHost(rt::DType::F32, {1, T_audio, 1},
                                          rt::TensorRole::Constant, "har_source");
  std::mt19937_64 rng(rng_seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  constexpr float kSineAmp = 0.1f;
  constexpr float kNoiseStd = 0.003f;
  double phase = uni(rng);  // random initial phase per SineGen

  float* dst = src.data_as<float>();
  for (size_t frame = 0; frame < f0_hz.size(); ++frame) {
    const float f0 = f0_hz[frame];
    const bool voiced = (f0 > 0.0f);
    const double dphase = voiced ? static_cast<double>(f0) / cfg_.sample_rate : 0.0;
    for (int s = 0; s < upp; ++s) {
      phase += dphase;
      if (phase >= 1.0) phase -= std::floor(phase);
      const float noise = norm(rng) * (voiced ? kNoiseStd : (kSineAmp / 3.0f));
      const float sine = voiced ? (kSineAmp * static_cast<float>(std::sin(kTwoPi * phase))) : 0.0f;
      dst[frame * upp + s] = sine + noise;
    }
  }
  return src;
}

bool SynthesizerModel::Synthesize(const rt::Tensor& phone_50hz, const std::vector<float>* f0_hz,
                                  int32_t speaker_id, float noise_scale, uint64_t rng_seed,
                                  rt::Backend& backend, std::vector<float>* out_pcm,
                                  std::string* err) {
  if (!loaded_ || !out_pcm) {
    if (err) *err = "synthesizer not loaded or null output";
    return false;
  }
  if (phone_50hz.ndim != 3 || phone_50hz.shape[0] != 1) {
    if (err) *err = "synthesizer expects phone_50hz shape [1, T_50, D]";
    return false;
  }

  const int64_t T50 = phone_50hz.shape[1];
  const int64_t D = phone_50hz.shape[2];
  const int64_t T100 = T50 * 2;

  // Upsample phone features 2x (50 Hz -> 100 Hz)
  rt::Tensor phone_100 =
      rt::Tensor::CreateHost(rt::DType::F32, {1, T100, D}, rt::TensorRole::Constant, "phone_100");
  for (int64_t t = 0; t < T50; ++t) {
    for (int64_t d = 0; d < D; ++d) {
      const float v = phone_50hz.ReadF32At(0, t, d);
      phone_100.WriteF32At(v, 0, 2 * t, d);
      phone_100.WriteF32At(v, 0, 2 * t + 1, d);
    }
  }

  // Prepare aligned 100 Hz F0 + coarse pitch + harmonic excitation
  std::vector<float> f0_aligned(static_cast<size_t>(T100), 0.0f);
  rt::Tensor pitch_coarse =
      rt::Tensor::CreateHost(rt::DType::I64, {1, T100}, rt::TensorRole::Constant, "pitch");
  rt::Tensor har_source;
  if (cfg_.use_f0) {
    if (!f0_hz || f0_hz->empty()) {
      if (err) *err = "use_f0=true requires non-empty f0_hz vector";
      return false;
    }
    for (int64_t t = 0; t < T100; ++t) {
      const size_t src_i = std::min<size_t>(static_cast<size_t>(t), f0_hz->size() - 1);
      f0_aligned[static_cast<size_t>(t)] = (*f0_hz)[src_i];
    }
    int64_t* p_dst = pitch_coarse.data_as<int64_t>();
    for (int64_t t = 0; t < T100; ++t) {
      p_dst[t] = static_cast<int64_t>(HzToCoarse(f0_aligned[static_cast<size_t>(t)]));
    }
    har_source = BuildHarmonicSource(f0_aligned, rng_seed);
  }

  // Speaker ID tensor [1]
  rt::Tensor sid_t = rt::Tensor::CreateHost(rt::DType::I64, {1}, rt::TensorRole::Constant, "sid");
  sid_t.data_as<int64_t>()[0] = speaker_id;

  // Latent sampling noise [1, 192, T100]
  rt::Tensor eps = rt::Tensor::CreateHost(rt::DType::F32, {1, cfg_.hidden_channels, T100},
                                          rt::TensorRole::Constant, "eps");
  if (noise_scale > 0.0f) {
    std::mt19937_64 rng(rng_seed + 1337);
    std::normal_distribution<float> norm(0.0f, noise_scale);
    float* ep = eps.data_as<float>();
    for (int64_t i = 0; i < eps.numel(); ++i) ep[i] = norm(rng);
  }

  rt::Graph g;
  // Speaker embedding: [1] -> [1, 256] -> [1, 256, 1]
  rt::Tensor* g_emb = g.Embedding(ReqParam("emb_g.weight", err), &sid_t);
  if (!g_emb) return false;
  g_emb = g.Reshape(g_emb, {1, cfg_.gin_channels, 1});

  // 1. TextEncoder -> m_p, logs_p -> z_p
  rt::Tensor* stats = BuildTextEncoder(g, &phone_100, cfg_.use_f0 ? &pitch_coarse : nullptr, err);
  if (!stats) return false;
  rt::Tensor* m_p = g.Split(stats, 1, 0, cfg_.hidden_channels);
  rt::Tensor* logs_p = g.Split(stats, 1, cfg_.hidden_channels, cfg_.hidden_channels);
  rt::Tensor* z_p = (noise_scale > 0.0f) ? g.Add(m_p, g.Mul(g.Exp(logs_p), &eps)) : m_p;

  // 2. Reverse Flow -> z
  rt::Tensor* z = BuildFlowReverse(g, z_p, g_emb, err);
  if (!z) return false;

  // 3. NSF-HiFiGAN Decoder -> audio [1, 1, T100 * upp]
  rt::Tensor* audio = BuildNsfHiFiGan(g, z, g_emb, cfg_.use_f0 ? &har_source : nullptr, err);
  if (!audio) return false;

  if (!g.Execute(audio, backend)) {
    if (err) *err = "synthesizer graph execution failed";
    return false;
  }

  const int64_t n_out = audio->shape[2];
  out_pcm->resize(static_cast<size_t>(n_out));
  for (int64_t i = 0; i < n_out; ++i) {
    (*out_pcm)[static_cast<size_t>(i)] = audio->ReadF32At(0, 0, i);
  }
  return true;
}

}  // namespace rvc::models
