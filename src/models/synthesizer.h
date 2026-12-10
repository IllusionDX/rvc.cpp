#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "io/pth_loader.h"
#include "rt/backend.h"
#include "rt/graph.h"
#include "rt/tensor.h"

namespace rvc::models {

struct SynthesizerConfig {
  int version = 2;             // 1 (256-dim) or 2 (768-dim)
  int sample_rate = 40000;     // 32000, 40000, or 48000
  bool use_f0 = true;
  int hidden_channels = 192;
  int gin_channels = 256;
  int n_heads = 2;
  int n_enc_layers = 6;
  int window_size = 10;
  int n_flows = 4;
  int wn_layers = 3;
  int upsample_rates[4] = {10, 10, 2, 2};
  int upsample_kernels[4] = {16, 16, 4, 4};

  int hop_samples() const {
    return upsample_rates[0] * upsample_rates[1] * upsample_rates[2] * upsample_rates[3];
  }

  static SynthesizerConfig ForRvc(int version, int sample_rate, bool use_f0);
};

// RVC SynthesizerTrn (TextEncoder + ResidualCouplingBlock + NSF-HiFiGAN Generator)
// built purely on the backend-agnostic rvc_rt compute graph.
class SynthesizerModel {
 public:
  bool Load(const std::string& checkpoint_path, const SynthesizerConfig& cfg,
            bool cast_to_f32 = true, std::string* err = nullptr);

  // Runs full synthesis:
  //   phone_50hz: [1, T_50, D] (D=768 for v2, 256 for v1) — automatically upsampled 2x to T_100
  //   f0_hz:      optional continuous F0 in Hz at 100 Hz (length T_100); required if use_f0=true
  //   speaker_id: speaker embedding index (default 0)
  //   noise_scale: latent sampling scale (0.0 = deterministic mean)
  //   rng_seed:   PRNG seed for latent & NSF noise
  //   out_pcm:    synthesized mono waveform at cfg.sample_rate
  bool Synthesize(const rt::Tensor& phone_50hz, const std::vector<float>* f0_hz,
                  int32_t speaker_id, float noise_scale, uint64_t rng_seed, rt::Backend& backend,
                  std::vector<float>* out_pcm, std::string* err = nullptr);

  const SynthesizerConfig& config() const { return cfg_; }
  bool loaded() const { return loaded_; }

 private:
  rt::Tensor* ReqParam(const std::string& key, std::string* err);

  rt::Tensor* BuildTextEncoder(rt::Graph& g, rt::Tensor* phone_100hz, rt::Tensor* pitch_coarse,
                               std::string* err);
  rt::Tensor* BuildFlowReverse(rt::Graph& g, rt::Tensor* z_p, rt::Tensor* g_emb, std::string* err);
  rt::Tensor* BuildNsfHiFiGan(rt::Graph& g, rt::Tensor* z, rt::Tensor* g_emb,
                              rt::Tensor* har_source, std::string* err);

  // Generates fundamental sine excitation at sample_rate from 100 Hz F0 (SourceModuleHnNSF).
  rt::Tensor BuildHarmonicSource(const std::vector<float>& f0_hz, uint64_t rng_seed) const;

  SynthesizerConfig cfg_;
  io::PthCheckpoint ckpt_;
  bool loaded_ = false;
};

}  // namespace rvc::models
