#include "rvc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/resampler.h"
#include "dsp/audio_post.h"
#include "model/retrieval_index.h"
#include "models/hubert.h"
#include "models/pitch.h"
#include "models/synthesizer.h"
#include "pipeline/stream_engine.h"
#include "rt/backend.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

struct rvc_context {
  rvc_model_config_t config;
  std::unique_ptr<rvc::rt::Backend> backend;
  rvc::models::HubertModel hubert;
  std::unique_ptr<rvc::models::IPitchEstimator> pitch;
  rvc::models::SynthesizerModel synthesizer;
  rvc::RetrievalIndex retrieval;
  std::string last_error;
};

struct rvc_stream {
  rvc_context_t* ctx = nullptr;
  std::unique_ptr<rvc::StreamEngine> engine;
};

namespace {

// Failures that happen before a context exists (rvc_create) still need a readable reason, so the
// thread keeps the last message and rvc_last_error(NULL) returns it.
thread_local std::string g_last_thread_error;

const char* LastThreadError() { return g_last_thread_error.c_str(); }
void SetThreadError(const std::string& message) { g_last_thread_error = message; }

bool RunRvcPipeline16k(rvc_context_t* ctx, const float* pcm_16k, size_t n_16k,
                       const rvc_infer_params_t& p, std::vector<float>* out_pcm,
                       std::string* err);

rvc::rt::BackendKind ToRtBackend(rvc_backend_kind_t k) {
  switch (k) {
    case RVC_BACKEND_CPU_REF: return rvc::rt::BackendKind::CpuRef;
    case RVC_BACKEND_CPU_AVX2: return rvc::rt::BackendKind::CpuAvx2;
    case RVC_BACKEND_CPU_NEON: return rvc::rt::BackendKind::CpuNeon;
    case RVC_BACKEND_VULKAN: return rvc::rt::BackendKind::Vulkan;
    case RVC_BACKEND_DIRECTML: return rvc::rt::BackendKind::DirectML;
    case RVC_BACKEND_METAL: return rvc::rt::BackendKind::Metal;
    case RVC_BACKEND_CUDA: return rvc::rt::BackendKind::Cuda;
    case RVC_BACKEND_AUTO:
    default:
      return rvc::rt::BackendKind::Auto;
  }
}

rvc::models::PitchMethod ToPitchMethod(rvc_f0_method_t m) {
  switch (m) {
    case RVC_F0_SWIFTF0: return rvc::models::PitchMethod::SwiftF0;
    case RVC_F0_FCPE: return rvc::models::PitchMethod::Fcpe;
    case RVC_F0_CREPE_TINY: return rvc::models::PitchMethod::CrepeTiny;
    case RVC_F0_CREPE_FULL: return rvc::models::PitchMethod::CrepeFull;
    case RVC_F0_RMVPE:
    default:
      return rvc::models::PitchMethod::Rmvpe;
  }
}

void MedianFilterF0(std::vector<float>* f0, int radius) {
  if (!f0 || f0->size() < 3 || radius < 1) return;
  const int n = static_cast<int>(f0->size());
  std::vector<float> out(static_cast<size_t>(n));
  std::vector<float> win;
  win.reserve(static_cast<size_t>(2 * radius + 1));
  for (int i = 0; i < n; ++i) {
    win.clear();
    const int lo = std::max(0, i - radius);
    const int hi = std::min(n - 1, i + radius);
    for (int j = lo; j <= hi; ++j) win.push_back((*f0)[static_cast<size_t>(j)]);
    std::nth_element(win.begin(), win.begin() + static_cast<ptrdiff_t>(win.size() / 2), win.end());
    out[static_cast<size_t>(i)] = win[win.size() / 2];
  }
  *f0 = std::move(out);
}

bool RunRvcPipeline16k(rvc_context_t* ctx, const float* pcm_16k, size_t n_16k,
                       const rvc_infer_params_t& p, std::vector<float>* out_pcm,
                       std::string* err) {
  // 1. Pre-filtering: peak guard + 5th-order 48 Hz high-pass Butterworth (removes DC & rumble)
  std::vector<float> filtered(pcm_16k, pcm_16k + n_16k);
  float peak = 0.0f;
  for (float s : filtered) peak = std::max(peak, std::fabs(s));
  if (peak > 1.0f) {
    const float inv = 1.0f / peak;
    for (float& s : filtered) s *= inv;
  }
  rvc::dsp::ApplyHighPassButterworth(&filtered, 16000, 48.0);

  // 2. ContentVec / HuBERT features (50 Hz)
  rvc::rt::Tensor features;
  if (!ctx->hubert.Forward(filtered.data(), filtered.size(), *ctx->backend, &features, err)) {
    return false;
  }

  // Save pre-retrieval copy when voiceless protect is active
  rvc::rt::Tensor features0;
  const bool use_protect =
      (ctx->config.use_f0 != 0) && ctx->retrieval.loaded() && (p.index_rate > 0.0f) &&
      (p.protect < 0.5f);
  if (use_protect) {
    std::vector<int64_t> dims(features.shape, features.shape + features.ndim);
    features0 = rvc::rt::Tensor::CreateHost(rvc::rt::DType::F32, dims,
                                            rvc::rt::TensorRole::Activation, "feats0");
    std::memcpy(features0.data_as<float>(), features.data_as<float>(), features.nbytes());
  }

  // 3. FAISS retrieval blending
  if (ctx->retrieval.loaded() && p.index_rate > 0.0f) {
    ctx->retrieval.Retrieve(features.data_as<float>(), static_cast<int>(features.shape[1]),
                            static_cast<int>(features.shape[2]), p.index_rate, /*k=*/8);
  }

  // 4. Pitch estimation (100 Hz) + median filter + pitch shift + voiceless protect
  std::vector<float> f0_100hz;
  if (ctx->config.use_f0) {
    const float pitch_threshold = ctx->pitch ? ctx->pitch->default_threshold() : 0.03f;
    if (!ctx->pitch->EstimateF0(filtered.data(), filtered.size(), *ctx->backend, &f0_100hz,
                                pitch_threshold, err)) {
      return false;
    }
    if (p.filter_radius >= 1.0f) {
      MedianFilterF0(&f0_100hz, static_cast<int>(p.filter_radius));
    }
    if (use_protect) {
      rvc::dsp::ApplyVoicelessProtect(&features, features0, f0_100hz, p.protect);
    }
    if (std::fabs(p.pitch_shift_semitones) > 1e-6f) {
      const float ratio = std::pow(2.0f, p.pitch_shift_semitones / 12.0f);
      for (float& f : f0_100hz) {
        if (f > 0.0f) f *= ratio;
      }
    }
  }

  // 5. Synthesis via SynthesizerTrn / NSF-HiFiGAN
  if (!ctx->synthesizer.Synthesize(features, ctx->config.use_f0 ? &f0_100hz : nullptr,
                                   ctx->config.speaker_id, p.noise_scale, p.rng_seed, *ctx->backend,
                                   out_pcm, err)) {
    return false;
  }

  // 6. RMS volume envelope matching (suppresses vocoder noise floor during quiet/silent passages)
  if (p.rms_mix_rate < 1.0f - 1e-5f) {
    rvc::dsp::ApplyRmsEnvelopeMatch(filtered.data(), filtered.size(), out_pcm,
                                    ctx->config.sample_rate, p.rms_mix_rate);
  }
  return true;
}

}  // namespace

extern "C" {

const char* rvc_version_string(void) {
#ifdef RVC_BUILD_VERSION_STRING
  return RVC_BUILD_VERSION_STRING;
#else
  return "0.1.0";
#endif
}

void rvc_version_numbers(int32_t* major, int32_t* minor, int32_t* patch) {
#ifdef RVC_BUILD_VERSION_MAJOR
  if (major) *major = RVC_BUILD_VERSION_MAJOR;
  if (minor) *minor = RVC_BUILD_VERSION_MINOR;
  if (patch) *patch = RVC_BUILD_VERSION_PATCH;
#else
  if (major) *major = RVC_API_VERSION_MAJOR;
  if (minor) *minor = RVC_API_VERSION_MINOR;
  if (patch) *patch = RVC_API_VERSION_PATCH;
#endif
}

void rvc_model_config_default(rvc_model_config_t* cfg) {
  if (!cfg) return;
  std::memset(cfg, 0, sizeof(*cfg));
  cfg->version = RVC_VERSION_V2;
  cfg->sample_rate = 40000;
  cfg->use_f0 = 1;
  cfg->speaker_id = 0;
  cfg->backend = RVC_BACKEND_AUTO;
  cfg->num_threads = 0;
}

void rvc_infer_params_default(rvc_infer_params_t* params) {
  if (!params) return;
  std::memset(params, 0, sizeof(*params));
  params->pitch_shift_semitones = 0.0f;
  params->index_rate = 0.0f;
  params->filter_radius = 3.0f;
  params->rms_mix_rate = 0.25f;
  params->protect = 0.33f;
  params->noise_scale = 0.66666f;
  params->rng_seed = 42;
}

void rvc_stream_config_default(rvc_stream_config_t* cfg) {
  if (!cfg) return;
  std::memset(cfg, 0, sizeof(*cfg));
  cfg->input_sample_rate = 48000;
  cfg->output_sample_rate = 0;
  cfg->block_ms = 160;
  cfg->past_context_ms = 640;
  cfg->lookahead_ms = 80;
  cfg->crossfade_ms = 40;
}

const char* rvc_status_string(rvc_status_t status) {
  switch (status) {
    case RVC_OK: return "ok";
    case RVC_ERR_INVALID_ARG: return "invalid argument";
    case RVC_ERR_IO: return "I/O error";
    case RVC_ERR_FORMAT: return "invalid format";
    case RVC_ERR_UNSUPPORTED: return "unsupported operation or config";
    case RVC_ERR_OUT_OF_MEMORY: return "out of memory";
    case RVC_ERR_BACKEND: return "backend error";
    case RVC_ERR_INTERNAL: return "internal error";
  }
  return "unknown error";
}

const char* rvc_last_error(const rvc_context_t* ctx) {
  if (ctx && !ctx->last_error.empty()) return ctx->last_error.c_str();
  return LastThreadError();
}

const char* rvc_active_backend_name(const rvc_context_t* ctx) {
  return (ctx && ctx->backend) ? ctx->backend->name() : "";
}

int32_t rvc_backend_available(rvc_backend_kind_t backend, char* err, size_t err_capacity) {
  if (err && err_capacity > 0) err[0] = '\0';
  std::string reason;
  std::string discarded;
  const auto kind = ToRtBackend(backend);
  auto probe = rvc::rt::CreateBackend(kind, &reason, &discarded);
  if (probe) {
    // A successful explicit probe still has to be reported as its own kind; Auto resolves to one.
    if (backend == RVC_BACKEND_AUTO) {
      if (err && err_capacity > 0) {
        std::snprintf(err, err_capacity, "%s", probe->name());
      }
    }
    return 1;
  }
  const std::string& detail = reason.empty() ? discarded : reason;
  if (err && err_capacity > 0) std::snprintf(err, err_capacity, "%s", detail.c_str());
  SetThreadError(detail);
  return 0;
}

rvc_status_t rvc_create(const rvc_model_config_t* cfg, rvc_context_t** out_ctx) {
  if (!cfg || !out_ctx) {
    SetThreadError("config and out_ctx must not be null");
    return RVC_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;

  auto ctx = std::make_unique<rvc_context>();
  ctx->config = *cfg;
#if defined(_OPENMP)
  if (cfg->num_threads > 0) omp_set_num_threads(cfg->num_threads);
#endif
  const auto requested = ToRtBackend(cfg->backend);
  std::string backend_err;
  std::string backend_reasons;
  ctx->backend = rvc::rt::CreateBackend(requested, &backend_err, &backend_reasons);
  if (!ctx->backend) {
    const std::string detail = backend_err.empty() ? backend_reasons : backend_err;
    ctx->last_error = std::string("requested backend '") + rvc::rt::BackendKindName(requested) +
                      "' is not available: " + (detail.empty() ? "no reason reported" : detail);
    SetThreadError(ctx->last_error);
    return RVC_ERR_BACKEND;
  }

  const bool cast_f32 = (ctx->backend->kind() == rvc::rt::BackendKind::CpuRef ||
                         ctx->backend->kind() == rvc::rt::BackendKind::CpuAvx2 ||
                         ctx->backend->kind() == rvc::rt::BackendKind::CpuNeon ||
                         ctx->backend->kind() == rvc::rt::BackendKind::Vulkan ||
                         ctx->backend->kind() == rvc::rt::BackendKind::Cuda);
  std::string err;

  if (cfg->hubert_path && cfg->hubert_path[0] != '\0') {
    const auto hcfg = (cfg->version == RVC_VERSION_V1) ? rvc::models::HubertConfig::ForRvcV1()
                                                       : rvc::models::HubertConfig::ForRvcV2();
    if (!ctx->hubert.Load(cfg->hubert_path, hcfg, cast_f32, &err)) {
      ctx->last_error = std::string("failed to load HuBERT/ContentVec '") + cfg->hubert_path + "': " + err;
      SetThreadError(ctx->last_error);
      return RVC_ERR_IO;
    }
  }

  if (cfg->use_f0) {
    // pitch_path wins; rmvpe_path is the legacy alias for RVC_F0_RMVPE.
    const char* pitch_path = (cfg->pitch_path && cfg->pitch_path[0] != '\0')
                                 ? cfg->pitch_path
                                 : cfg->rmvpe_path;
    if (pitch_path && pitch_path[0] != '\0') {
      const auto method = ToPitchMethod(cfg->f0_method);
      ctx->pitch = rvc::models::CreatePitchEstimator(method, pitch_path, cast_f32, &err);
      if (!ctx->pitch) {
        ctx->last_error = std::string("failed to load pitch estimator '") +
                          rvc::models::PitchMethodName(method) + "' from '" + pitch_path +
                          "': " + err;
        SetThreadError(ctx->last_error);
        return RVC_ERR_IO;
      }
    }
  }

  if (cfg->generator_path && cfg->generator_path[0] != '\0') {
    const auto scfg = rvc::models::SynthesizerConfig::ForRvc(
        static_cast<int>(cfg->version), cfg->sample_rate, cfg->use_f0 != 0);
    if (!ctx->synthesizer.Load(cfg->generator_path, scfg, cast_f32, &err)) {
      ctx->last_error =
          std::string("failed to load generator '") + cfg->generator_path + "': " + err;
      SetThreadError(ctx->last_error);
      return RVC_ERR_FORMAT;
    }
  }

  if (cfg->index_path && cfg->index_path[0] != '\0') {
    if (!ctx->retrieval.Load(cfg->index_path)) {
      ctx->last_error = std::string("failed to load FAISS index '") + cfg->index_path + "'";
      SetThreadError(ctx->last_error);
      return RVC_ERR_IO;
    }
  }

  SetThreadError("");
  *out_ctx = ctx.release();
  return RVC_OK;
}

void rvc_destroy(rvc_context_t* ctx) {
  delete ctx;
}

rvc_status_t rvc_convert_buffer(rvc_context_t* ctx, const float* input_pcm, size_t input_frames,
                                int32_t input_sample_rate, const rvc_infer_params_t* params,
                                float** out_pcm, size_t* out_frames, int32_t* out_sample_rate) {
  if (!ctx || !input_pcm || input_frames == 0 || input_sample_rate <= 0 || !out_pcm ||
      !out_frames || !out_sample_rate) {
    return RVC_ERR_INVALID_ARG;
  }
  *out_pcm = nullptr;
  *out_frames = 0;
  *out_sample_rate = 0;

  if (!ctx->hubert.loaded() || !ctx->synthesizer.loaded() ||
      (ctx->config.use_f0 && (!ctx->pitch || !ctx->pitch->loaded()))) {
    ctx->last_error = "required models (hubert, synthesizer, and pitch estimator if use_f0=1) are not loaded";
    return RVC_ERR_INVALID_ARG;
  }

  rvc_infer_params_t p;
  if (params) {
    p = *params;
  } else {
    rvc_infer_params_default(&p);
  }

  // 1. Resample input audio to 16 kHz for ContentVec and RMVPE.
  std::vector<float> pcm_16k;
  if (input_sample_rate == 16000) {
    pcm_16k.assign(input_pcm, input_pcm + input_frames);
  } else {
    rvc::Audio in_audio;
    in_audio.sample_rate = input_sample_rate;
    in_audio.samples.assign(input_pcm, input_pcm + input_frames);
    rvc::Audio resampled = rvc::Resample(in_audio, 16000);
    pcm_16k = std::move(resampled.samples);
  }

  // 2. Run ContentVec -> FAISS -> RMVPE -> SynthesizerTrn
  std::vector<float> synth_pcm;
  std::string err;
  if (!RunRvcPipeline16k(ctx, pcm_16k.data(), pcm_16k.size(), p, &synth_pcm, &err)) {
    ctx->last_error = err;
    return RVC_ERR_INTERNAL;
  }

  float* buf = static_cast<float*>(std::malloc(synth_pcm.size() * sizeof(float)));
  if (!buf) return RVC_ERR_OUT_OF_MEMORY;
  std::memcpy(buf, synth_pcm.data(), synth_pcm.size() * sizeof(float));

  *out_pcm = buf;
  *out_frames = synth_pcm.size();
  *out_sample_rate = ctx->config.sample_rate;
  return RVC_OK;
}

void rvc_free_buffer(float* buf) {
  std::free(buf);
}

rvc_status_t rvc_stream_create(rvc_context_t* ctx, const rvc_stream_config_t* cfg,
                               rvc_stream_t** out_stream) {
  if (!ctx || !cfg || !out_stream) return RVC_ERR_INVALID_ARG;
  if (cfg->block_ms <= 0 || (cfg->block_ms % 20) != 0) {
    ctx->last_error = "block_ms must be a positive multiple of 20 ms";
    return RVC_ERR_INVALID_ARG;
  }
  rvc::StreamEngineConfig scfg;
  scfg.input_sample_rate = cfg->input_sample_rate > 0 ? cfg->input_sample_rate : 16000;
  scfg.model_sample_rate = ctx->config.sample_rate;
  scfg.output_sample_rate =
      cfg->output_sample_rate > 0 ? cfg->output_sample_rate : ctx->config.sample_rate;
  scfg.block_ms = cfg->block_ms;
  scfg.past_context_ms = cfg->past_context_ms;
  scfg.lookahead_ms = cfg->lookahead_ms;
  scfg.crossfade_ms = cfg->crossfade_ms;

  auto s = std::make_unique<rvc_stream>();
  s->ctx = ctx;
  s->engine = std::make_unique<rvc::StreamEngine>(scfg);
  *out_stream = s.release();
  return RVC_OK;
}

void rvc_stream_destroy(rvc_stream_t* stream) {
  delete stream;
}

rvc_status_t rvc_stream_push(rvc_stream_t* stream, const float* input_pcm, size_t input_frames,
                             const rvc_infer_params_t* params) {
  if (!stream || !stream->ctx || !stream->engine || !input_pcm) return RVC_ERR_INVALID_ARG;
  rvc_context_t* ctx = stream->ctx;
  if (!ctx->hubert.loaded() || !ctx->synthesizer.loaded() ||
      (ctx->config.use_f0 && (!ctx->pitch || !ctx->pitch->loaded()))) {
    ctx->last_error = "required models are not loaded for streaming";
    return RVC_ERR_INVALID_ARG;
  }

  rvc_infer_params_t p;
  if (params) {
    p = *params;
  } else {
    rvc_infer_params_default(&p);
  }

  std::string err;
  const bool ok = stream->engine->Push(
      input_pcm, input_frames,
      [&](const float* pcm_16k, size_t n_16k, std::vector<float>* out_sr, std::string* e) {
        return RunRvcPipeline16k(ctx, pcm_16k, n_16k, p, out_sr, e);
      },
      &err);
  if (!ok) {
    ctx->last_error = err;
    return RVC_ERR_INTERNAL;
  }
  return RVC_OK;
}

size_t rvc_stream_available(const rvc_stream_t* stream) {
  return (stream && stream->engine) ? stream->engine->Available() : 0;
}

size_t rvc_stream_pop(rvc_stream_t* stream, float* out_pcm, size_t max_frames) {
  return (stream && stream->engine && out_pcm) ? stream->engine->Pop(out_pcm, max_frames) : 0;
}

void rvc_stream_reset(rvc_stream_t* stream) {
  if (stream && stream->engine) stream->engine->Reset();
}

}  // extern "C"
