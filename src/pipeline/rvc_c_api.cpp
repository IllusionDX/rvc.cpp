#include "rvc.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "io/pth_loader.h"
#include "rt/backend.h"

struct rvc_context {
  rvc_model_config_t config;
  std::unique_ptr<rvc::rt::Backend> backend;
  rvc::io::PthCheckpoint hubert;
  rvc::io::PthCheckpoint rmvpe;
  rvc::io::PthCheckpoint generator;
  std::string last_error;
};

struct rvc_stream {
  rvc_context_t* ctx = nullptr;
  rvc_stream_config_t config;
};

namespace {

rvc::rt::BackendKind ToRtBackend(rvc_backend_kind_t k) {
  switch (k) {
    case RVC_BACKEND_CPU_AVX2: return rvc::rt::BackendKind::CpuAvx2;
    case RVC_BACKEND_VULKAN: return rvc::rt::BackendKind::Vulkan;
    case RVC_BACKEND_DIRECTML: return rvc::rt::BackendKind::DirectML;
    case RVC_BACKEND_METAL: return rvc::rt::BackendKind::Metal;
    case RVC_BACKEND_CUDA: return rvc::rt::BackendKind::Cuda;
    case RVC_BACKEND_AUTO:
    case RVC_BACKEND_CPU_REF:
    default:
      return rvc::rt::BackendKind::CpuRef;
  }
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
  cfg->backend = RVC_BACKEND_CPU_REF;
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
  return (ctx && !ctx->last_error.empty()) ? ctx->last_error.c_str() : "";
}

rvc_status_t rvc_create(const rvc_model_config_t* cfg, rvc_context_t** out_ctx) {
  if (!cfg || !out_ctx) return RVC_ERR_INVALID_ARG;
  *out_ctx = nullptr;

  auto ctx = std::make_unique<rvc_context>();
  ctx->config = *cfg;
  ctx->backend = rvc::rt::CreateBackend(ToRtBackend(cfg->backend));
  if (!ctx->backend) return RVC_ERR_BACKEND;

  rvc::io::PthLoadOptions load_opts;
  load_opts.fuse_weight_norm = true;
  load_opts.cast_float_to_f32 = (ctx->backend->kind() == rvc::rt::BackendKind::CpuRef);

  std::string err;
  if (cfg->hubert_path && cfg->hubert_path[0] != '\0') {
    if (!ctx->hubert.Load(cfg->hubert_path, load_opts, &err)) {
      return RVC_ERR_IO;
    }
  }
  if (cfg->use_f0 && cfg->rmvpe_path && cfg->rmvpe_path[0] != '\0') {
    if (!ctx->rmvpe.Load(cfg->rmvpe_path, load_opts, &err)) {
      return RVC_ERR_IO;
    }
  }
  if (cfg->generator_path && cfg->generator_path[0] != '\0') {
    if (!ctx->generator.Load(cfg->generator_path, load_opts, &err)) {
      return RVC_ERR_IO;
    }
    if (!ctx->generator.ValidateRvcConfig(static_cast<int32_t>(cfg->version), cfg->sample_rate,
                                          cfg->use_f0, &err)) {
      return RVC_ERR_FORMAT;
    }
  }

  *out_ctx = ctx.release();
  return RVC_OK;
}

void rvc_destroy(rvc_context_t* ctx) {
  delete ctx;
}

rvc_status_t rvc_convert_buffer(rvc_context_t* ctx, const float* input_pcm, size_t input_frames,
                                int32_t input_sample_rate, const rvc_infer_params_t* params,
                                float** out_pcm, size_t* out_frames, int32_t* out_sample_rate) {
  (void)input_pcm;
  (void)input_frames;
  (void)input_sample_rate;
  (void)params;
  (void)out_pcm;
  (void)out_frames;
  (void)out_sample_rate;
  if (!ctx) return RVC_ERR_INVALID_ARG;
  ctx->last_error = "full offline inference pipeline will be wired in M3-M5";
  return RVC_ERR_UNSUPPORTED;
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
  auto s = std::make_unique<rvc_stream>();
  s->ctx = ctx;
  s->config = *cfg;
  *out_stream = s.release();
  return RVC_OK;
}

void rvc_stream_destroy(rvc_stream_t* stream) {
  delete stream;
}

rvc_status_t rvc_stream_push(rvc_stream_t* stream, const float* input_pcm, size_t input_frames,
                             const rvc_infer_params_t* params) {
  (void)input_pcm;
  (void)input_frames;
  (void)params;
  if (!stream || !stream->ctx) return RVC_ERR_INVALID_ARG;
  stream->ctx->last_error = "streaming inference will be wired in M6";
  return RVC_ERR_UNSUPPORTED;
}

size_t rvc_stream_available(const rvc_stream_t* stream) {
  (void)stream;
  return 0;
}

size_t rvc_stream_pop(rvc_stream_t* stream, float* out_pcm, size_t max_frames) {
  (void)stream;
  (void)out_pcm;
  (void)max_frames;
  return 0;
}

void rvc_stream_reset(rvc_stream_t* stream) {
  (void)stream;
}

}  // extern "C"
