#include "pipeline/offline_pipeline.h"

#include <cstring>

#include "core/log.h"
#include "core/resampler.h"
#include "core/wav.h"
#include "io/model_hub.h"
#include "rvc.h"

namespace rvc {

namespace {

// Canonical name() of each backend, as returned by rvc_active_backend_name().
const char* BackendKindLabel(int kind) {
  switch (static_cast<rvc_backend_kind_t>(kind)) {
    case RVC_BACKEND_CPU_REF: return "cpu_ref";
    case RVC_BACKEND_CPU_AVX2: return "cpu_avx2";
    case RVC_BACKEND_CPU_NEON: return "cpu_neon";
    case RVC_BACKEND_VULKAN: return "vulkan";
    case RVC_BACKEND_CUDA: return "cuda";
    default: return "auto";
  }
}

/* One line per backend the CLI accepts: usable cause or reason. */
void LogBackends() {
  const rvc_backend_kind_t kinds[] = {RVC_BACKEND_AUTO, RVC_BACKEND_CUDA, RVC_BACKEND_VULKAN,
                                      RVC_BACKEND_CPU_AVX2, RVC_BACKEND_CPU_NEON,
                                      RVC_BACKEND_CPU_REF};
  for (const rvc_backend_kind_t kind : kinds) {
    char err[1024] = {};
    const int32_t ok = rvc_backend_available(kind, err, sizeof(err));
    const char* label =
        (kind == RVC_BACKEND_AUTO) ? "auto" : BackendKindLabel(static_cast<int>(kind));
    if (ok) {
      RVC_INFO("backend %s: available%s%s", label, err[0] ? " -> " : "", err);
    } else {
      RVC_INFO("backend %s: unavailable: %s", label, err);
    }
  }
}

}  // namespace

int RunOffline(const OfflineOptions& opts) {
  Audio input;
  if (!LoadWav(opts.input_path, &input)) return 1;

  const double seconds =
      input.sample_rate > 0 ? static_cast<double>(input.samples.size()) / input.sample_rate : 0.0;
  RVC_INFO("input duration: %.2f s @ %d Hz (%zu samples)", seconds, input.sample_rate,
           input.samples.size());

  const bool dsp_only = opts.resample_only || opts.models.generator.empty();
  if (dsp_only) {
    Audio output = Resample(input, opts.output_sample_rate);
    if (!SaveWav(opts.output_path, output)) return 1;
    RVC_INFO("wrote %s (%zu frames @ %d Hz)", opts.output_path.c_str(), output.samples.size(),
             output.sample_rate);
    return 0;
  }

  std::string hubert_path = opts.models.content_encoder;
  std::string pitch_path = opts.models.pitch_estimator;
  std::string hub_err;

  if (hubert_path.empty()) {
    if (!io::EnsureBaseModel(io::BaseModelKind::Hubert, opts.cache_dir, opts.auto_download,
                             &hubert_path, &hub_err)) {
      RVC_ERROR("failed to resolve HuBERT base model: %s", hub_err.c_str());
      return 1;
    }
    RVC_INFO("using HuBERT: %s", hubert_path.c_str());
  }
  if (opts.use_f0 && pitch_path.empty()) {
    // Only RMVPE is auto-downloadable; other estimators require an explicit --pitch-model.
    if (opts.f0_method != RVC_F0_RMVPE) {
      RVC_ERROR("pitch estimator for --f0-method requires an explicit --pitch-model path");
      return 1;
    }
    if (!io::EnsureBaseModel(io::BaseModelKind::Rmvpe, opts.cache_dir, opts.auto_download,
                             &pitch_path, &hub_err)) {
      RVC_ERROR("failed to resolve RMVPE base model: %s", hub_err.c_str());
      return 1;
    }
    RVC_INFO("using RMVPE: %s", pitch_path.c_str());
  }

  rvc_model_config_t cfg;
  rvc_model_config_default(&cfg);
  cfg.version = (opts.version == 1) ? RVC_VERSION_V1 : RVC_VERSION_V2;
  cfg.sample_rate = opts.output_sample_rate;
  cfg.use_f0 = opts.use_f0 ? 1 : 0;
  cfg.speaker_id = opts.speaker_id;
  cfg.backend = static_cast<rvc_backend_kind_t>(opts.backend);
  cfg.f0_method = static_cast<rvc_f0_method_t>(opts.f0_method);
  cfg.num_threads = opts.num_threads;
  cfg.hubert_path = hubert_path.c_str();
  cfg.rmvpe_path = pitch_path.empty() ? nullptr : pitch_path.c_str();
  cfg.pitch_path = pitch_path.empty() ? nullptr : pitch_path.c_str();
  cfg.generator_path = opts.models.generator.c_str();
  cfg.index_path = opts.models.feature_index.empty() ? nullptr : opts.models.feature_index.c_str();

  rvc_context_t* ctx = nullptr;
  rvc_status_t st = rvc_create(&cfg, &ctx);
  if (st != RVC_OK) {
    // Report the reason verbatim: an explicitly requested backend never falls back silently.
    RVC_ERROR("rvc_create failed: %s (%s)", rvc_status_string(st), rvc_last_error(nullptr));
    return 1;
  }
  const char* active_backend = rvc_active_backend_name(ctx);
  RVC_INFO("backend: %s", (active_backend && active_backend[0]) ? active_backend : "unknown");
  if (opts.backend != RVC_BACKEND_AUTO && active_backend &&
      std::strcmp(active_backend, BackendKindLabel(opts.backend)) != 0) {
    RVC_WARN("requested backend '%s' but '%s' is running", BackendKindLabel(opts.backend),
             active_backend);
  }

  rvc_infer_params_t params;
  rvc_infer_params_default(&params);
  params.pitch_shift_semitones = opts.pitch_shift;
  params.index_rate = opts.index_rate;
  params.filter_radius = opts.filter_radius;
  params.rms_mix_rate = opts.rms_mix_rate;
  params.protect = opts.protect;
  params.noise_scale = opts.noise_scale;
  params.rng_seed = opts.rng_seed;

  float* out_pcm = nullptr;
  size_t out_frames = 0;
  int32_t out_sr = 0;
  st = rvc_convert_buffer(ctx, input.samples.data(), input.samples.size(), input.sample_rate,
                          &params, &out_pcm, &out_frames, &out_sr);
  if (st != RVC_OK) {
    RVC_ERROR("rvc_convert_buffer failed: %s (%s)", rvc_status_string(st), rvc_last_error(ctx));
    rvc_destroy(ctx);
    return 1;
  }

  Audio output;
  output.sample_rate = out_sr;
  output.samples.assign(out_pcm, out_pcm + out_frames);
  rvc_free_buffer(out_pcm);
  rvc_destroy(ctx);

  if (opts.final_sample_rate > 0 && opts.final_sample_rate != output.sample_rate) {
    output = Resample(output, opts.final_sample_rate);
  }

  if (!SaveWav(opts.output_path, output)) return 1;
  RVC_INFO("wrote %s (%zu frames @ %d Hz)", opts.output_path.c_str(), output.samples.size(),
           output.sample_rate);
  return 0;
}

}  // namespace rvc
