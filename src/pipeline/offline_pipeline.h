#pragma once

#include <string>

#include "model/rvc_models.h"

namespace rvc {

struct OfflineOptions {
  std::string input_path;
  std::string output_path;
  ModelPaths models;
  int version = 2;              // 1 or 2
  int output_sample_rate = 40000;
  int final_sample_rate = 0;    // optional output WAV resample rate (0 = model sr)
  bool use_f0 = true;
  int speaker_id = 0;
  int backend = 0;              // rvc_backend_kind_t (0 = auto)
  int num_threads = 0;          // 0 = auto
  int f0_method = 0;            // rvc_f0_method_t (0 = rmvpe)
  float pitch_shift = 0.0f;     // semitones
  float index_rate = 0.0f;      // 0..1
  float filter_radius = 3.0f;   // median filter radius for F0 (0 = off)
  float rms_mix_rate = 0.25f;   // 0..1
  float protect = 0.33f;        // 0..0.5
  float noise_scale = 0.66666f;
  uint64_t rng_seed = 42;
  std::string cache_dir;        // empty -> DefaultModelCacheDir()
  bool auto_download = true;    // auto-fetch HuBERT & RMVPE from HuggingFace if omitted
  bool resample_only = false;
};

int RunOffline(const OfflineOptions& opts);

}  // namespace rvc
