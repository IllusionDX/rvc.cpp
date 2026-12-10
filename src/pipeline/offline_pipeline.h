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
  bool use_f0 = true;
  int speaker_id = 0;
  float pitch_shift = 0.0f;     // semitones
  float index_rate = 0.0f;      // 0..1
  float rms_mix_rate = 0.25f;   // 0..1
  float protect = 0.33f;        // 0..0.5
  float noise_scale = 0.66666f;
  bool resample_only = false;
};

int RunOffline(const OfflineOptions& opts);

}  // namespace rvc
