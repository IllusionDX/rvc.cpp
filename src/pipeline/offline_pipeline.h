#pragma once

#include <string>

#include "core/common.h"
#include "model/rvc_models.h"

namespace rvc {

struct OfflineOptions {
  std::string input_path;
  std::string output_path;
  ModelPaths models;                  // empty -> DSP-only pass-through
  int output_sample_rate = 40000;     // RVC v2 default is 40 kHz
  int pitch_shift = 0;                // semitones
  bool resample_only = false;
};

// Runs one offline conversion. Returns 0 on success.
int RunOffline(const OfflineOptions& opts);

}  // namespace rvc
