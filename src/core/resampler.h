#pragma once

#include "core/common.h"

namespace rvc {

// High-quality whole-buffer resampler using a windowed-sinc kernel.
// `taps` controls quality vs. cost (32 is a good default for offline work).
Audio Resample(const Audio& in, int out_sample_rate, int taps = 32);

// Cheap linear resampler, intended for low-latency streaming paths.
Audio ResampleLinear(const Audio& in, int out_sample_rate);

}  // namespace rvc
