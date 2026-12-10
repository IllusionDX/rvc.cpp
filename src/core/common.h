#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rvc {

using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

namespace cfg {

// Content/feature extraction runs at 16 kHz with a 20 ms hop (50 fps).
constexpr int kInputSampleRate = 16000;
constexpr int kFeatureHop = 320;

// RVC v2 pitch coarse quantization (256 bins over the mel range of f0).
constexpr int kF0Bins = 256;
constexpr f32 kF0Min = 50.0f;
constexpr f32 kF0Max = 1100.0f;

constexpr f32 kPi = 3.14159265358979323846f;
constexpr f64 kPiD = 3.14159265358979323846;

}  // namespace cfg

// Mono audio buffer, samples normalised to [-1, 1].
struct Audio {
  int sample_rate = cfg::kInputSampleRate;
  std::vector<f32> samples;
};

}  // namespace rvc
