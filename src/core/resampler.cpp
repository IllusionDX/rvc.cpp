#include "core/resampler.h"

#include <algorithm>
#include <cmath>

namespace rvc {
namespace {

double Sinc(double x) {
  if (std::fabs(x) < 1e-9) return 1.0;
  const double px = cfg::kPiD * x;
  return std::sin(px) / px;
}

std::size_t OutputLength(std::size_t in_len, int in_sr, int out_sr) {
  const double ratio = static_cast<double>(in_sr) / out_sr;
  return static_cast<std::size_t>(std::llround(static_cast<double>(in_len) / ratio));
}

}  // namespace

Audio Resample(const Audio& in, int out_sample_rate, int taps) {
  Audio out;
  out.sample_rate = out_sample_rate;
  if (in.samples.empty() || in.sample_rate == out_sample_rate) {
    out.samples = in.samples;
    return out;
  }
  const int half = std::max(1, taps / 2);
  const int n = static_cast<int>(in.samples.size());
  const double ratio = static_cast<double>(in.sample_rate) / out_sample_rate;
  const double cutoff = std::min(1.0, static_cast<double>(out_sample_rate) / in.sample_rate);

  out.samples.resize(OutputLength(in.samples.size(), in.sample_rate, out_sample_rate), 0.0f);
  for (std::size_t j = 0; j < out.samples.size(); ++j) {
    const double pos = static_cast<double>(j) * ratio;
    const int center = static_cast<int>(std::floor(pos));
    double acc = 0.0;
    double norm = 0.0;
    for (int k = -half + 1; k <= half; ++k) {
      const int idx = center + k;
      if (idx < 0 || idx >= n) continue;
      const double d = pos - idx;
      const double window = 0.5 + 0.5 * std::cos(cfg::kPiD * d / half);
      const double w = cutoff * Sinc(cutoff * d) * window;
      acc += w * in.samples[idx];
      norm += w;
    }
    out.samples[j] = static_cast<f32>(norm != 0.0 ? acc / norm : 0.0);
  }
  return out;
}

Audio ResampleLinear(const Audio& in, int out_sample_rate) {
  Audio out;
  out.sample_rate = out_sample_rate;
  if (in.samples.empty() || in.sample_rate == out_sample_rate) {
    out.samples = in.samples;
    return out;
  }
  const int n = static_cast<int>(in.samples.size());
  const double ratio = static_cast<double>(in.sample_rate) / out_sample_rate;
  out.samples.resize(OutputLength(in.samples.size(), in.sample_rate, out_sample_rate), 0.0f);
  for (std::size_t j = 0; j < out.samples.size(); ++j) {
    const double pos = static_cast<double>(j) * ratio;
    const int i0 = static_cast<int>(std::floor(pos));
    const int i1 = std::min(i0 + 1, n - 1);
    const double frac = pos - i0;
    const f32 a = (i0 >= 0 && i0 < n) ? in.samples[i0] : 0.0f;
    const f32 b = in.samples[i1];
    out.samples[j] = static_cast<f32>(a + (b - a) * frac);
  }
  return out;
}

}  // namespace rvc
