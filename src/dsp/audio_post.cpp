#include "dsp/audio_post.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace rvc::dsp {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Biquad {
  double b0 = 1.0, b1 = 0.0, b2 = 0.0;
  double a1 = 0.0, a2 = 0.0;

  void FilterForward(std::vector<double>& x) const {
    double z1 = 0.0, z2 = 0.0;
    for (double& s : x) {
      const double y = b0 * s + z1;
      z1 = b1 * s - a1 * y + z2;
      z2 = b2 * s - a2 * y;
      s = y;
    }
  }
};

// Designs a 5th-order Butterworth high-pass filter as 3 cascaded sections (2 biquads + 1 first-order)
// normalized to unity gain at Nyquist (z = -1).
std::vector<Biquad> DesignHighPassButter5(double cutoff_hz, double sample_rate) {
  const double wc = std::tan(kPi * cutoff_hz / sample_rate);
  std::vector<Biquad> sections;
  sections.reserve(3);

  // 2 complex-conjugate pole pairs (k = 0, 1) for N = 5
  for (int k = 0; k < 2; ++k) {
    const double theta = kPi * (2.0 * k + 5.0 + 1.0) / (2.0 * 5.0);
    const std::complex<double> sk(std::cos(theta), std::sin(theta));
    const std::complex<double> pk = wc / sk;
    const std::complex<double> zk = (1.0 + pk) / (1.0 - pk);

    Biquad bq;
    bq.a1 = -2.0 * zk.real();
    bq.a2 = std::norm(zk);
    // Zeros at z = +1 -> (1 - z^-1)^2 = 1 - 2 z^-1 + z^-2
    // Normalize gain at Nyquist (z = -1): num = 4, den = 1 - a1 + a2
    const double g = (1.0 - bq.a1 + bq.a2) / 4.0;
    bq.b0 = g;
    bq.b1 = -2.0 * g;
    bq.b2 = g;
    sections.push_back(bq);
  }

  // 1 real pole at s = -1 -> p = -wc -> z = (1 - wc) / (1 + wc)
  {
    const double z0 = (1.0 - wc) / (1.0 + wc);
    Biquad bq;
    bq.a1 = -z0;
    bq.a2 = 0.0;
    // Zero at z = +1 -> (1 - z^-1); gain at Nyquist (z = -1): num = 2, den = 1 - a1
    const double g = (1.0 - bq.a1) / 2.0;
    bq.b0 = g;
    bq.b1 = -g;
    bq.b2 = 0.0;
    sections.push_back(bq);
  }
  return sections;
}

std::vector<float> ComputeRmsFrames(const float* x, size_t n, size_t frame_len, size_t hop) {
  if (n == 0 || hop == 0) return {};
  const size_t pad = frame_len / 2;
  const size_t n_frames = (n / hop) + 1;
  std::vector<float> rms(n_frames, 0.0f);
  for (size_t f = 0; f < n_frames; ++f) {
    const int64_t center = static_cast<int64_t>(f * hop);
    const int64_t start = center - static_cast<int64_t>(pad);
    double sum_sq = 0.0;
    for (size_t i = 0; i < frame_len; ++i) {
      const int64_t idx = start + static_cast<int64_t>(i);
      if (idx >= 0 && idx < static_cast<int64_t>(n)) {
        const double v = x[idx];
        sum_sq += v * v;
      }
    }
    rms[f] = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(frame_len)));
  }
  return rms;
}

float SampleLinear(const std::vector<float>& v, double pos) {
  if (v.empty()) return 0.0f;
  if (pos <= 0.0) return v.front();
  if (pos >= static_cast<double>(v.size() - 1)) return v.back();
  const size_t i0 = static_cast<size_t>(pos);
  const double frac = pos - static_cast<double>(i0);
  return static_cast<float>(v[i0] * (1.0 - frac) + v[i0 + 1] * frac);
}

}  // namespace

void ApplyHighPassButterworth(std::vector<float>* pcm, int sample_rate, double cutoff_hz) {
  if (!pcm || pcm->size() < 32 || sample_rate <= 0 || cutoff_hz <= 0.0) return;
  const auto sections = DesignHighPassButter5(cutoff_hz, static_cast<double>(sample_rate));

  // Reflect-pad ends by 32 samples to minimize edge transients (like scipy.signal.filtfilt)
  const size_t pad = std::min<size_t>(32, pcm->size() - 1);
  const size_t n = pcm->size();
  std::vector<double> buf(n + 2 * pad);
  for (size_t i = 0; i < pad; ++i) {
    buf[i] = 2.0 * (*pcm)[0] - (*pcm)[pad - i];
  }
  for (size_t i = 0; i < n; ++i) buf[pad + i] = (*pcm)[i];
  for (size_t i = 0; i < pad; ++i) {
    buf[pad + n + i] = 2.0 * (*pcm)[n - 1] - (*pcm)[n - 2 - i];
  }

  for (const auto& s : sections) s.FilterForward(buf);
  std::reverse(buf.begin(), buf.end());
  for (const auto& s : sections) s.FilterForward(buf);
  std::reverse(buf.begin(), buf.end());

  for (size_t i = 0; i < n; ++i) {
    (*pcm)[i] = static_cast<float>(buf[pad + i]);
  }
}

void ApplyRmsEnvelopeMatch(const float* in_16k, size_t n_16k, std::vector<float>* out_pcm,
                           int out_sample_rate, float rms_mix_rate) {
  if (!in_16k || n_16k == 0 || !out_pcm || out_pcm->empty() || out_sample_rate <= 0) return;
  if (rms_mix_rate >= 1.0f - 1e-5f) return;
  rms_mix_rate = std::clamp(rms_mix_rate, 0.0f, 1.0f);

  const size_t hop1 = 320;
  const size_t frame1 = 800;
  const size_t hop2 = static_cast<size_t>(out_sample_rate / 50);
  const size_t frame2 = hop2 * 2;

  const auto rms1 = ComputeRmsFrames(in_16k, n_16k, frame1, hop1);
  const auto rms2 = ComputeRmsFrames(out_pcm->data(), out_pcm->size(), frame2, hop2);
  if (rms1.empty() || rms2.empty()) return;

  const size_t n_out = out_pcm->size();
  const double exp_in = 1.0 - static_cast<double>(rms_mix_rate);
  const double scale1 = static_cast<double>(rms1.size() - 1) / std::max<size_t>(n_out - 1, 1);
  const double scale2 = static_cast<double>(rms2.size() - 1) / std::max<size_t>(n_out - 1, 1);

  for (size_t i = 0; i < n_out; ++i) {
    const double r1 = std::max<double>(SampleLinear(rms1, i * scale1), 0.0);
    const double r2 = std::max<double>(SampleLinear(rms2, i * scale2), 1e-6);
    const double gain = std::pow(r1 / r2, exp_in);
    (*out_pcm)[i] = std::clamp(static_cast<float>((*out_pcm)[i] * gain), -1.0f, 1.0f);
  }
}

void ApplyVoicelessProtect(rt::Tensor* feats, const rt::Tensor& feats0,
                           const std::vector<float>& f0_100hz, float protect) {
  if (!feats || protect >= 0.5f || f0_100hz.empty()) return;
  protect = std::clamp(protect, 0.0f, 0.5f);
  if (feats->ndim != 3 || feats0.ndim != 3 || feats->shape[1] != feats0.shape[1] ||
      feats->shape[2] != feats0.shape[2]) {
    return;
  }

  const int64_t T50 = feats->shape[1];
  const int64_t D = feats->shape[2];
  for (int64_t t = 0; t < T50; ++t) {
    const size_t f0_i0 = std::min<size_t>(static_cast<size_t>(2 * t), f0_100hz.size() - 1);
    const size_t f0_i1 = std::min<size_t>(static_cast<size_t>(2 * t + 1), f0_100hz.size() - 1);
    // Unvoiced frame if both 100 Hz sub-frames have F0 < 1 Hz
    if (f0_100hz[f0_i0] < 1.0f && f0_100hz[f0_i1] < 1.0f) {
      for (int64_t d = 0; d < D; ++d) {
        const float v = feats->ReadF32At(0, t, d) * protect +
                        feats0.ReadF32At(0, t, d) * (1.0f - protect);
        feats->WriteF32At(v, 0, t, d);
      }
    }
  }
}

}  // namespace rvc::dsp
