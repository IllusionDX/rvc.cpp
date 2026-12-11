#include "core/stft.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace rvc {

void Fft(std::vector<Complex>* data, bool inverse) {
  const int n = static_cast<int>(data->size());
  if (n <= 1) return;

  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap((*data)[i], (*data)[j]);
  }

  const f32 sign = inverse ? 1.0f : -1.0f;
  for (int len = 2; len <= n; len <<= 1) {
    const f32 ang = sign * 2.0f * cfg::kPi / static_cast<f32>(len);
    const Complex wlen{std::cos(ang), std::sin(ang)};
    for (int i = 0; i < n; i += len) {
      for (int k = 0; k < len / 2; ++k) {
        // Direct twiddle instead of repeated multiplication: the recurrence accumulates
        // float32 error that leaks a ~1e-5 magnitude floor into empty bins (visible after
        // log-mel compression in SwiftF0's high bands; RMVPE/FCPE are unaffected in
        // practice but benefit too).
        const f32 wa = ang * static_cast<f32>(k);
        const Complex w{std::cos(wa), std::sin(wa)};
        const Complex u = (*data)[i + k];
        const Complex t = (*data)[i + k + len / 2];
        const Complex v{t.re * w.re - t.im * w.im, t.re * w.im + t.im * w.re};
        (*data)[i + k] = {u.re + v.re, u.im + v.im};
        (*data)[i + k + len / 2] = {u.re - v.re, u.im - v.im};
      }
    }
  }

  if (inverse) {
    const f32 inv = 1.0f / static_cast<f32>(n);
    for (Complex& c : *data) {
      c.re *= inv;
      c.im *= inv;
    }
  }
}

std::vector<f32> HannWindow(int n) {
  std::vector<f32> w(n);
  for (int i = 0; i < n; ++i) {
    w[i] = 0.5f - 0.5f * std::cos(2.0f * cfg::kPi * static_cast<f32>(i) / static_cast<f32>(n));
  }
  return w;
}

std::vector<std::vector<Complex>> Stft(const std::vector<f32>& x, int n_fft, int hop,
                                       const std::vector<f32>& window, bool center) {
  const int pad = center ? n_fft / 2 : 0;
  const int n = static_cast<int>(x.size());
  const int padded = n + 2 * pad;
  if (padded < n_fft || hop <= 0) return {};

  const int frames = 1 + (padded - n_fft) / hop;
  const int bins = n_fft / 2 + 1;
  std::vector<std::vector<Complex>> out(frames, std::vector<Complex>(bins));

  auto sample = [&](int i) -> f32 {
    const int src = i - pad;
    if (src < 0 || src >= n) return 0.0f;  // zero padding at the borders
    return x[src];
  };

  std::vector<Complex> buf(n_fft);
  for (int f = 0; f < frames; ++f) {
    for (int i = 0; i < n_fft; ++i) {
      buf[i].re = sample(f * hop + i) * window[i];
      buf[i].im = 0.0f;
    }
    Fft(&buf, false);
    for (int b = 0; b < bins; ++b) out[f][b] = buf[b];
  }
  return out;
}

std::vector<f32> Istft(const std::vector<std::vector<Complex>>& frames, int n_fft, int hop,
                       const std::vector<f32>& window, int out_length, bool center) {
  if (frames.empty()) return {};
  const int pad = center ? n_fft / 2 : 0;
  const int frames_n = static_cast<int>(frames.size());
  const int total = (frames_n - 1) * hop + n_fft;

  std::vector<f32> acc(total, 0.0f);
  std::vector<f32> norm(total, 0.0f);
  std::vector<Complex> buf(n_fft);

  for (int f = 0; f < frames_n; ++f) {
    // Rebuild the full Hermitian-symmetric spectrum.
    for (int b = 0; b < n_fft; ++b) {
      const int src = b <= n_fft / 2 ? b : n_fft - b;
      const Complex c = frames[f][src];
      buf[b] = (b <= n_fft / 2) ? c : Complex{c.re, -c.im};
    }
    Fft(&buf, true);
    for (int i = 0; i < n_fft; ++i) {
      const int idx = f * hop + i;
      acc[idx] += buf[i].re * window[i];
      norm[idx] += window[i] * window[i];
    }
  }

  const int start = pad;
  const int natural = total - 2 * pad;
  const int length = out_length >= 0 ? out_length : natural;
  std::vector<f32> out(length, 0.0f);
  for (int i = 0; i < length; ++i) {
    const int idx = start + i;
    if (idx < 0 || idx >= total) continue;
    out[i] = norm[idx] > 1e-8f ? acc[idx] / norm[idx] : 0.0f;
  }
  return out;
}

}  // namespace rvc
