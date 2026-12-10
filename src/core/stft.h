#pragma once

#include <vector>

#include "core/common.h"

namespace rvc {

struct Complex {
  f32 re = 0.0f;
  f32 im = 0.0f;
};

// In-place radix-2 FFT; n must be a power of two.
void Fft(std::vector<Complex>* data, bool inverse);

// Whole-buffer STFT. Returns frames of (n_fft/2 + 1) one-sided bins.
std::vector<std::vector<Complex>> Stft(const std::vector<f32>& x, int n_fft, int hop,
                                       const std::vector<f32>& window, bool center = true);

// Inverse STFT with weighted overlap-add. out_length < 0 uses the natural length.
std::vector<f32> Istft(const std::vector<std::vector<Complex>>& frames, int n_fft, int hop,
                       const std::vector<f32>& window, int out_length = -1, bool center = true);

// Periodic Hann window of length n.
std::vector<f32> HannWindow(int n);

}  // namespace rvc
