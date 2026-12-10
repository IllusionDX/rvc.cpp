#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rt/tensor.h"

namespace rvc::dsp {

// Applies a zero-phase (filtfilt) 5th-order Butterworth high-pass filter at `cutoff_hz`
// (default 48 Hz @ 16 kHz, matching RVC-Project vc_infer_pipeline.py) to remove DC/rumble.
void ApplyHighPassButterworth(std::vector<float>* pcm, int sample_rate = 16000,
                              double cutoff_hz = 48.0);

// Matches the output RMS volume envelope to the input 16 kHz audio envelope
// (matching RVC-Project vc_infer_pipeline.py `change_rms`).
//   rms_mix_rate = 0.0 -> strictly follows input envelope (best noise suppression in silence)
//   rms_mix_rate = 1.0 -> keeps raw model output envelope
void ApplyRmsEnvelopeMatch(const float* in_16k, size_t n_16k, std::vector<float>* out_pcm,
                           int out_sample_rate, float rms_mix_rate);

// Protects voiceless consonants and unvoiced regions from FAISS retrieval artifacts
// (matching RVC-Project vc_infer_pipeline.py `protect` parameter, default 0.33, disabled at >= 0.5).
// Operates in-place on 50 Hz `feats` [1, T_50, D] using pre-retrieval `feats0` and 100 Hz `f0`.
void ApplyVoicelessProtect(rt::Tensor* feats, const rt::Tensor& feats0,
                           const std::vector<float>& f0_100hz, float protect);

}  // namespace rvc::dsp
