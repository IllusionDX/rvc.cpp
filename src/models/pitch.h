#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rt/backend.h"

namespace rvc::models {

// Pitch estimator family selectable at the C API / CLI. All produce the same contract:
// f0 at 100 Hz (hop 160 @ 16 kHz), 0.0f = unvoiced.
enum class PitchMethod { Rmvpe, SwiftF0, Fcpe, CrepeTiny, CrepeFull };

const char* PitchMethodName(PitchMethod method);

// Shared 360-bin salience decoder. Bins are linear in cents from f_ref = 10 Hz:
// bin b -> 10 * 2^((base_cents + cents_per_bin * b) / 1200), base_cents = 1200*log2(32.70/10).
// Argmax/weighted-centroid run only over [bin_lo, bin_hi) (out-of-band bins masked, as in
// torchcrepe.postprocess); returns 0.0f when the in-band peak probability (periodicity) is
// below threshold. When `cent_weights` is non-null it holds per-bin cent values actually used
// for the centroid (e.g. dithered); otherwise analytic cents are used.
std::vector<float> DecodeSalience(const float* probs, int64_t n_frames, int64_t n_bins,
                                  float cents_per_bin, double base_cents, float threshold,
                                  int64_t bin_lo = 0, int64_t bin_hi = -1,
                                  const float* cent_weights = nullptr);

// Builds a per-bin cent table for torchcrepe-style decode: analytic cents plus triangular
// dither U(sum of two uniforms)-1 scaled to +-cents_per_bin, drawn once from `rng` (caller
// supplies the generator; torchcrepe uses scipy's unseeded triang.rvs).
std::vector<float> MakeDitheredCentTable(int64_t n_bins, float cents_per_bin, double base_cents);

// Creates a loaded estimator; nullptr + *err on any failure. Never substitutes another method.
std::unique_ptr<class IPitchEstimator> CreatePitchEstimator(PitchMethod method,
                                                            const std::string& checkpoint_path,
                                                            bool cast_to_f32, std::string* err);

class IPitchEstimator {
 public:
  virtual ~IPitchEstimator() = default;

  // Loads the checkpoint. Returns false with a readable reason; never loads a different method.
  virtual bool Load(const std::string& checkpoint_path, bool cast_to_f32 = true,
                    std::string* err = nullptr) = 0;

  virtual PitchMethod method() const = 0;
  virtual const char* name() const = 0;
  virtual bool loaded() const = 0;

  // F0 at 100 Hz for 16 kHz mono PCM, 0.0f = unvoiced.
  virtual bool EstimateF0(const float* pcm_16k, size_t num_samples, rt::Backend& backend,
                          std::vector<float>* out_f0, float threshold = 0.03f,
                          std::string* err = nullptr) = 0;

  // RMVPE-style median filter + voicing gate threshold, applied by the shared pipeline glue.
  virtual float default_threshold() const { return 0.03f; }
};

}  // namespace rvc::models
