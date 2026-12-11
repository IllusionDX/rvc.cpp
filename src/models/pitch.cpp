#include "models/pitch.h"

#include <algorithm>
#include <cmath>

#include "models/crepe.h"
#include "models/fcpe.h"
#include "models/rmvpe.h"
#include "models/swiftf0.h"

namespace rvc::models {

const char* PitchMethodName(PitchMethod method) {
  switch (method) {
    case PitchMethod::Rmvpe: return "rmvpe";
    case PitchMethod::SwiftF0: return "swiftf0";
    case PitchMethod::Fcpe: return "fcpe";
    case PitchMethod::CrepeTiny: return "crepe-tiny";
    case PitchMethod::CrepeFull: return "crepe-full";
  }
  return "unknown";
}

std::vector<float> DecodeSalience(const float* probs, int64_t n_frames, int64_t n_bins,
                                  float cents_per_bin, double base_cents, float threshold,
                                  int64_t bin_lo, int64_t bin_hi) {
  std::vector<float> out(static_cast<size_t>(std::max<int64_t>(n_frames, 0)), 0.0f);
  if (!probs || n_frames <= 0 || n_bins <= 0) return out;
  bin_lo = std::clamp<int64_t>(bin_lo, 0, n_bins);
  bin_hi = (bin_hi < 0) ? n_bins : std::clamp<int64_t>(bin_hi, bin_lo, n_bins);
  if (bin_hi <= bin_lo) return out;
  for (int64_t t = 0; t < n_frames; ++t) {
    const float* row = probs + static_cast<size_t>(t * n_bins);
    int64_t best = bin_lo;
    float best_p = row[bin_lo];
    for (int64_t b = bin_lo + 1; b < bin_hi; ++b) {
      if (row[b] > best_p) {
        best_p = row[b];
        best = b;
      }
    }
    if (best_p < threshold) continue;
    const int64_t lo = std::max<int64_t>(bin_lo, best - 4);
    const int64_t hi = std::min<int64_t>(bin_hi - 1, best + 4);
    double num = 0.0;
    double den = 0.0;
    for (int64_t b = lo; b <= hi; ++b) {
      const double cent = base_cents + static_cast<double>(cents_per_bin * static_cast<float>(b));
      num += static_cast<double>(row[b]) * cent;
      den += static_cast<double>(row[b]);
    }
    if (den > 0.0) {
      const double cent = num / den;
      out[static_cast<size_t>(t)] = static_cast<float>(10.0 * std::pow(2.0, cent / 1200.0));
    }
  }
  return out;
}

std::unique_ptr<IPitchEstimator> CreatePitchEstimator(PitchMethod method,
                                                      const std::string& checkpoint_path,
                                                      bool cast_to_f32, std::string* err) {
  std::unique_ptr<IPitchEstimator> est;
  switch (method) {
    case PitchMethod::Rmvpe: est = std::make_unique<PitchEstimatorRmvpe>(); break;
    case PitchMethod::SwiftF0: est = std::make_unique<PitchEstimatorSwiftF0>(); break;
    case PitchMethod::Fcpe: est = std::make_unique<PitchEstimatorFcpe>(); break;
    case PitchMethod::CrepeTiny:
      est = std::make_unique<PitchEstimatorCrepe>(PitchMethod::CrepeTiny);
      break;
    case PitchMethod::CrepeFull:
      est = std::make_unique<PitchEstimatorCrepe>(PitchMethod::CrepeFull);
      break;
  }
  if (!est) {
    if (err) *err = "unknown pitch method";
    return nullptr;
  }
  if (!est->Load(checkpoint_path, cast_to_f32, err)) return nullptr;
  return est;
}

}  // namespace rvc::models
