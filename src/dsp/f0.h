#pragma once

#include <vector>

#include "core/common.h"

namespace rvc {

// Mel scale used by RVC for pitch-conditional inputs.
f32 HzToMel(f32 hz);
f32 MelToHz(f32 mel);

// Maps an f0 in Hz to one of cfg::kF0Bins coarse bins (1-based, as in RVC).
int HzToCoarse(f32 hz);

// Inverse mapping: coarse bin back to the bin-centre frequency in Hz.
f32 CoarseToHz(int coarse);

// Fills unvoiced frames (f0 <= 0) by linear interpolation between voiced ones.
std::vector<f32> InterpolateF0(const std::vector<f32>& f0);

}  // namespace rvc
