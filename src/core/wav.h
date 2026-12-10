#pragma once

#include <string>

#include "core/common.h"

namespace rvc {

// Loads a mono mix-down of the first audio stream. Supports PCM 16/24/32-bit
// and IEEE float 32-bit WAV files.
bool LoadWav(const std::string& path, Audio* out);

// Writes mono audio. Defaults to 16-bit PCM; set float32 for IEEE float.
bool SaveWav(const std::string& path, const Audio& in, bool float32 = false);

}  // namespace rvc
