#pragma once

#include <cstdint>
#include <string>

namespace rvc::io {

enum class BaseModelKind {
  Hubert,  // hubert_base/pytorch_model.bin (189,206,711 bytes)
  Rmvpe,   // rmvpe.pt (181,184,272 bytes)
};

// Returns the default OS cache directory for RVC base models:
//   $RVC_CACHE_DIR if set, else %LOCALAPPDATA%\rvc\models (Windows)
//   or $XDG_CACHE_HOME/rvc/models / $HOME/.cache/rvc/models (POSIX).
std::string DefaultModelCacheDir();

// Resolves a base model locally (checking local assets/ and cache_dir) and,
// if missing and `allow_download` is true, downloads it from HuggingFace
// (lj1995/VoiceConversionWebUI) into `cache_dir` with atomic .part -> rename.
bool EnsureBaseModel(BaseModelKind kind, const std::string& cache_dir, bool allow_download,
                     std::string* out_path, std::string* err = nullptr);

}  // namespace rvc::io
