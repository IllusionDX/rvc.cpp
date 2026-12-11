#pragma once

#include <cstdint>
#include <string>

namespace rvc::io {

enum class BaseModelKind {
  Hubert,  // hubert_base/pytorch_model.bin (189,206,711 bytes), sha256 cc8c20f4...
  Rmvpe,   // rmvpe.pt (181,184,272 bytes), sha256 6d62215f...
};

// Returns the default OS cache directory for RVC base models:
//   $RVC_CACHE_DIR if set, else the Windows local app-data rvc/models dir
//   or $XDG_CACHE_HOME/rvc/models / $HOME/.cache/rvc/models (POSIX).
std::string DefaultModelCacheDir();

// Returns the standard Hugging Face hub cache root, following the official
// resolution order: $HF_HUB_CACHE, else $HF_HOME/hub, else
// $XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub.
// (HF_HOME itself defaults under $XDG_CACHE_HOME/huggingface or ~/.cache/huggingface.)
std::string DefaultHfHubCacheDir();

// Resolves a base model in this order:
//   1. explicit local assets/<rel_path> (repo checkout convenience),
//   2. the pinned revision in the standard HF hub cache (shared with Python tools),
//   3. cache_dir (rvc's own download cache),
//   4. download from the Hub at the pinned revision into the HF cache layout
//      (content-addressed blobs + snapshots), when `allow_download` is true.
// Downloads authenticate with $HF_TOKEN / $HUGGING_FACE_HUB_TOKEN / the token file
// (~/.cache/huggingface/token) when present, and are verified against the blob's
// SHA-256 (the X-Linked-ETag) before being accepted.
bool EnsureBaseModel(BaseModelKind kind, const std::string& cache_dir, bool allow_download,
                     std::string* out_path, std::string* err = nullptr);

}  // namespace rvc::io
