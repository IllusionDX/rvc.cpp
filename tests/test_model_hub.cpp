#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "io/model_hub.h"

using namespace rvc::io;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* label, const std::string& detail = "") {
  if (!cond) {
    std::fprintf(stderr, "FAIL [%s] %s\n", label, detail.c_str());
    ++g_failures;
  }
}

}  // namespace

int main() {
  namespace fs = std::filesystem;

  // HF hub cache root resolution: $HF_HUB_CACHE wins.
  const std::string probe_cache = (fs::temp_directory_path() / "rvc_hf_test_cache").string();
#if defined(_WIN32)
  _putenv_s("HF_HUB_CACHE", probe_cache.c_str());
#else
  setenv("HF_HUB_CACHE", probe_cache.c_str(), 1);
#endif
  ExpectTrue(DefaultHfHubCacheDir() == probe_cache, "hf_hub_cache_env", DefaultHfHubCacheDir());

  // Local assets resolve without any network or download.
  const char* kAssets[] = {"assets/hubert_base/pytorch_model.bin", "assets/rmvpe.pt"};
  bool have_assets = true;
  for (const char* p : kAssets) {
    std::error_code ec;
    if (!fs::exists(p, ec)) have_assets = false;
  }
  if (!have_assets) {
    std::printf("SKIP model_hub resolution (assets/ not present in this checkout)\n");
    return g_failures ? 1 : 0;
  }

  std::string out, err;
  ExpectTrue(EnsureBaseModel(BaseModelKind::Hubert, "", false, &out, &err),
             "resolve_hubert_local", out + " err=" + err);
  ExpectTrue(out.find("pytorch_model.bin") != std::string::npos, "hubert_path", out);
  ExpectTrue(EnsureBaseModel(BaseModelKind::Rmvpe, "", false, &out, &err),
             "resolve_rmvpe_local", out + " err=" + err);
  ExpectTrue(out.find("rmvpe.pt") != std::string::npos, "rmvpe_path", out);

  if (g_failures) {
    std::fprintf(stderr, "test_model_hub: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_model_hub ok\n");
  return 0;
}
