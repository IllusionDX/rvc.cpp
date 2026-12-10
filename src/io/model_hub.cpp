#include "io/model_hub.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winhttp.h>
#endif

namespace rvc::io {

namespace fs = std::filesystem;

namespace {

constexpr const char* kHfBaseUrl =
    "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/";

struct BaseModelSpec {
  const char* rel_path;
  uint64_t expected_size;
};

BaseModelSpec SpecFor(BaseModelKind kind) {
  switch (kind) {
    case BaseModelKind::Hubert:
      return {"hubert_base/pytorch_model.bin", 189206711ULL};
    case BaseModelKind::Rmvpe:
      return {"rmvpe.pt", 181184272ULL};
  }
  return {"", 0};
}

bool FileMatchesSize(const fs::path& p, uint64_t expected_size) {
  std::error_code ec;
  if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return false;
  const uint64_t sz = fs::file_size(p, ec);
  if (ec) return false;
  return expected_size == 0 ? (sz > 0) : (sz == expected_size);
}

#if defined(_WIN32)
bool DownloadUrlWinHttp(const std::string& url, const fs::path& dest_part, uint64_t expected_size,
                        std::string* err) {
  std::wstring wurl(url.begin(), url.end());
  URL_COMPONENTSW uc{};
  uc.dwStructSize = sizeof(uc);
  wchar_t host[256] = {};
  wchar_t path[2048] = {};
  uc.lpszHostName = host;
  uc.dwHostNameLength = 256;
  uc.lpszUrlPath = path;
  uc.dwUrlPathLength = 2048;
  if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc)) {
    if (err) *err = "WinHttpCrackUrl failed for " + url;
    return false;
  }

  HINTERNET hSession = WinHttpOpen(L"rvc.cpp/0.3", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                   WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
  if (!hSession) {
    if (err) *err = "WinHttpOpen failed";
    return false;
  }

  // Follow HTTPS -> HTTPS redirects automatically (HuggingFace resolves to LFS CDN)
  DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
  WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));

  HINTERNET hConnect = WinHttpConnect(hSession, uc.lpszHostName, uc.nPort, 0);
  if (!hConnect) {
    WinHttpCloseHandle(hSession);
    if (err) *err = "WinHttpConnect failed";
    return false;
  }

  DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
  HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", uc.lpszUrlPath, nullptr,
                                          WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
  if (!hRequest) {
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    if (err) *err = "WinHttpOpenRequest failed";
    return false;
  }

  bool ok = false;
  if (WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0,
                         0) &&
      WinHttpReceiveResponse(hRequest, nullptr)) {
    DWORD status = 0;
    DWORD status_sz = sizeof(status);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz,
                        WINHTTP_NO_HEADER_INDEX);
    if (status == 200) {
      std::ofstream out(dest_part, std::ios::binary | std::ios::trunc);
      if (out) {
        std::vector<char> buf(1 << 18);  // 256 KiB chunks
        uint64_t received = 0;
        int last_pct = -1;
        for (;;) {
          DWORD avail = 0;
          if (!WinHttpQueryDataAvailable(hRequest, &avail)) break;
          if (avail == 0) {
            ok = true;
            break;
          }
          DWORD to_read = (avail < buf.size()) ? avail : static_cast<DWORD>(buf.size());
          DWORD read = 0;
          if (!WinHttpReadData(hRequest, buf.data(), to_read, &read) || read == 0) break;
          out.write(buf.data(), static_cast<std::streamsize>(read));
          received += read;
          if (expected_size > 0) {
            const int pct = static_cast<int>((received * 100ULL) / expected_size);
            if (pct != last_pct) {
              std::fprintf(stderr, "\r[download] %3d%% (%llu / %llu MB)", pct,
                           static_cast<unsigned long long>(received / (1024 * 1024)),
                           static_cast<unsigned long long>(expected_size / (1024 * 1024)));
              std::fflush(stderr);
              last_pct = pct;
            }
          }
        }
        std::fprintf(stderr, "\n");
      } else if (err) {
        *err = "cannot open destination file: " + dest_part.string();
      }
    } else if (err) {
      *err = "HTTP error " + std::to_string(status) + " downloading " + url;
    }
  } else if (err) {
    *err = "WinHttp request failed for " + url;
  }

  WinHttpCloseHandle(hRequest);
  WinHttpCloseHandle(hConnect);
  WinHttpCloseHandle(hSession);
  return ok;
}
#else
bool DownloadUrlCurl(const std::string& url, const fs::path& dest_part, std::string* err) {
  std::string cmd = "curl -fSL --progress-bar \"" + url + "\" -o \"" + dest_part.string() + "\"";
  const int rc = std::system(cmd.c_str());
  if (rc != 0) {
    if (err) *err = "curl failed (exit " + std::to_string(rc) + ") for " + url;
    return false;
  }
  return true;
}
#endif

}  // namespace

std::string DefaultModelCacheDir() {
  if (const char* env = std::getenv("RVC_CACHE_DIR"); env && env[0] != '\0') {
    return env;
  }
#if defined(_WIN32)
  if (const char* local = std::getenv("LOCALAPPDATA"); local && local[0] != '\0') {
    return (fs::path(local) / "rvc" / "models").string();
  }
  if (const char* prof = std::getenv("USERPROFILE"); prof && prof[0] != '\0') {
    return (fs::path(prof) / ".cache" / "rvc" / "models").string();
  }
  return "assets";
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
    return (fs::path(xdg) / "rvc" / "models").string();
  }
  if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    return (fs::path(home) / ".cache" / "rvc" / "models").string();
  }
  return "assets";
#endif
}

bool EnsureBaseModel(BaseModelKind kind, const std::string& cache_dir, bool allow_download,
                     std::string* out_path, std::string* err) {
  if (!out_path) return false;
  const BaseModelSpec spec = SpecFor(kind);

  // 1. Check local ./assets/<rel_path> first (convenient for dev/repo checkouts)
  const fs::path local_asset = fs::path("assets") / spec.rel_path;
  if (FileMatchesSize(local_asset, spec.expected_size)) {
    *out_path = local_asset.string();
    return true;
  }

  // 2. Check user cache directory
  const fs::path base_dir = cache_dir.empty() ? fs::path(DefaultModelCacheDir()) : fs::path(cache_dir);
  const fs::path target = base_dir / spec.rel_path;
  if (FileMatchesSize(target, spec.expected_size)) {
    *out_path = target.string();
    return true;
  }

  if (!allow_download) {
    if (err) {
      *err = "missing base model " + std::string(spec.rel_path) +
             " (pass explicit path or enable auto-download)";
    }
    return false;
  }

  std::error_code ec;
  fs::create_directories(target.parent_path(), ec);
  const fs::path part = target.string() + ".part";
  const std::string url = std::string(kHfBaseUrl) + spec.rel_path;

  std::fprintf(stderr, "[info] downloading %s from HuggingFace -> %s\n", spec.rel_path,
               target.string().c_str());

#if defined(_WIN32)
  const bool ok = DownloadUrlWinHttp(url, part, spec.expected_size, err);
#else
  const bool ok = DownloadUrlCurl(url, part, err);
#endif
  if (!ok) {
    fs::remove(part, ec);
    return false;
  }

  if (!FileMatchesSize(part, spec.expected_size)) {
    if (err) *err = "downloaded file size mismatch for " + std::string(spec.rel_path);
    fs::remove(part, ec);
    return false;
  }

  fs::rename(part, target, ec);
  if (ec) {
    if (err) *err = "failed to finalize downloaded model: " + target.string();
    return false;
  }

  *out_path = target.string();
  return true;
}

}  // namespace rvc::io
