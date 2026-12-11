#include "io/model_hub.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winhttp.h>
#else
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace rvc::io {

namespace fs = std::filesystem;

namespace {

// Official Hub coordinates for the base-model repo. The revision is pinned to a
// commit (not the floating "main") so the expected hashes below stay meaningful;
// resolve/main currently points at this commit (verified against the Hub API).
constexpr const char* kHfRepoId = "lj1995/VoiceConversionWebUI";
constexpr const char* kHfRevision = "e6d0c1a17da07c33557852f9dfa2bd44cc75737d";
constexpr const char* kHfBaseUrl = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/";

struct BaseModelSpec {
  const char* rel_path;
  uint64_t expected_size;
  const char* sha256;  // lowercase hex SHA-256 of the blob (also its X-Linked-ETag)
};

BaseModelSpec SpecFor(BaseModelKind kind) {
  switch (kind) {
    case BaseModelKind::Hubert:
      return {"hubert_base/pytorch_model.bin", 189206711ULL,
              "cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5"};
    case BaseModelKind::Rmvpe:
      return {"rmvpe.pt", 181184272ULL,
              "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"};
  }
  return {"", 0, ""};
}

bool FileMatchesSize(const fs::path& p, uint64_t expected_size) {
  std::error_code ec;
  if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return false;
  const uint64_t sz = fs::file_size(p, ec);
  if (ec) return false;
  return expected_size == 0 ? (sz > 0) : (sz == expected_size);
}

// --- environment helpers (mirroring huggingface_hub's resolution order) ---

std::string GetEnv(const char* name) {
  const char* v = std::getenv(name);
  return (v && v[0] != '\0') ? std::string(v) : std::string();
}

std::string HomeDir() {
#if defined(_WIN32)
  std::string home = GetEnv("USERPROFILE");
  if (!home.empty()) return home;
  home = GetEnv("HOME");
  return home;
#else
  std::string home = GetEnv("HOME");
  return home;
#endif
}

// HF_HOME equivalent: $HF_HOME, else $XDG_CACHE_HOME/huggingface, else ~/.cache/huggingface.
fs::path HfHomeDir() {
  const std::string hf_home = GetEnv("HF_HOME");
  if (!hf_home.empty()) return fs::path(hf_home);
  const std::string xdg = GetEnv("XDG_CACHE_HOME");
  if (!xdg.empty()) return fs::path(xdg) / "huggingface";
  const std::string home = HomeDir();
  if (!home.empty()) return fs::path(home) / ".cache" / "huggingface";
  return fs::path(".cache") / "huggingface";
}

// Token for authenticated Hub requests: $HF_TOKEN, then $HUGGING_FACE_HUB_TOKEN,
// then the token file huggingface_hub writes at login (~/.cache/huggingface/token).
std::string ResolveHfToken() {
  if (!GetEnv("HF_TOKEN").empty()) return GetEnv("HF_TOKEN");
  if (!GetEnv("HUGGING_FACE_HUB_TOKEN").empty()) return GetEnv("HUGGING_FACE_HUB_TOKEN");
  std::ifstream in(HfHomeDir() / "token");
  if (!in) return {};
  std::string tok;
  std::getline(in, tok);
  tok.erase(std::remove_if(tok.begin(), tok.end(),
                           [](unsigned char c) { return std::isspace(c) != 0; }),
            tok.end());
  return tok;
}

// Repo folder name in the HF cache: "lj1995/VoiceConversionWebUI" ->
// "models--lj1995--VoiceConversionWebUI" (slashes become "--", case preserved).
std::string HfRepoCacheName(const char* repo_id) {
  std::string name = "models--";
  for (const char* p = repo_id; *p; ++p) {
    if (*p == '/') {
      name += "--";
    } else {
      name += *p;
    }
  }
  return name;
}

// Snapshot path for `rel_path` at the pinned revision in a hub cache root,
// following the documented layout. Caller decides existence/size checks.
fs::path HfSnapshotPath(const fs::path& hub_root, const char* rel_path) {
  return hub_root / HfRepoCacheName(kHfRepoId) / "snapshots" / kHfRevision / rel_path;
}

// --- SHA-256 (FIPS 180-4), compact self-contained implementation; the project's
// dependency policy avoids pulling a crypto library for one hash function. ---

struct Sha256 {
  uint32_t state[8];
  uint64_t bitlen = 0;
  uint8_t data[64] = {};
  uint32_t datalen = 0;

  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void Transform() {
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t m[64] = {};
    for (int i = 0, j = 0; i < 16; ++i, j += 4) {
      m[i] = (static_cast<uint32_t>(data[j]) << 24) | (static_cast<uint32_t>(data[j + 1]) << 16) |
             (static_cast<uint32_t>(data[j + 2]) << 8) | static_cast<uint32_t>(data[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
      const uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
      m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + s1 + ch + k[i] + m[i];
      const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }

  void Init() {
    datalen = 0;
    bitlen = 0;
    state[0] = 0x6a09e667; state[1] = 0xbb67ae85; state[2] = 0x3c6ef372; state[3] = 0xa54ff53a;
    state[4] = 0x510e527f; state[5] = 0x9b05688c; state[6] = 0x1f83d9ab; state[7] = 0x5be0cd19;
  }

  void Update(const uint8_t* buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      data[datalen] = buf[i];
      ++datalen;
      if (datalen == 64) {
        Transform();
        bitlen += 512;
        datalen = 0;
      }
    }
  }

  void Final(uint8_t hash[32]) {
    uint32_t i = datalen;
    if (datalen < 56) {
      data[i++] = 0x80;
      while (i < 56) data[i++] = 0x00;
    } else {
      data[i++] = 0x80;
      while (i < 64) data[i++] = 0x00;
      Transform();
      std::memset(data, 0, 56);
    }
    bitlen += static_cast<uint64_t>(datalen) * 8;
    data[63] = static_cast<uint8_t>(bitlen);
    data[62] = static_cast<uint8_t>(bitlen >> 8);
    data[61] = static_cast<uint8_t>(bitlen >> 16);
    data[60] = static_cast<uint8_t>(bitlen >> 24);
    data[59] = static_cast<uint8_t>(bitlen >> 32);
    data[58] = static_cast<uint8_t>(bitlen >> 40);
    data[57] = static_cast<uint8_t>(bitlen >> 48);
    data[56] = static_cast<uint8_t>(bitlen >> 56);
    Transform();
    for (int j = 0; j < 4; ++j) {
      for (int s = 0; s < 8; ++s) {
        hash[j + (s * 4)] = static_cast<uint8_t>((state[s] >> (24 - j * 8)) & 0x000000ff);
      }
    }
  }
};

// Lowercase hex SHA-256 of a file, or empty string on any IO error.
std::string Sha256FileHex(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return {};
  Sha256 ctx;
  ctx.Init();
  std::array<char, 1 << 16> buf{};
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) ctx.Update(reinterpret_cast<const uint8_t*>(buf.data()),
                            static_cast<size_t>(got));
  }
  uint8_t digest[32] = {};
  ctx.Final(digest);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (uint8_t b : digest) {
    out += kHex[b >> 4];
    out += kHex[b & 0x0f];
  }
  return out;
}

bool FileMatchesSha256(const fs::path& p, const char* expected_hex) {
  if (!expected_hex || expected_hex[0] == '\0') return false;
  return Sha256FileHex(p) == expected_hex;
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

  // Authenticate when a token is available (env or ~/.cache/huggingface/token).
  const std::string token = ResolveHfToken();
  std::wstring auth_header;
  if (!token.empty()) {
    auth_header = L"Authorization: Bearer " + std::wstring(token.begin(), token.end());
    WinHttpAddRequestHeaders(hRequest, auth_header.c_str(), static_cast<DWORD>(-1),
                             WINHTTP_ADDREQ_FLAG_ADD);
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
      if (status == 401 || status == 403) {
        *err = "HTTP " + std::to_string(status) + " downloading " + url +
               " (authentication required or token lacks access; set HF_TOKEN or run `huggingface-cli login`)";
      } else {
        *err = "HTTP error " + std::to_string(status) + " downloading " + url;
      }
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
// POSIX download without shelling out through a string command (the previous
// implementation built a quoted `curl ...` command for std::system, which breaks on
// paths/URLs containing quotes and leaks the token into the process list if added).
// Strategy: fork+execvp curl with an argv array, passing the token through the
// child's environment (RVC_HF_AUTH) instead of argv, and letting curl follow the
// Hub redirect to the CDN. curl is a documented runtime dependency on POSIX only;
// Windows uses WinHTTP above and never reaches this code.
bool DownloadUrlCurl(const std::string& url, const fs::path& dest_part, std::string* err) {
  const std::string token = ResolveHfToken();
  const pid_t pid = fork();
  if (pid < 0) {
    if (err) *err = "fork failed for curl download";
    return false;
  }
  if (pid == 0) {
    // Child: pass the token via environment so it never appears in argv. When no
    // token is available, omit the header entirely rather than sending a literal
    // placeholder (public repos download fine anonymously).
    const std::string dest = dest_part.string();
    if (!token.empty()) {
      setenv("RVC_HF_AUTH", token.c_str(), 1);
      const char* argv[] = {"curl", "-fSL", "--progress-bar", "-o", dest.c_str(),
                            "-H", "Authorization: Bearer ${RVC_HF_AUTH}", url.c_str(), nullptr};
      execvp("curl", const_cast<char* const*>(argv));
    } else {
      const char* argv[] = {"curl", "-fSL", "--progress-bar", "-o", dest.c_str(), url.c_str(),
                            nullptr};
      execvp("curl", const_cast<char* const*>(argv));
    }
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    if (err) *err = "waitpid failed for curl download";
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    if (err) {
      *err = "curl download failed (exit " +
             std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) + ") for " + url;
    }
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

std::string DefaultHfHubCacheDir() {
  const std::string hub = GetEnv("HF_HUB_CACHE");
  if (!hub.empty()) return hub;
  return (HfHomeDir() / "hub").string();
}

// Writes the verified blob into the standard HF cache layout so Python tools
// (huggingface_hub) and rvc share the same cache:
//   <root>/models--<org>--<repo>/blobs/<sha256>            (content, atomic rename)
//   <root>/models--<org>--<repo>/snapshots/<commit>/<rel> (view path we return)
//   <root>/models--<org>--<repo>/refs/main                (branch head, informational)
// On Windows without symlink privilege HF itself falls back to copies in
// snapshots/; we do the same (copy is fine, blobs/ stays the source of truth).
bool StoreInHfCache(const fs::path& hub_root, const BaseModelSpec& spec,
                    const fs::path& part_path, std::string* err) {
  std::error_code ec;
  const fs::path repo_dir = hub_root / HfRepoCacheName(kHfRepoId);
  const fs::path blobs_dir = repo_dir / "blobs";
  const fs::path blob_path = blobs_dir / spec.sha256;
  fs::create_directories(blobs_dir, ec);

  if (fs::exists(blob_path, ec) && FileMatchesSha256(blob_path, spec.sha256)) {
    fs::remove(part_path, ec);  // already cached (possibly by Python); drop our copy
  } else {
    fs::rename(part_path, blob_path, ec);
    if (ec) {
      // Cross-filesystem or locked blob: fall back to a copy, then verify.
      fs::copy_file(part_path, blob_path, fs::copy_options::overwrite_existing, ec);
      if (ec || !FileMatchesSha256(blob_path, spec.sha256)) {
        if (err) *err = "failed to stage downloaded blob for " + std::string(spec.rel_path);
        return false;
      }
      fs::remove(part_path, ec);
    }
  }

  // Snapshot view.
  const fs::path snapshot_dir = repo_dir / "snapshots" / kHfRevision;
  const fs::path snapshot_path = snapshot_dir / spec.rel_path;
  fs::create_directories(snapshot_path.parent_path(), ec);
  if (fs::exists(snapshot_path, ec)) fs::remove(snapshot_path, ec);
#if defined(_WIN32)
  // Degraded mode (no symlink privilege assumed): materialize a copy, like HF does.
  fs::copy_file(blob_path, snapshot_path, fs::copy_options::overwrite_existing, ec);
  if (ec) {
    if (err) *err = "failed to materialize HF snapshot for " + std::string(spec.rel_path);
    return false;
  }
#else
  fs::create_symlink(fs::relative(blob_path, snapshot_path.parent_path(), ec), snapshot_path, ec);
  if (ec) {
    fs::copy_file(blob_path, snapshot_path, fs::copy_options::overwrite_existing, ec);
    if (ec) {
      if (err) *err = "failed to link HF snapshot for " + std::string(spec.rel_path);
      return false;
    }
  }
#endif

  // refs/main: informational branch head (HF writes the resolved commit there).
  const fs::path refs_dir = repo_dir / "refs";
  fs::create_directories(refs_dir, ec);
  if (!ec) {
    std::ofstream ref(refs_dir / "main", std::ios::trunc);
    if (ref) ref << kHfRevision;
  }
  return true;
}

bool EnsureBaseModel(BaseModelKind kind, const std::string& cache_dir, bool allow_download,
                     std::string* out_path, std::string* err) {
  if (!out_path) return false;
  const BaseModelSpec spec = SpecFor(kind);
  if (spec.rel_path[0] == '\0') {
    if (err) *err = "unknown base model kind";
    return false;
  }

  // 1. Explicit local ./assets/<rel_path> (repo checkout convenience).
  const fs::path local_asset = fs::path("assets") / spec.rel_path;
  if (FileMatchesSize(local_asset, spec.expected_size)) {
    *out_path = local_asset.string();
    return true;
  }

  // 2. Standard HF hub cache at the pinned revision (shared with Python tools).
  const fs::path hf_root = fs::path(DefaultHfHubCacheDir());
  const fs::path hf_snapshot = HfSnapshotPath(hf_root, spec.rel_path);
  if (FileMatchesSize(hf_snapshot, spec.expected_size)) {
    *out_path = hf_snapshot.string();
    return true;
  }

  // 3. rvc's own download cache (legacy location, kept for existing installs).
  const fs::path base_dir = cache_dir.empty() ? fs::path(DefaultModelCacheDir()) : fs::path(cache_dir);
  const fs::path legacy_target = base_dir / spec.rel_path;
  if (FileMatchesSize(legacy_target, spec.expected_size)) {
    *out_path = legacy_target.string();
    return true;
  }

  if (!allow_download) {
    if (err) {
      *err = "missing base model " + std::string(spec.rel_path) +
             " (pass explicit path or enable auto-download; looked in assets/, " +
             hf_snapshot.string() + ", " + legacy_target.string() + ")";
    }
    return false;
  }

  // 4. Download at the pinned revision, verify SHA-256, and store in the HF layout.
  std::error_code ec;
  const fs::path part = (hf_root / ".rvc-download").string() + ".part";
  fs::create_directories(part.parent_path(), ec);
  const std::string url = std::string(kHfBaseUrl) + kHfRevision + "/" + spec.rel_path;

  std::fprintf(stderr, "[info] downloading %s from HuggingFace (%s@%s) -> %s\n", spec.rel_path,
               kHfRepoId, kHfRevision, hf_snapshot.string().c_str());

#if defined(_WIN32)
  const bool ok = DownloadUrlWinHttp(url, part, spec.expected_size, err);
#else
  const bool ok = DownloadUrlCurl(url, part, err);
#endif
  if (!ok) {
    fs::remove(part, ec);
    return false;
  }

  if (!FileMatchesSha256(part, spec.sha256)) {
    if (err) {
      *err = "downloaded file SHA-256 mismatch for " + std::string(spec.rel_path) +
             " (expected " + spec.sha256 + ", got " + Sha256FileHex(part) + ")";
    }
    fs::remove(part, ec);
    return false;
  }

  if (!StoreInHfCache(hf_root, spec, part, err)) {
    fs::remove(part, ec);
    return false;
  }

  *out_path = hf_snapshot.string();
  return true;
}

}  // namespace rvc::io
