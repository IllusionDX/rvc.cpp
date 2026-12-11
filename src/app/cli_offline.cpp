#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/log.h"
#include "pipeline/offline_pipeline.h"
#include "rvc.h"

namespace {

void PrintBackends() {
  const rvc_backend_kind_t kinds[] = {RVC_BACKEND_AUTO,   RVC_BACKEND_CUDA,    RVC_BACKEND_VULKAN,
                                      RVC_BACKEND_CPU_AVX2, RVC_BACKEND_CPU_NEON, RVC_BACKEND_CPU_REF};
  const char* labels[] = {"auto", "cuda", "vulkan", "cpu_avx2", "cpu_neon", "cpu_ref"};
  for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); ++i) {
    char err[1024] = {};
    const int32_t ok = rvc_backend_available(kinds[i], err, sizeof(err));
    if (ok) {
      std::printf("backend %-9s available%s%s\n", labels[i], err[0] ? " -> " : "", err);
    } else {
      std::printf("backend %-9s unavailable: %s\n", labels[i], err);
    }
  }
}

void Usage() {
  std::fprintf(stderr,
               "rvc-cli - offline native RVC v2 conversion\n"
               "usage: rvc-cli --input in.{wav,mp3,flac} --output out.wav [options]\n"
               "options:\n"
               "  --model <path>       RVC generator checkpoint (.pth)\n"
               "  --hubert <path>      HuBERT/ContentVec checkpoint (auto-downloaded if omitted)\n"
               "  --rmvpe <path>       RMVPE pitch checkpoint (auto-downloaded if omitted; alias of --pitch-model)\n"
               "  --f0-method <name>   rmvpe|swiftf0|fcpe|crepe-tiny|crepe-full (default rmvpe)\n"
               "  --pitch-model <path> pitch estimator checkpoint for --f0-method\n"
               "  --cache-dir <dir>    directory for auto-downloaded base models\n"
               "  --no-download        disable automatic HuggingFace base model download\n"
               "  --index <path>       optional FAISS retrieval index (.index)\n"
               "  --index-rate <f>     FAISS blend weight 0..1 (default 0.0)\n"
               "  --protect <f>        voiceless consonant protect 0..0.5 (default 0.33)\n"
               "  --rms-mix <f>        RMS envelope mix 0..1 (default 0.25)\n"
               "  --filter-radius <n>  F0 median filter radius (default 3, 0 = off)\n"
               "  --pitch <f>          pitch shift in semitones (default 0)\n"
               "  --sr <n>             model sample rate: 32000, 40000, 48000 (default 40000)\n"
               "  --out-sr <n>         optional output WAV sample rate (default = model sr)\n"
               "  --rvc-version <1|2>  RVC architecture version (default 2)\n"
               "  --speaker <n>        speaker id (default 0)\n"
               "  --backend <name>     auto|ref|avx2|neon|vulkan|cuda (default auto)\n"
               "                       an explicitly requested backend is an error, never a fallback\n"
               "  --list-backends      print each backend and whether it is usable here\n"
               "  --threads <n>        CPU thread count (default 0 = auto)\n"
               "  --seed <n>           PRNG seed (default 42)\n"
               "  --noise-scale <f>    latent noise scale (default 0.66666)\n"
               "  --no-f0              disable F0 guidance\n"
               "  --resample-only      skip models, only resample\n"
               "  --version            print library version\n"
               "  --help\n");
}

}  // namespace

int main(int argc, char** argv) {
  rvc::OfflineOptions opts;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        RVC_ERROR("missing value for %s", name);
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg == "--input") {
      opts.input_path = value("--input");
    } else if (arg == "--output") {
      opts.output_path = value("--output");
    } else if (arg == "--model") {
      opts.models.generator = value("--model");
    } else if (arg == "--hubert") {
      opts.models.content_encoder = value("--hubert");
    } else if (arg == "--rmvpe") {
      opts.models.pitch_estimator = value("--rmvpe");
    } else if (arg == "--f0-method") {
      const std::string m = value("--f0-method");
      if (m == "rmvpe") opts.f0_method = RVC_F0_RMVPE;
      else if (m == "swiftf0" || m == "swift") opts.f0_method = RVC_F0_SWIFTF0;
      else if (m == "fcpe") opts.f0_method = RVC_F0_FCPE;
      else if (m == "crepe-tiny") opts.f0_method = RVC_F0_CREPE_TINY;
      else if (m == "crepe-full") opts.f0_method = RVC_F0_CREPE_FULL;
      else {
        RVC_ERROR("unknown f0 method: %s", m.c_str());
        return 2;
      }
    } else if (arg == "--pitch-model") {
      opts.models.pitch_estimator = value("--pitch-model");
    } else if (arg == "--cache-dir") {
      opts.cache_dir = value("--cache-dir");
    } else if (arg == "--no-download") {
      opts.auto_download = false;
    } else if (arg == "--index") {
      opts.models.feature_index = value("--index");
    } else if (arg == "--index-rate") {
      opts.index_rate = std::strtof(value("--index-rate").c_str(), nullptr);
    } else if (arg == "--protect") {
      opts.protect = std::strtof(value("--protect").c_str(), nullptr);
    } else if (arg == "--rms-mix") {
      opts.rms_mix_rate = std::strtof(value("--rms-mix").c_str(), nullptr);
    } else if (arg == "--filter-radius") {
      opts.filter_radius = std::strtof(value("--filter-radius").c_str(), nullptr);
    } else if (arg == "--pitch") {
      opts.pitch_shift = std::strtof(value("--pitch").c_str(), nullptr);
    } else if (arg == "--sr") {
      opts.output_sample_rate = std::atoi(value("--sr").c_str());
    } else if (arg == "--out-sr") {
      opts.final_sample_rate = std::atoi(value("--out-sr").c_str());
    } else if (arg == "--rvc-version") {
      opts.version = std::atoi(value("--rvc-version").c_str());
    } else if (arg == "--speaker") {
      opts.speaker_id = std::atoi(value("--speaker").c_str());
    } else if (arg == "--backend") {
      const std::string b = value("--backend");
      if (b == "auto") opts.backend = RVC_BACKEND_AUTO;
      else if (b == "ref") opts.backend = RVC_BACKEND_CPU_REF;
      else if (b == "avx2") opts.backend = RVC_BACKEND_CPU_AVX2;
      else if (b == "neon") opts.backend = RVC_BACKEND_CPU_NEON;
      else if (b == "vulkan") opts.backend = RVC_BACKEND_VULKAN;
      else if (b == "cuda") opts.backend = RVC_BACKEND_CUDA;
      else {
        RVC_ERROR("unknown backend: %s", b.c_str());
        return 2;
      }
    } else if (arg == "--threads") {
      opts.num_threads = std::atoi(value("--threads").c_str());
    } else if (arg == "--seed") {
      opts.rng_seed = std::strtoull(value("--seed").c_str(), nullptr, 10);
    } else if (arg == "--noise-scale") {
      opts.noise_scale = std::strtof(value("--noise-scale").c_str(), nullptr);
    } else if (arg == "--no-f0") {
      opts.use_f0 = false;
    } else if (arg == "--resample-only") {
      opts.resample_only = true;
    } else if (arg == "--version" || arg == "-v") {
      std::printf("rvc %s\n", rvc_version_string());
      return 0;
    } else if (arg == "--list-backends") {
      PrintBackends();
      return 0;
    } else if (arg == "--help" || arg == "-h") {
      Usage();
      return 0;
    } else {
      RVC_WARN("unknown argument: %s", arg.c_str());
      Usage();
      return 2;
    }
  }

  if (opts.input_path.empty() || opts.output_path.empty()) {
    Usage();
    return 2;
  }
  return rvc::RunOffline(opts);
}
