#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/log.h"
#include "pipeline/offline_pipeline.h"
#include "rvc.h"

namespace {

void Usage() {
  std::fprintf(stderr,
               "rvc-cli - offline native RVC v2 conversion\n"
               "usage: rvc-cli --input in.{wav,mp3,flac} --output out.wav [options]\n"
               "options:\n"
               "  --model <path>       RVC generator checkpoint (.pth)\n"
               "  --hubert <path>      HuBERT/ContentVec checkpoint (.bin/.pth)\n"
               "  --rmvpe <path>       RMVPE pitch checkpoint (.pt)\n"
               "  --index <path>       optional FAISS retrieval index (.index)\n"
               "  --index-rate <f>     FAISS blend weight 0..1 (default 0.0)\n"
               "  --protect <f>        voiceless consonant protect 0..0.5 (default 0.33)\n"
               "  --rms-mix <f>        RMS envelope mix 0..1 (default 0.25)\n"
               "  --pitch <f>          pitch shift in semitones (default 0)\n"
               "  --sr <n>             model sample rate: 32000, 40000, 48000 (default 40000)\n"
               "  --rvc-version <1|2>  RVC architecture version (default 2)\n"
               "  --speaker <n>        speaker id (default 0)\n"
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
    } else if (arg == "--index") {
      opts.models.feature_index = value("--index");
    } else if (arg == "--index-rate") {
      opts.index_rate = std::strtof(value("--index-rate").c_str(), nullptr);
    } else if (arg == "--protect") {
      opts.protect = std::strtof(value("--protect").c_str(), nullptr);
    } else if (arg == "--rms-mix") {
      opts.rms_mix_rate = std::strtof(value("--rms-mix").c_str(), nullptr);
    } else if (arg == "--pitch") {
      opts.pitch_shift = std::strtof(value("--pitch").c_str(), nullptr);
    } else if (arg == "--sr") {
      opts.output_sample_rate = std::atoi(value("--sr").c_str());
    } else if (arg == "--rvc-version") {
      opts.version = std::atoi(value("--rvc-version").c_str());
    } else if (arg == "--speaker") {
      opts.speaker_id = std::atoi(value("--speaker").c_str());
    } else if (arg == "--noise-scale") {
      opts.noise_scale = std::strtof(value("--noise-scale").c_str(), nullptr);
    } else if (arg == "--no-f0") {
      opts.use_f0 = false;
    } else if (arg == "--resample-only") {
      opts.resample_only = true;
    } else if (arg == "--version" || arg == "-v") {
      std::printf("rvc %s\n", rvc_version_string());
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
