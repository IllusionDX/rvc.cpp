#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/log.h"
#include "pipeline/offline_pipeline.h"
#include "rvc.h"

namespace {

void Usage() {
  std::fprintf(stderr,
               "rvc_cli - offline RVC v2 conversion\n"
               "usage: rvc_cli --input in.wav --output out.wav [options]\n"
               "options:\n"
               "  --model <path>     generator model\n"
               "  --index <path>     retrieval index\n"
               "  --pitch <n>        pitch shift in semitones (default 0)\n"
               "  --sr <n>           output sample rate (default 40000)\n"
               "  --resample-only    skip models, only resample\n"
               "  --version          print library version\n"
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
    } else if (arg == "--index") {
      opts.models.feature_index = value("--index");
    } else if (arg == "--pitch") {
      opts.pitch_shift = std::atoi(value("--pitch").c_str());
    } else if (arg == "--sr") {
      opts.output_sample_rate = std::atoi(value("--sr").c_str());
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
