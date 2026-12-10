#include "pipeline/offline_pipeline.h"

#include "core/log.h"
#include "core/resampler.h"
#include "core/wav.h"

namespace rvc {

int RunOffline(const OfflineOptions& opts) {
  Audio input;
  if (!LoadWav(opts.input_path, &input)) return 1;

  const double seconds =
      input.sample_rate > 0 ? static_cast<double>(input.samples.size()) / input.sample_rate : 0.0;
  RVC_INFO("input duration: %.2f s @ %d Hz", seconds, input.sample_rate);

  const bool dsp_only = opts.resample_only || opts.models.generator.empty();
  if (!dsp_only) {
    RvcModels models;
    if (!models.Load(opts.models)) {
      RVC_WARN("model pipeline not available yet; falling back to DSP-only path");
    }
  }

  // Phase 1 will insert: resample to 16k -> content encoder -> f0 (RMVPE)
  // -> coarse pitch -> generator -> resample to output rate.
  Audio output = Resample(input, opts.output_sample_rate);

  if (!SaveWav(opts.output_path, output)) return 1;
  RVC_INFO("wrote %s (%zu frames @ %d Hz)", opts.output_path.c_str(), output.samples.size(),
           output.sample_rate);
  return 0;
}

}  // namespace rvc
