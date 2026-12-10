#include "model/rvc_models.h"

#include "core/log.h"

namespace rvc {

bool RvcModels::Load(const ModelPaths& paths) {
  if (!paths.content_encoder.empty()) {
    RVC_INFO("content encoder: %s", paths.content_encoder.c_str());
  }
  if (!paths.pitch_estimator.empty()) {
    RVC_INFO("pitch estimator: %s", paths.pitch_estimator.c_str());
  }
  if (!paths.generator.empty()) {
    RVC_INFO("generator: %s", paths.generator.c_str());
  }
  RVC_WARN("full model graph assembly is scheduled for M3");
  ready_ = false;
  return false;
}

}  // namespace rvc
