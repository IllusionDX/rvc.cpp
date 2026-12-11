#ifndef RVC_H
#define RVC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(RVC_BUILDING_DLL)
#    define RVC_API __declspec(dllexport)
#  elif defined(RVC_USING_DLL)
#    define RVC_API __declspec(dllimport)
#  else
#    define RVC_API
#  endif
#else
#  if __GNUC__ >= 4
#    define RVC_API __attribute__((visibility("default")))
#  else
#    define RVC_API
#  endif
#endif

#define RVC_API_VERSION_MAJOR 0
#define RVC_API_VERSION_MINOR 3
#define RVC_API_VERSION_PATCH 3

typedef enum rvc_status {
  RVC_OK = 0,
  RVC_ERR_INVALID_ARG = -1,
  RVC_ERR_IO = -2,
  RVC_ERR_FORMAT = -3,
  RVC_ERR_UNSUPPORTED = -4,
  RVC_ERR_OUT_OF_MEMORY = -5,
  RVC_ERR_BACKEND = -6,
  RVC_ERR_INTERNAL = -7
} rvc_status_t;

typedef enum rvc_version {
  RVC_VERSION_V1 = 1, /* 256-dim content features (HuBERT layer 9 + final_proj) */
  RVC_VERSION_V2 = 2  /* 768-dim content features (HuBERT/ContentVec layer 12) */
} rvc_version_t;

typedef enum rvc_backend_kind {
  RVC_BACKEND_AUTO = 0,
  RVC_BACKEND_CPU_REF = 1,
  RVC_BACKEND_CPU_AVX2 = 2,
  RVC_BACKEND_CPU_NEON = 3,
  RVC_BACKEND_VULKAN = 4,
  RVC_BACKEND_DIRECTML = 5,
  RVC_BACKEND_METAL = 6,
  RVC_BACKEND_CUDA = 7
} rvc_backend_kind_t;

/* Pitch estimator family. All emit F0 at 100 Hz (hop 160 @ 16 kHz), 0 = unvoiced. */
typedef enum rvc_f0_method {
  RVC_F0_RMVPE = 0,
  RVC_F0_SWIFTF0 = 1,   /* native port of the official 95.8k-param ONNX graph */
  RVC_F0_FCPE = 2,      /* conv-only CFNaiveMelPE (fcpe_c_v001) */
  RVC_F0_CREPE_TINY = 3,
  RVC_F0_CREPE_FULL = 4
} rvc_f0_method_t;

typedef struct rvc_model_config {
  rvc_version_t version;           /* RVC_VERSION_V1 or RVC_VERSION_V2 */
  int32_t sample_rate;             /* 32000, 40000, or 48000 */
  int32_t use_f0;                  /* 1 = pitch-guided (NSF), 0 = non-f0 */
  int32_t speaker_id;              /* default speaker id (usually 0) */
  rvc_backend_kind_t backend;      /* RVC_BACKEND_CPU_REF, AUTO, etc. */
  int32_t num_threads;             /* 0 = auto */
  rvc_f0_method_t f0_method;       /* pitch estimator family (RVC_F0_RMVPE default) */
  const char* hubert_path;         /* path to HuBERT/ContentVec .pth/.bin */
  const char* rmvpe_path;          /* REQUIRED-VIA pitch_path alias: kept for ABI compat */
  const char* pitch_path;          /* pitch estimator checkpoint for f0_method (.pt/.pth) */
  const char* generator_path;      /* path to RVC generator .pth */
  const char* index_path;          /* optional FAISS .index path */
} rvc_model_config_t;

typedef struct rvc_infer_params {
  float pitch_shift_semitones;     /* semitone shift applied to f0 */
  float index_rate;                /* 0.0 .. 1.0 retrieval blending weight */
  float filter_radius;             /* median filter radius for f0 (0 = off) */
  float rms_mix_rate;              /* 0.0 .. 1.0 envelope mix */
  float protect;                   /* 0.0 .. 0.5 voiceless consonant protection */
  float noise_scale;               /* latent sampling scale (0.0 = deterministic) */
  uint64_t rng_seed;               /* PRNG seed when noise_scale > 0 */
} rvc_infer_params_t;

typedef struct rvc_stream_config {
  int32_t input_sample_rate;       /* host input sample rate */
  int32_t output_sample_rate;      /* host output sample rate (0 = model sr) */
  int32_t block_ms;                /* processing block size, multiple of 20 ms */
  int32_t past_context_ms;         /* left context kept in ring buffer */
  int32_t lookahead_ms;            /* right lookahead context */
  int32_t crossfade_ms;            /* overlap-add crossfade duration */
} rvc_stream_config_t;

/* Opaque handles */
typedef struct rvc_context rvc_context_t;
typedef struct rvc_stream rvc_stream_t;

RVC_API const char* rvc_version_string(void);
RVC_API void rvc_version_numbers(int32_t* major, int32_t* minor, int32_t* patch);

RVC_API void rvc_model_config_default(rvc_model_config_t* cfg);
RVC_API void rvc_infer_params_default(rvc_infer_params_t* params);
RVC_API void rvc_stream_config_default(rvc_stream_config_t* cfg);

RVC_API const char* rvc_status_string(rvc_status_t status);
/* Detail for the last failure. Pass the context when one exists; pass NULL after a failed
 * rvc_create (which yields no context) to read the failure of the calling thread. */
RVC_API const char* rvc_last_error(const rvc_context_t* ctx);
/* Name of the compute backend actually in use (e.g. "cuda", "vulkan", "cpu_avx2"). */
RVC_API const char* rvc_active_backend_name(const rvc_context_t* ctx);
/* Checks whether a backend can be used on this machine. Writes a reason to err (may be NULL) and
 * returns 1 if usable, 0 otherwise. RVC_BACKEND_AUTO reports the backend Auto would select. */
RVC_API int32_t rvc_backend_available(rvc_backend_kind_t backend, char* err, size_t err_capacity);

/* Context lifecycle */
RVC_API rvc_status_t rvc_create(const rvc_model_config_t* cfg, rvc_context_t** out_ctx);
RVC_API void rvc_destroy(rvc_context_t* ctx);

/* Offline conversion: mono float32 [-1, 1] */
RVC_API rvc_status_t rvc_convert_buffer(
    rvc_context_t* ctx,
    const float* input_pcm,
    size_t input_frames,
    int32_t input_sample_rate,
    const rvc_infer_params_t* params,
    float** out_pcm,
    size_t* out_frames,
    int32_t* out_sample_rate);

RVC_API void rvc_free_buffer(float* buf);

/* Streaming lifecycle */
RVC_API rvc_status_t rvc_stream_create(
    rvc_context_t* ctx,
    const rvc_stream_config_t* cfg,
    rvc_stream_t** out_stream);
RVC_API void rvc_stream_destroy(rvc_stream_t* stream);
RVC_API rvc_status_t rvc_stream_push(
    rvc_stream_t* stream,
    const float* input_pcm,
    size_t input_frames,
    const rvc_infer_params_t* params);
RVC_API size_t rvc_stream_available(const rvc_stream_t* stream);
RVC_API size_t rvc_stream_pop(rvc_stream_t* stream, float* out_pcm, size_t max_frames);
RVC_API void rvc_stream_reset(rvc_stream_t* stream);

#ifdef __cplusplus
}
#endif

#endif /* RVC_H */
