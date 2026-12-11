# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.4] - 2026-12-11

### Added
- **Full GPU opcode coverage on Vulkan and CUDA**: `SiLU`, `GLU`, `ReduceMax`, `ReduceMean`, `MaxPool2D`, `AvgPool2D`, `Concat`, `Pad` (constant and reflect), `Flip`, `UpsampleNearest1D`, `Softmax`, `LayerNorm`, and `GroupNorm` (3D and 4D) now run natively on both GPU backends with dedicated GLSL compute shaders and CUDA kernels. Previously these ops fell back to the CPU reference implementation with a device-host-device roundtrip each, so the SwiftF0, FCPE, and CREPE frontends (which use `Concat`/`Pad`) and the HuBERT GroupNorm ran on CPU even in GPU conversions. `Cast`, `Embedding`, and `GRU` remain on the CPU fallback by design (integer typed ops, sequential recurrence).

### Changed
- **GroupNorm and LayerNorm are linear-time on GPU**: the first GPU version recomputed the group (or row) statistics inside every output thread, costing O(numel x group_numel) reads. Both ops now use a cooperative two-pass reduction, one workgroup/block per group or row with a shared-memory tree reduction, then normalize in place. HuBERT (`GroupNorm` over [1, 512, T]) and FCPE were the main beneficiaries.
- **CUDA kernels take shape/stride metadata by value** as `RvcI4` kernel parameters instead of scratch uploads, which could alias earlier staged inputs of the same op when the scratch ring wraps.

### Fixed
- **CUDA `GLU` and `ReduceMax`/`ReduceMean` decoded the output index with input dims** instead of output dims, producing wrong coordinates along the split/reduced axis. Caught by `test_backend_parity`; the kernels now decode with output dims, matching the Vulkan shaders.

### Verification
- `test_backend_parity` passes on AVX2, Vulkan, and CUDA, including a HuBERT-shaped `GroupNorm` ([1, 512, 16000], 512 groups) at 0.00 max error against `cpu_ref`, plus `Softmax` on axes 0/1/2, reflect padding at or beyond the dim size, 3-input `Concat` on the last axis, and affine-free norms.
- Real conversions: SwiftF0 on CUDA is byte-identical to AVX2, on Vulkan within 88.7 dB SNR; RMVPE + HuBERT on Vulkan in 6.0 s at 94.2 dB SNR against the pre-fix run. Full suite 15/15.

## [0.3.3] - 2026-12-11

### Added
- **Multiple native pitch estimators** behind the shared `IPitchEstimator` interface, selectable via the C API (`rvc_f0_method_t` + `pitch_path`) and the CLI (`--f0-method`/`--pitch-model`): **SwiftF0** (native port of the official ONNX graph), **FCPE** (conv-only `CFNaiveMelPE`), and **CREPE tiny/full** (official torchcrepe weights, with torchcrepe's dithered cent table replicated; the second sigmoid in its `weighted_argmax` is a bug there and is deliberately not reproduced). RMVPE keeps its existing model behind a thin adapter. All emit F0 at 100 Hz.
- **Runtime ops** required by the new graphs: `SiLU`, `GLU`, `ReduceMax`, `ReduceMean`, `MaxPool2D` (CPU ref; AVX2/NEON where applicable).

### Changed
- **HuggingFace model hub now follows the official Hub contract** (`src/io/model_hub.{h,cpp}`): downloads use a pinned revision (`e6d0c1a1...`) instead of floating `main`, authenticate with `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / the token file when present, verify the blob SHA-256 (the `X-Linked-ETag`) instead of byte size alone, resolve from the standard HF hub cache (`HF_HUB_CACHE` / `HF_HOME/hub`) shared with Python tools, and write downloads back in the same HF layout (content-addressed blobs + snapshots + `refs/main`). The previous rvc cache directory is still read as a fallback. On POSIX the download no longer goes through a shell command string (`fork`/`execvp` with the token passed via environment).
- `core/stft` FFT uses direct trig twiddles instead of a recurrence, removing a ~1e-5 magnitude floor in empty bins after log-mel compression.

## [0.3.2] - 2026-12-10

### Added
- **Native NVIDIA CUDA GPU backend** (`src/rt/backends/gpu_cuda/`) loaded dynamically at runtime via CUDA Driver API (`nvcuda`), NVRTC (`nvrtc`), and cuBLAS (`cublas`), with zero build-time `nvcc` dependency, 1:1 VRAM activation arena, async `CUstream` execution, and full numerical parity against `cpu_ref` (`max_abs_err <= 7.63e-6`).
- **Automatic HuggingFace base model download & caching** (`src/io/model_hub.{h,cpp}`) using native WinHTTP on Windows and `curl` on POSIX, making `--hubert` and `--rmvpe` optional in `rvc-cli`, with `--cache-dir` and `--no-download` controls.
- **Additional RVC WebUI CLI options** in `rvc-cli`: `--filter-radius`, `--backend` (`auto`, `cuda`, `vulkan`, `cpu_avx2`, `cpu_neon`, `cpu_ref`), `--threads`, `--seed`, and `--out-sr`.

## [0.3.1] - 2026-12-10

### Added
- **Real-time streaming engine** (`src/pipeline/stream_engine.{h,cpp}`) wired into `rvc_stream_*` C API with 20 ms master frame alignment (16 kHz ↔ 32/40/48 kHz), sliding `past_context` + `lookahead`, stateful fractional-phase resampling, SOLA phase-aligned Hann crossfade, and lock-free SPSC `RingBuffer`.
- **RVC v2 audio quality parity DSP** (`src/dsp/audio_post.{h,cpp}`): zero-phase 5th-order 48 Hz Butterworth high-pass filter, voiceless consonant `protect` blending (default `0.33`), and `rms_mix_rate` volume envelope matching (default `0.25`), plus `--protect` and `--rms-mix` flags in `rvc-cli`.

### Performance
- **Vulkan Compute VRAM activation arena & batched command buffers** (`Backend::ExecuteGraph`, 256-byte arena alignment, plus `unary.comp`, `binary.comp`, and `batchnorm2d.comp` shaders), eliminating intermediate PCIe round-trips and per-op fence stalls.

## [0.3.0] - 2026-12-10

### Added
- **Vulkan Compute GPU backend** (`src/rt/backends/gpu_vulkan/`) with 6 GLSL 450 compute shaders (`linear`, `matmul`, `conv1d`, `conv_transpose1d`, `conv2d`, `conv_transpose2d`) compiled to SPIR-V via `glslc` and embedded via pure CMake (`cmake/EmbedSpv.cmake`).
- `DEVICE_LOCAL` VRAM weight caching, `DEVICE_LOCAL` activation staging, and `HOST_CACHED` readback buffers in `VulkanBackend`, achieving faster-than-real-time end-to-end RVC v2 conversion.
- **ARM NEON + OpenMP backend** (`src/rt/backends/cpu_neon/`) for Apple Silicon, ARM64 Linux, and Android, plus `RVC_BACKEND_CPU_NEON` and automatic host selection in `BackendKind::Auto`.
- Cross-platform **GitHub Actions CI** (`.github/workflows/ci.yml`) building and verifying `test_backend_parity` on Linux x64 (AVX2), Windows x64 (MSVC AVX2), and macOS ARM64 (Apple Silicon NEON).
- `CHANGELOG.md`.

## [0.2.0] - 2026-12-10

### Added
- **ContentVec / HuBERT** encoder graph (`src/models/hubert.{h,cpp}`) supporting both RVC v2 (12 layers, 768-dim) and RVC v1 (9 layers + `final_proj`, 256-dim).
- **RMVPE** pitch estimator (`src/models/rmvpe.{h,cpp}`) with HTK/Slaney 128-bin log-Mel spectrogram, DeepUnet, 3×3 output CNN, BiGRU, and 360-bin cent decoder.
- **SynthesizerTrn / NSF-HiFiGAN** vocoder (`src/models/synthesizer.{h,cpp}`) with VITS relative-position `TextEncoder`, reverse WaveNet `ResidualCouplingBlock`, `SourceModuleHnNSF`, and 32k/40k/48k upsampling.
- End-to-end offline conversion pipeline wired through `rvc_convert_buffer` and `rvc_cli` with FAISS retrieval blending and native MP3/FLAC/WAV decoding via `miniaudio`.
- **AVX2 + FMA + OpenMP CPU backend** (`src/rt/backends/cpu_avx2/`) with numerical parity tests against `cpu_ref` (`max_abs_err <= 7.63e-6`).

## [0.1.0] - 2026-12-10

### Added
- Two-layer native C/C++ architecture (`rvc_rt` + `rvc_io` + `rvc_core`) replacing `ncnn`.
- Tensor runtime with strided zero-copy views, DAG compute graph, lifetime-reusing activation arena, separate `Param`/`Activation`/`Grad` roles, and scalar FP32 `cpu_ref` reference backend.
- Direct PyTorch `.pth` / `.pt` / `.bin` loader (`ZipReader` + minimal `PickleVM` + `PthCheckpoint`) with optional `weight_norm` fusion (both legacy `weight_g`/`weight_v` and PyTorch 2.x `parametrizations.weight.original0`/`original1`).
- Public C11 API header (`include/rvc.h`), `VERSION`, MIT `LICENSE`, `CONTRIBUTING.md`, and `AGENTS.md`.
