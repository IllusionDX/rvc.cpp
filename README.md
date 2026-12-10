# rvc.cpp — Native RVC v2 in C/C++

A cross-platform, native C/C++ implementation of Retrieval-based Voice Conversion (**RVC v2**) with a stable **C11 API** (`include/rvc.h`) and **direct `.pth` checkpoint loading** — no Python, PyTorch/libtorch, ONNX Runtime, ggml, or ncnn at runtime.

## Architecture

Two-layer design inspired by `llama.cpp`:

- **Layer 1 (`rvc_rt`)** — Model-agnostic tensor runtime, strided views, static compute graph (DAG), lifetime-reusing activation arena, and pluggable compute backends behind a common interface:
  - `cpu_ref` (scalar FP32 reference — ground truth for numerical parity)
  - `cpu_avx2` (x86_64 AVX2 + FMA + OpenMP multi-threading, verified against `cpu_ref`)
  - `cpu_neon` (ARM64 / ARMv7 NEON + OpenMP multi-threading for Apple Silicon, ARM64 Linux, Android)
  - `vulkan` (cross-platform Vulkan Compute GPU backend with embedded SPIR-V shaders, verified against `cpu_ref`)
  - `cuda` (native NVIDIA CUDA backend via dynamic Driver API + NVRTC + cuBLAS, verified against `cpu_ref`)
  - Additional GPU backends: DirectML, Metal (planned; gated on numerical parity against `cpu_ref`)
  - Structured with separate `Param`, `Activation`, and `Grad` roles and differentiable primitive ops to support future training without rewriting the model layer.
- **Layer 1.5 (`rvc_io`)** — Native PyTorch `.pth` / `.pt` / `.bin` loader:
  - Minimal ZIP reader (`STORE`, `DEFLATE` RFC 1951, ZIP64)
  - Minimal Pickle VM (protocols 2–4 subset emitted by `torch.save`)
  - Storage mapping by offset, dtype (`F32`, `F16`, `BF16`, `I32`, `I64`, `U8`), and stride
  - Optional inference-time `weight_norm` fusion (both legacy `weight_g`/`weight_v` and PyTorch 2.x `parametrizations.weight.original0`/`original1`)
- **Layer 2 (`rvc_core`)** — DSP (WAV, resampler, STFT, F0/NSF, ring buffers, crossfade), FAISS feature retrieval, RVC v2 model definitions (ContentVec/HuBERT, RMVPE, SynthesizerTrn / NSF-HiFiGAN), offline & streaming pipelines, and the public C API.

```text
mic / wav
   |
   v
[ resample 16 kHz ] -> [ ContentVec / HuBERT ] -> [ FAISS retrieval ] -> features
                             |                           ^
                             v                           |
                        [ RMVPE f0 ] --------------> [ .index ]
                             |
                             v
                   [ coarse pitch + NSF ]
                             |
                             v
               [ SynthesizerTrnMs768NSFsid ]
                (enc_p + flow + NSF-HiFiGAN)
                             |
                             v
                   [ crossfade / resample ] -> speaker / wav
```

## Status & Milestones

| Milestone | Scope | State |
| :--- | :--- | :--- |
| **M0** | CMake setup, C11 public API (`include/rvc.h`), `VERSION`, MIT `LICENSE` | Done |
| **M1** | `rvc_rt` tensor/view/graph/arena runtime + `cpu_ref` scalar backend | Done |
| **M2** | `rvc_io` native `.pth` loader (ZIP + Pickle VM + `weight_norm` fusion) | Done |
| **M3** | Model graphs (HuBERT/ContentVec, RMVPE, SynthesizerTrn / NSF-HiFiGAN) | Done |
| **M4** | FAISS retrieval integration into offline pipeline | Done |
| **M5** | End-to-end offline conversion (`rvc_convert_buffer`, `rvc_cli`, MP3/WAV/FLAC) | Done |
| **M6** | Streaming engine (ring buffers, lookahead, SOLA crossfade, 16k ↔ 32/40/48k alignment) | Done |
| **M7** | Accelerated backends (`cpu_avx2`, `cpu_neon`, `vulkan`, `cuda` Done; Metal / DirectML Pending) | In progress |

## Layout

```text
include/rvc.h        Public C11 API
src/rt/              Layer 1: tensors, strided views, graph, arena, backends
src/io/              Layer 1.5: native ZIP + Pickle VM + .pth checkpoint loader
src/core/            WAV I/O, resampler, STFT, ring buffer
src/dsp/             F0 quantization, NSF excitation, crossfade
src/model/           RVC models and FAISS retrieval wrapper
src/pipeline/        Offline & streaming engines, C API implementation
src/app/             Command-line interface (rvc_cli)
tests/               Unit tests (ops, .pth loader, DSP, FAISS retrieval)
third_party/         Git submodules (faiss, miniaudio)
```

## Dependencies

Vendored as git submodules:

```bash
git submodule update --init --recursive
```

- **faiss** — k-NN retrieval over content embeddings (optional: `-DRVC_WITH_FAISS=OFF`).
- **miniaudio** — single-header cross-platform audio I/O (used for real-time streaming).

On Windows, FAISS uses the official OpenBLAS prebuilt, fetched and hash-verified via:

```bash
python tools/fetch_openblas.py
```

On Linux/macOS, the system BLAS/LAPACK is used.

## Build & Test

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Useful CMake options:
- `-DRVC_WITH_FAISS=OFF` — build without FAISS retrieval.
- `-DRVC_BUILD_TESTS=OFF` — skip unit tests.

## CLI

```bash
rvc-cli --version
# Base models (HuBERT + RMVPE) are auto-downloaded from HuggingFace on first run if omitted:
rvc-cli --input in.mp3 --output out.wav --model model.pth --index model.index --index-rate 0.5 --sr 32000
```

## Licensing

This repository is licensed under the **MIT License** (see [LICENSE](LICENSE)).
Pretrained RVC, ContentVec/HuBERT, and RMVPE weights are not distributed in this repository and carry their own licenses.
