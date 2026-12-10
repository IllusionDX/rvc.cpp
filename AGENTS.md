# AGENTS.md

Instructions for AI coding agents working in this repository.

## Project Overview

`rvc.cpp` is a native, cross-platform C/C++ implementation of **RVC v2** with a C11 public API (`include/rvc.h`) and direct `.pth` checkpoint loading.

## Non-Negotiable Constraints

- **Forbidden dependencies:** Never introduce Python, PyTorch/libtorch, ONNX Runtime, ggml, or ncnn into the build or runtime.
- **Kept dependencies:** Keep `third_party/faiss` (feature retrieval, optional via `-DRVC_WITH_FAISS=OFF`) and `third_party/miniaudio` (audio I/O).
- **Two-layer boundary:**
  - `src/rt/` (`rvc_rt`) is strictly model-agnostic (tensors, strided views, DAG compute graph, arena allocator, backend interface). Never include audio, DSP, or RVC headers from `src/rt/`.
  - `src/io/` (`rvc_io`) handles direct `.pth`/`.pt`/`.bin` loading (ZIP + minimal Pickle VM + storage/stride mapping + optional `weight_norm` fusion).
  - `src/models/`, `src/core/`, `src/dsp/`, `src/pipeline/` (`rvc_core`) implement RVC models, DSP, FAISS retrieval, offline/streaming pipelines, and the C API.
- **Backend parity rule:** `src/rt/backends/cpu_ref/` is the FP32 scalar reference. Never merge or enable a new backend (AVX2, Vulkan, DirectML, Metal, CUDA) without passing numerical tolerance tests against `cpu_ref`.
- **Future training compatibility:** Keep `TensorRole::Param`, `Activation`, and `Grad` separate. Keep logical model graphs built from differentiable primitive ops; any inference fusion (e.g., `weight_norm` folding) must remain optional/non-destructive to the model definition.
- **C API (`include/rvc.h`):** Must compile as C11 (`extern "C"`, opaque handles, `rvc_status_t` errors, no C++ exceptions escaping). Pre-1.0 (`0.x`) API iteration is fine as long as callers and tests are updated together.

## Build & Test Commands

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows with MinGW/GCC (if Clang is also on PATH), pass matching compilers:

```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
```

## Key Files

- `VERSION` — single source of truth for project version (read by `CMakeLists.txt`).
- `include/rvc.h` — public C11 API.
- `src/rt/` — tensor runtime, graph, activation arena, and backends.
- `src/io/` — ZIP reader, Pickle VM, and `.pth` loader.
- `tests/test_rt_ops.cpp` — operator and strided-view unit tests.
- `tests/test_pth_loader.cpp` — checkpoint loading and `weight_norm` fusion tests.

## Repo Hygiene

- Never commit files under `assets/`, `build*/`, or `third_party/openblas/`.
- Keep `README.md` milestone status accurate when completing milestones.
