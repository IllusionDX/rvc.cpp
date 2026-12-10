# Contributing to rvc.cpp

Thanks for your interest in contributing. This project is a native C/C++ implementation of RVC v2 designed around a clean two-layer architecture (`rvc_rt` + `rvc_io` + `rvc_core`) with no Python, PyTorch/libtorch, ONNX Runtime, ggml, or ncnn dependencies.

## Core Design Principles

1. **Two-layer separation**
   - `src/rt/` (`rvc_rt`): model-agnostic tensor runtime, strided views, compute graph (DAG), activation arena, and compute backends. Must never depend on RVC/audio logic.
   - `src/io/` (`rvc_io`): direct PyTorch `.pth`/`.pt`/`.bin` loading (ZIP + minimal Pickle VM) without external converters.
   - `src/models/`, `src/dsp/`, `src/core/`, `src/pipeline/` (`rvc_core`): RVC architectures, DSP, FAISS retrieval, offline/streaming engines, and C API.
2. **Backend parity gate**
   - `cpu_ref` (`src/rt/backends/cpu_ref/`) is the scalar FP32 numerical reference.
   - Any new backend (`cpu_avx2`, Vulkan, DirectML, Metal, CUDA) must pass numerical tolerance tests against `cpu_ref` before being enabled.
3. **Training-ready design (without implementing training yet)**
   - Keep `Param`, `Activation`, and `Grad` roles separated.
   - Express models using differentiable primitive ops in the logical graph. Do not bake destructive inference-only fusions into the model definition that would prevent building a backward graph or saving checkpoints later.
4. **C API (`include/rvc.h`)**
   - Keep the public header valid C11 (`extern "C"`, opaque handles, error codes; no C++ exceptions crossing the boundary).
   - While the project is in `0.x`, the API is still evolving and breaking changes are acceptable when they improve clarity or ergonomics. ABI stability is targeted for `1.0.0`.
5. **Dependencies**
   - Do not add Python, libtorch, ONNX Runtime, ggml, or ncnn.
   - `third_party/faiss` (retrieval) and `third_party/miniaudio` (real-time audio I/O) are the only vendored runtime submodules.

## Building & Testing

```bash
git submodule update --init --recursive
# On Windows (when building with FAISS):
python tools/fetch_openblas.py

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

To build without FAISS:

```bash
cmake -S . -B build -G Ninja -DRVC_WITH_FAISS=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

## Pull Request Checklist

- Code builds cleanly in C11 / C++17 without new compiler warnings.
- Existing tests pass (`ctest --test-dir build --output-on-failure`).
- New operators include unit tests in `tests/test_rt_ops.cpp` (including non-contiguous/strided view inputs where applicable).
- Backend changes include parity checks against `cpu_ref`.
- Do not commit model weights (`assets/`), build directories (`build*/`), or downloaded binaries (`third_party/openblas/`).
