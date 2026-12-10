# Vendored dependencies live in third_party/ as git submodules.
# Fetch them once with:
#   git submodule update --init --recursive

set(RVC_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

# FAISS: retrieval over content features. Requires BLAS + LAPACK; we use the
# official OpenBLAS prebuilt for Windows x64 (tools/fetch_openblas.py).
if(RVC_WITH_FAISS)
  if(NOT EXISTS "${RVC_THIRD_PARTY}/faiss/CMakeLists.txt")
    message(FATAL_ERROR
      "third_party/faiss is missing. Run: git submodule update --init --recursive")
  endif()

  set(RVC_OPENBLAS_DIR "${RVC_THIRD_PARTY}/openblas")
  if(NOT EXISTS "${RVC_OPENBLAS_DIR}/lib/libopenblas.dll.a")
    message(FATAL_ERROR
      "OpenBLAS not found in ${RVC_OPENBLAS_DIR}. Run: python tools/fetch_openblas.py")
  endif()

  # Satisfy FAISS' BLAS/LAPACK lookups with the vendored OpenBLAS.
  set(BLAS_LIBRARIES "${RVC_OPENBLAS_DIR}/lib/libopenblas.dll.a" CACHE FILEPATH "" FORCE)
  set(LAPACK_LIBRARIES "${RVC_OPENBLAS_DIR}/lib/libopenblas.dll.a" CACHE FILEPATH "" FORCE)
  set(BLAS_INCLUDE_DIRS "${RVC_OPENBLAS_DIR}/include" CACHE PATH "" FORCE)
  set(LAPACK_INCLUDE_DIRS "${RVC_OPENBLAS_DIR}/include" CACHE PATH "" FORCE)

  set(FAISS_ENABLE_GPU OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_MKL OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_METAL OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_CUVS OFF CACHE BOOL "" FORCE)
  set(FAISS_OPT_LEVEL "generic" CACHE STRING "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

  add_subdirectory("${RVC_THIRD_PARTY}/faiss" "${CMAKE_BINARY_DIR}/faiss")

  # MinGW: supply the MSVC-only macros FAISS assumes on Windows.
  if(MINGW)
    foreach(_faiss_target faiss faiss_avx2 faiss_avx512 faiss_avx512_spr)
      if(TARGET ${_faiss_target})
        target_compile_options(${_faiss_target} PRIVATE
          -include "${CMAKE_CURRENT_SOURCE_DIR}/cmake/compat/msvc_compat.h")
      endif()
    endforeach()
  endif()
endif()

# miniaudio: single-header audio I/O, used from Phase 3 (real-time).
# It is header-only, so only the include path is registered here.
if(EXISTS "${RVC_THIRD_PARTY}/miniaudio/miniaudio.h")
  set(RVC_MINIAUDIO_INCLUDE "${RVC_THIRD_PARTY}/miniaudio")
endif()
