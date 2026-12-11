cmake_minimum_required(VERSION 3.20)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" RVC_VERSION_RAW)
string(STRIP "${RVC_VERSION_RAW}" RVC_VERSION_STRING)
project(rvc VERSION ${RVC_VERSION_STRING} LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RVC_WITH_FAISS "Build FAISS-backed retrieval" ON)
option(RVC_WITH_VULKAN "Build Vulkan Compute backend when Vulkan SDK + glslc are available" ON)
option(RVC_BUILD_TESTS "Build unit tests" ON)
option(RVC_INSTALL "Generate install targets" ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/Dependencies.cmake)

# Layer 1: Tensor, compute graph, memory arena, and pluggable backends (model-agnostic).
add_library(rvc_rt
  src/rt/tensor.cpp
  src/rt/allocator.cpp
  src/rt/graph.cpp
  src/rt/backend.cpp
  src/rt/backends/cpu_ref/cpu_ref_backend.cpp
  src/rt/backends/cpu_avx2/cpu_avx2_backend.cpp
  src/rt/backends/cpu_neon/cpu_neon_backend.cpp
  src/rt/backends/gpu_cuda/cuda_backend.cpp
)
target_include_directories(rvc_rt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
if(UNIX AND NOT APPLE)
  target_link_libraries(rvc_rt PUBLIC ${CMAKE_DL_LIBS})
endif()

set(RVC_OPENMP_ENABLED FALSE)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rvc_rt PUBLIC OpenMP::OpenMP_CXX)
  set(RVC_OPENMP_ENABLED TRUE)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  if(MSVC)
    set_source_files_properties(src/rt/backends/cpu_avx2/cpu_avx2_backend.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/rt/backends/cpu_avx2/cpu_avx2_backend.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

set(RVC_VULKAN_ENABLED FALSE)
if(RVC_WITH_VULKAN)
  find_package(Vulkan QUIET)
  find_program(RVC_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
  if(Vulkan_FOUND AND RVC_GLSLC)
    message(STATUS "rvc: Vulkan SDK + glslc found, enabling Vulkan Compute backend")
    set(RVC_VULKAN_ENABLED TRUE)
    set(RVC_VK_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/rt/backends/gpu_vulkan/shaders")
    set(RVC_VK_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/vk_shaders")
    file(MAKE_DIRECTORY "${RVC_VK_GEN_DIR}")

    set(RVC_VK_SHADERS
      "linear:kLinearSpv"
      "matmul:kMatmulSpv"
      "conv1d:kConv1dSpv"
      "conv_transpose1d:kConvTranspose1dSpv"
      "conv2d:kConv2dSpv"
      "conv_transpose2d:kConvTranspose2dSpv"
      "unary:kUnarySpv"
      "binary:kBinarySpv"
      "batchnorm2d:kBatchNorm2dSpv"
      "glu:kGluSpv"
      "reduce:kReduceSpv"
      "maxpool2d:kMaxpool2dSpv"
      "concat:kConcatSpv"
      "pad:kPadSpv"
      "flip:kFlipSpv"
      "upsample1d:kUpsample1dSpv"
      "softmax:kSoftmaxSpv"
      "layernorm:kLayerNormSpv"
      "groupnorm:kGroupNormSpv"
      "avgpool2d:kAvgpool2dSpv"
    )
    set(RVC_VK_GEN_HEADERS "")
    foreach(ITEM ${RVC_VK_SHADERS})
      string(REPLACE ":" ";" PARTS "${ITEM}")
      list(GET PARTS 0 NAME)
      list(GET PARTS 1 SYM)
      set(SRC_GLSL "${RVC_VK_SHADER_DIR}/${NAME}.comp")
      set(OUT_SPV "${RVC_VK_GEN_DIR}/${NAME}.spv")
      set(OUT_HDR "${RVC_VK_GEN_DIR}/${NAME}_spv.h")
      add_custom_command(
        OUTPUT "${OUT_SPV}"
        COMMAND "${RVC_GLSLC}" -O "${SRC_GLSL}" -o "${OUT_SPV}"
        DEPENDS "${SRC_GLSL}"
        COMMENT "Compiling Vulkan shader ${NAME}.comp"
      )
      add_custom_command(
        OUTPUT "${OUT_HDR}"
        COMMAND ${CMAKE_COMMAND} -DINPUT="${OUT_SPV}" -DOUTPUT="${OUT_HDR}" -DSYM=${SYM}
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        DEPENDS "${OUT_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        COMMENT "Embedding SPIR-V header ${NAME}_spv.h"
      )
      list(APPEND RVC_VK_GEN_HEADERS "${OUT_HDR}")
    endforeach()

    target_sources(rvc_rt PRIVATE
      src/rt/backends/gpu_vulkan/vulkan_backend.cpp
      ${RVC_VK_GEN_HEADERS}
    )
    target_include_directories(rvc_rt PRIVATE "${RVC_VK_GEN_DIR}")
    target_link_libraries(rvc_rt PUBLIC Vulkan::Vulkan)
    target_compile_definitions(rvc_rt PUBLIC RVC_WITH_VULKAN=1)
  else()
    message(STATUS "rvc: Vulkan SDK or glslc not found; building without Vulkan Compute backend")
  endif()
endif()

# Layer 1.5: Native PyTorch .pth loader (ZIP + minimal Pickle VM, no Python/torch)
# + HuggingFace base model cache/downloader.
add_library(rvc_io
  src/io/zip_reader.cpp
  src/io/pickle_vm.cpp
  src/io/pth_loader.cpp
  src/io/model_hub.cpp
)
target_include_directories(rvc_io PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_link_libraries(rvc_io PUBLIC rvc_rt)
if(WIN32)
  target_link_libraries(rvc_io PRIVATE winhttp)
endif()

# Layer 2: DSP, FAISS retrieval, RVC models, pipeline, and public C11 API.
add_library(rvc_core
  src/core/wav.cpp
  src/core/resampler.cpp
  src/core/stft.cpp
  src/dsp/f0.cpp
  src/dsp/audio_post.cpp
  src/model/rvc_models.cpp
  src/model/retrieval_index.cpp
  src/models/hubert.cpp
  src/models/pitch.cpp
  src/models/rmvpe.cpp
  src/models/swiftf0.cpp
  src/models/fcpe.cpp
  src/models/crepe.cpp
  src/models/synthesizer.cpp
  src/pipeline/offline_pipeline.cpp
  src/pipeline/stream_engine.cpp
  src/pipeline/rvc_c_api.cpp
)
add_library(rvc::rvc ALIAS rvc_core)
target_include_directories(rvc_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(rvc_core PUBLIC rvc_rt rvc_io)
target_compile_definitions(rvc_core PRIVATE
  RVC_BUILD_VERSION_STRING="${PROJECT_VERSION}"
  RVC_BUILD_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
  RVC_BUILD_VERSION_MINOR=${PROJECT_VERSION_MINOR}
  RVC_BUILD_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)
set_target_properties(rvc_core PROPERTIES
  OUTPUT_NAME "rvc"
  EXPORT_NAME "rvc"
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
)

if(RVC_WITH_FAISS AND TARGET faiss)
  message(STATUS "rvc: FAISS found, enabling feature retrieval")
  target_link_libraries(rvc_core PUBLIC faiss)
  target_compile_definitions(rvc_core PUBLIC RVC_WITH_FAISS=1)
endif()

if(DEFINED RVC_MINIAUDIO_INCLUDE)
  target_include_directories(rvc_core PRIVATE "${RVC_MINIAUDIO_INCLUDE}")
  target_compile_definitions(rvc_core PRIVATE RVC_WITH_MINIAUDIO=1)
endif()

add_executable(rvc_cli src/app/cli_offline.cpp)
set_target_properties(rvc_cli PROPERTIES OUTPUT_NAME "rvc-cli")
target_link_libraries(rvc_cli PRIVATE rvc_core)

# Ship the OpenBLAS runtime next to the executables on Windows.
if(RVC_WITH_FAISS AND TARGET faiss AND WIN32)
  add_custom_command(TARGET rvc_cli POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:rvc_cli>")
endif()

if(RVC_INSTALL)
  install(TARGETS rvc_cli
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
  install(FILES include/rvc.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
  install(FILES LICENSE README.md CHANGELOG.md
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
  )

  # Export CMake package targets & pkg-config when not linking external subproject faiss
  if(NOT (RVC_WITH_FAISS AND TARGET faiss))
    install(TARGETS rvc_rt rvc_io rvc_core
      EXPORT rvcTargets
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(EXPORT rvcTargets
      FILE rvcTargets.cmake
      NAMESPACE rvc::
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvc
    )
    configure_package_config_file(
      cmake/rvcConfig.cmake.in
      "${CMAKE_CURRENT_BINARY_DIR}/rvcConfig.cmake"
      INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvc
    )
    write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/rvcConfigVersion.cmake"
      VERSION ${PROJECT_VERSION}
      COMPATIBILITY SameMajorVersion
    )
    install(FILES
      "${CMAKE_CURRENT_BINARY_DIR}/rvcConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/rvcConfigVersion.cmake"
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvc
    )
    configure_file(cmake/rvc.pc.in "${CMAKE_CURRENT_BINARY_DIR}/rvc.pc" @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/rvc.pc"
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
  else()
    install(TARGETS rvc_rt rvc_io rvc_core
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(WIN32 AND EXISTS "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll")
      install(FILES "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
      )
    endif()
  endif()
endif()

if(RVC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
