add_executable(test_f0 test_f0.cpp)
target_link_libraries(test_f0 PRIVATE rvc_core)
add_test(NAME f0 COMMAND test_f0)

add_executable(test_resampler test_resampler.cpp)
target_link_libraries(test_resampler PRIVATE rvc_core)
add_test(NAME resampler COMMAND test_resampler)

add_executable(test_streaming test_streaming.cpp)
target_link_libraries(test_streaming PRIVATE rvc_core)
add_test(NAME streaming COMMAND test_streaming)

add_executable(test_audio_post test_audio_post.cpp)
target_link_libraries(test_audio_post PRIVATE rvc_core)
add_test(NAME audio_post COMMAND test_audio_post)

add_executable(test_rt_ops test_rt_ops.cpp)
target_link_libraries(test_rt_ops PRIVATE rvc_rt)
add_test(NAME rt_ops COMMAND test_rt_ops)

add_executable(test_backend_parity test_backend_parity.cpp)
target_link_libraries(test_backend_parity PRIVATE rvc_rt)
add_test(NAME backend_parity COMMAND test_backend_parity)

add_executable(test_backend_selection test_backend_selection.cpp)
target_link_libraries(test_backend_selection PRIVATE rvc_core rvc_rt)
add_test(NAME backend_selection COMMAND test_backend_selection)

add_executable(test_pth_loader test_pth_loader.cpp)
target_link_libraries(test_pth_loader PRIVATE rvc_io rvc_core)
target_compile_definitions(test_pth_loader PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME pth_loader COMMAND test_pth_loader)

add_executable(test_hubert test_hubert.cpp)
target_link_libraries(test_hubert PRIVATE rvc_core)
target_compile_definitions(test_hubert PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME hubert COMMAND test_hubert)

add_executable(test_rmvpe test_rmvpe.cpp)
target_link_libraries(test_rmvpe PRIVATE rvc_core)
target_compile_definitions(test_rmvpe PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME rmvpe COMMAND test_rmvpe)

add_executable(test_model_hub test_model_hub.cpp)
target_link_libraries(test_model_hub PRIVATE rvc_io)
add_test(NAME model_hub COMMAND test_model_hub)

add_executable(test_pitch test_pitch.cpp)
target_link_libraries(test_pitch PRIVATE rvc_core)
target_compile_definitions(test_pitch PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME pitch COMMAND test_pitch)

add_executable(test_synthesizer test_synthesizer.cpp)
target_link_libraries(test_synthesizer PRIVATE rvc_core)
target_compile_definitions(test_synthesizer PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME synthesizer COMMAND test_synthesizer)

add_executable(test_offline_pipeline test_offline_pipeline.cpp)
target_link_libraries(test_offline_pipeline PRIVATE rvc_core)
target_compile_definitions(test_offline_pipeline PRIVATE
  RVC_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)
add_test(NAME offline_pipeline COMMAND test_offline_pipeline)

if(RVC_WITH_FAISS AND TARGET faiss)
  add_executable(test_retrieval test_retrieval.cpp)
  target_link_libraries(test_retrieval PRIVATE rvc_core)
  add_test(NAME retrieval COMMAND test_retrieval)
  if(WIN32)
    add_custom_command(TARGET test_retrieval POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_retrieval>")
    add_custom_command(TARGET test_pth_loader POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_pth_loader>")
    add_custom_command(TARGET test_hubert POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_hubert>")
    add_custom_command(TARGET test_rmvpe POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_rmvpe>")
    add_custom_command(TARGET test_synthesizer POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_synthesizer>")
    add_custom_command(TARGET test_offline_pipeline POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RVC_OPENBLAS_DIR}/bin/libopenblas.dll" "$<TARGET_FILE_DIR:test_offline_pipeline>")
  endif()
endif()
