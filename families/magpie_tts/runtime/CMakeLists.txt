# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_magpie_tts SHARED
  distributed_runtime.cpp
  ipa_tokenizer.cpp
  audio_helpers.cpp
  cuda_common.cpp
  decode_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  speech_tasks.cpp
  plugin.cpp
  plugin_helpers.cpp
  magpie_kernels.cu
)

set_source_files_properties(
  magpie_kernels.cu
  PROPERTIES LANGUAGE CUDA
)

set_source_files_properties(
  pipeline.cpp
  PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-nonnull>;$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-free-nonheap-object>"
)

target_include_directories(trtmc_model_magpie_tts
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_magpie_tts SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_magpie_tts PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_magpie_tts PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_magpie_tts PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_magpie_tts
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(test_name IN ITEMS
      test_magpie_codec_plan
      test_magpie_decode_policy
      test_magpie_decoder_plan
      test_magpie_generation_plan
      test_magpie_pipeline
      test_magpie_text_completion_policy
  )
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/magpie_tts/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(${test_name} SYSTEM PRIVATE
      ${TRTMC_CUDA_INCLUDE_DIR}
    )
    target_link_libraries(${test_name} PRIVATE trtmc_model_magpie_tts)
    target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()

  add_executable(test_magpie_decode_mask_kernel
    ${PROJECT_SOURCE_DIR}/families/magpie_tts/tests/cpp/test_magpie_decode_mask_kernel.cpp
  )
  target_include_directories(test_magpie_decode_mask_kernel PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_magpie_decode_mask_kernel SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_magpie_decode_mask_kernel PRIVATE
    trtmc_model_magpie_tts trtmc_core ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_magpie_decode_mask_kernel PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_magpie_decode_mask_kernel COMMAND test_magpie_decode_mask_kernel)
  set_tests_properties(test_magpie_decode_mask_kernel PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS gpu
  )
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_magpie_tts_kv_cache
    ${PROJECT_SOURCE_DIR}/families/magpie_tts/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_magpie_tts_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_magpie_tts_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_magpie_tts_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME magpie_tts_kv_cache COMMAND test_magpie_tts_kv_cache)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(magpie_speech_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_check.c)
  target_link_libraries(magpie_speech_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(magpie_speech_sdk PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_magpie_tts_speech_tasks ../tests/cpp/test_speech_tasks.cpp speech_tasks.cpp)
  target_include_directories(test_magpie_tts_speech_tasks PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_dependencies(test_magpie_tts_speech_tasks magpie_speech_sdk)
  add_test(NAME test_magpie_tts_speech_tasks COMMAND test_magpie_tts_speech_tasks)
  set_tests_properties(test_magpie_tts_speech_tasks PROPERTIES LABELS cpu)
endif()
