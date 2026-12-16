# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_glmasr SHARED
  bpe_tokenizer.cpp
  glmasr_mel_spectrogram.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
)

target_include_directories(trtmc_model_glmasr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_glmasr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_glmasr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_glmasr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_glmasr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_glmasr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_glmasr_stop_tokens
    ${PROJECT_SOURCE_DIR}/families/glmasr/tests/cpp/test_glmasr_stop_tokens.cpp)
  target_include_directories(test_glmasr_stop_tokens PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME glmasr_stop_tokens COMMAND test_glmasr_stop_tokens)
  set_tests_properties(glmasr_stop_tokens PROPERTIES LABELS "cpu")

  add_executable(test_glmasr_prompt_plan
    ${PROJECT_SOURCE_DIR}/families/glmasr/tests/cpp/test_glmasr_prompt_plan.cpp)
  target_include_directories(test_glmasr_prompt_plan PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME glmasr_prompt_plan COMMAND test_glmasr_prompt_plan)
  set_tests_properties(glmasr_prompt_plan PROPERTIES LABELS "cpu")
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_glmasr_kv_cache
    ${PROJECT_SOURCE_DIR}/families/glmasr/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_glmasr_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_glmasr_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_glmasr_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME glmasr_kv_cache COMMAND test_glmasr_kv_cache)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_glmasr_sdk_transcription ../tests/cpp/sdk_transcription.cpp ../tests/cpp/sdk_transcription.c)
  target_link_libraries(test_glmasr_sdk_transcription PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_glmasr_sdk_transcription PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_glmasr_task_binding ../tests/cpp/test_glmasr_task_binding.cpp)
  target_include_directories(test_glmasr_task_binding PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_glmasr_task_binding SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_glmasr_task_binding PRIVATE trtmc_model_glmasr trtmc_core)
  add_dependencies(test_glmasr_task_binding test_glmasr_sdk_transcription)
  add_test(NAME glmasr_task_binding COMMAND test_glmasr_task_binding)
  set_tests_properties(glmasr_task_binding PROPERTIES LABELS cpu)
endif()
