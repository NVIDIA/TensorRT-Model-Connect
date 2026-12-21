# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_gemma SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  gemma4_audio.cpp
  gemma4_image.cpp
  gemma4_mtp.cpp
  gemma4_dflash.cpp
  image_pipeline.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_gemma
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_gemma SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_gemma PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_gemma PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)
set_target_properties(trtmc_model_gemma PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_gemma
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(test_name IN ITEMS test_gemma_pipeline test_gemma_sampler)
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/gemma/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_name} PRIVATE
      trtmc_model_gemma
      trtmc_core
      ${TRTMC_CUDART_LIBRARY}
    )
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
  set_tests_properties(test_gemma_pipeline PROPERTIES SKIP_RETURN_CODE 77)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/edge_llm/Adapter.cmake")

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_gemma_kv_cache
    ${PROJECT_SOURCE_DIR}/families/gemma/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_gemma_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_gemma_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_gemma_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_kv_cache COMMAND test_gemma_kv_cache)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_gemma_sdk ../tests/cpp/sdk_consumer.c ../tests/cpp/sdk_consumer.cpp)
  target_link_libraries(test_gemma_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_gemma_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_gemma_task_binding ../tests/cpp/test_gemma_pipeline.cpp ../tests/cpp/task_host_cuda.cpp)
  target_compile_definitions(test_gemma_task_binding PRIVATE TRTMC_GEMMA_HOST_TASK_TEST)
  target_include_directories(test_gemma_task_binding PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_gemma_task_binding SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_gemma_task_binding PRIVATE trtmc_model_gemma trtmc_core ${TRTMC_CUDART_LIBRARY})
  add_dependencies(test_gemma_task_binding test_gemma_sdk)
  add_test(NAME gemma_task_binding COMMAND test_gemma_task_binding)
  set_tests_properties(gemma_task_binding PROPERTIES LABELS cpu)
endif()
