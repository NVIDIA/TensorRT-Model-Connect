# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mistral SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_mistral
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mistral SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mistral PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mistral PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mistral PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mistral
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

include("${CMAKE_CURRENT_LIST_DIR}/edge_llm/Adapter.cmake")

if(TRTMC_BUILD_TESTS)
  add_executable(test_mistral_sdk ../tests/cpp/sdk_consumer.c ../tests/cpp/sdk_consumer.cpp)
  target_link_libraries(test_mistral_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_mistral_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_mistral_runtime_metadata ../tests/cpp/test_runtime_metadata.cpp)
  target_include_directories(test_mistral_runtime_metadata PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_mistral_runtime_metadata SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mistral_runtime_metadata PRIVATE trtmc_model_mistral trtmc_core nlohmann_json::nlohmann_json)
  add_test(NAME mistral_runtime_metadata COMMAND test_mistral_runtime_metadata)
  set_tests_properties(mistral_runtime_metadata PROPERTIES LABELS cpu)

  add_executable(test_mistral_task_contract ../tests/cpp/test_mistral_pipeline.cpp ../tests/cpp/task_host_cuda.cpp)
  target_compile_definitions(test_mistral_task_contract PRIVATE TRTMC_MISTRAL_HOST_TASK_TEST)
  target_include_directories(test_mistral_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_mistral_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mistral_task_contract PRIVATE trtmc_model_mistral trtmc_core ${TRTMC_CUDART_LIBRARY})
  set_target_properties(test_mistral_task_contract PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_mistral_task_contract test_mistral_sdk)
  add_test(NAME mistral_task_contract COMMAND test_mistral_task_contract)
  set_tests_properties(mistral_task_contract PROPERTIES LABELS cpu)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_mistral_pipeline
    ${PROJECT_SOURCE_DIR}/families/mistral/tests/cpp/test_mistral_pipeline.cpp
  )
  target_include_directories(test_mistral_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mistral_pipeline SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mistral_pipeline PRIVATE
    trtmc_model_mistral trtmc_core ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_mistral_pipeline PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_mistral_pipeline COMMAND test_mistral_pipeline)
  set_tests_properties(test_mistral_pipeline PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_mistral_kv_cache
    ${PROJECT_SOURCE_DIR}/families/mistral/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_mistral_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mistral_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_mistral_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME mistral_kv_cache COMMAND test_mistral_kv_cache)
endif()
