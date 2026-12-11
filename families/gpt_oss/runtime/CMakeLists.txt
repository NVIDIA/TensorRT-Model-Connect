# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_gpt_oss SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_gpt_oss
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_gpt_oss SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_gpt_oss PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_gpt_oss PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_gpt_oss PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_gpt_oss
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_gpt_oss_eos_tokens
    ${PROJECT_SOURCE_DIR}/families/gpt_oss/tests/cpp/test_gpt_oss_eos_tokens.cpp
    sampler.cpp
  )
  target_include_directories(test_gpt_oss_eos_tokens PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_gpt_oss_eos_tokens PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_gpt_oss_eos_tokens PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gpt_oss_eos_tokens COMMAND test_gpt_oss_eos_tokens)
  set_tests_properties(gpt_oss_eos_tokens PROPERTIES LABELS cpu)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_gpt_oss_kv_cache
    ${PROJECT_SOURCE_DIR}/families/gpt_oss/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_gpt_oss_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_gpt_oss_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_gpt_oss_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gpt_oss_kv_cache COMMAND test_gpt_oss_kv_cache)
  set_tests_properties(gpt_oss_kv_cache PROPERTIES LABELS cpu)
  add_executable(test_gpt_oss_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c)
  target_link_libraries(test_gpt_oss_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_gpt_oss_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_gpt_oss_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_gpt_oss_task_contract ../tests/cpp/test_task_contract.cpp ../tests/cpp/task_host_cuda.cpp)
  target_include_directories(test_gpt_oss_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_gpt_oss_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_gpt_oss_task_contract PRIVATE trtmc_model_gpt_oss trtmc_core)
  set_target_properties(test_gpt_oss_task_contract PROPERTIES ENABLE_EXPORTS ON)
  target_compile_options(test_gpt_oss_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME gpt_oss_task_contract COMMAND test_gpt_oss_task_contract)
  set_tests_properties(gpt_oss_task_contract PROPERTIES LABELS cpu)
  add_executable(test_gpt_oss_runtime_geometry ../tests/cpp/test_runtime_geometry.cpp)
  target_include_directories(test_gpt_oss_runtime_geometry PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_gpt_oss_runtime_geometry SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_gpt_oss_runtime_geometry PRIVATE trtmc_model_gpt_oss trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_gpt_oss_runtime_geometry PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME gpt_oss_runtime_geometry COMMAND test_gpt_oss_runtime_geometry)
  set_tests_properties(gpt_oss_runtime_geometry PROPERTIES LABELS cpu)
  add_dependencies(test_gpt_oss_task_contract test_gpt_oss_sdk)
endif()
