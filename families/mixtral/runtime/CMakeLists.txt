# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mixtral SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_mixtral
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mixtral SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mixtral PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_mixtral PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mixtral PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mixtral
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mixtral_sdk ../tests/cpp/sdk_consumer.c ../tests/cpp/sdk_consumer.cpp)
  target_link_libraries(test_mixtral_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_mixtral_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_mixtral_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_mixtral_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_mixtral_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mixtral_task_contract PRIVATE trtmc_model_mixtral trtmc_core)
  add_dependencies(test_mixtral_task_contract test_mixtral_sdk)
  add_test(NAME mixtral_task_contract COMMAND test_mixtral_task_contract)
  set_tests_properties(mixtral_task_contract PROPERTIES LABELS cpu)

  add_executable(test_mixtral_rank_loading ../tests/cpp/test_rank_loading.cpp)
  target_include_directories(test_mixtral_rank_loading PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_mixtral_rank_loading SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mixtral_rank_loading PRIVATE trtmc_model_mixtral trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(test_mixtral_rank_loading PROPERTIES ENABLE_EXPORTS ON)
  add_test(NAME mixtral_rank_loading COMMAND test_mixtral_rank_loading)
  set_tests_properties(mixtral_rank_loading PROPERTIES LABELS cpu)

  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_mixtral_kv_cache
    ${PROJECT_SOURCE_DIR}/families/mixtral/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_mixtral_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mixtral_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_mixtral_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME mixtral_kv_cache COMMAND test_mixtral_kv_cache)
endif()
