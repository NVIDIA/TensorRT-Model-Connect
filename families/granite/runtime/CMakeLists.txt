# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_granite SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_granite
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_granite SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_granite PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_granite PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_granite PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_granite
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_granite_kv_cache
    ${PROJECT_SOURCE_DIR}/families/granite/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_granite_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_granite_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_granite_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME granite_kv_cache COMMAND test_granite_kv_cache)
  set_tests_properties(granite_kv_cache PROPERTIES LABELS cpu)
  add_executable(test_granite_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c)
  target_link_libraries(test_granite_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_granite_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_granite_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_granite_task_contract ../tests/cpp/test_task_contract.cpp ../tests/cpp/task_host_cuda.cpp)
  target_include_directories(test_granite_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_granite_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_granite_task_contract PRIVATE trtmc_model_granite trtmc_core)
  set_target_properties(test_granite_task_contract PROPERTIES ENABLE_EXPORTS ON)
  target_compile_options(test_granite_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME granite_task_contract COMMAND test_granite_task_contract)
  set_tests_properties(granite_task_contract PROPERTIES LABELS cpu)
  add_executable(test_granite_runtime_geometry ../tests/cpp/test_runtime_geometry.cpp)
  target_include_directories(test_granite_runtime_geometry PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_granite_runtime_geometry SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_granite_runtime_geometry PRIVATE trtmc_model_granite trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_granite_runtime_geometry PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME granite_runtime_geometry COMMAND test_granite_runtime_geometry)
  set_tests_properties(granite_runtime_geometry PROPERTIES LABELS cpu)
  add_dependencies(test_granite_task_contract test_granite_sdk)
endif()
