# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_internlm SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_internlm
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_internlm SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_internlm PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_internlm PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_internlm PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_internlm
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(test_name IN ITEMS test_internlm_chat_template test_internlm_pipeline)
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/internlm/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_name} PRIVATE
      trtmc_model_internlm
      trtmc_core
      ${TRTMC_CUDART_LIBRARY}
    )
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
  set_tests_properties(test_internlm_pipeline PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_internlm_kv_cache
    ${PROJECT_SOURCE_DIR}/families/internlm/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_internlm_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_internlm_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_internlm_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME internlm_kv_cache COMMAND test_internlm_kv_cache)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_internlm_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c)
  target_link_libraries(test_internlm_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_internlm_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_internlm_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_internlm_task_contract ../tests/cpp/test_task_contract.cpp ../tests/cpp/task_host_cuda.cpp)
  target_include_directories(test_internlm_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_internlm_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_internlm_task_contract PRIVATE trtmc_model_internlm trtmc_core)
  set_target_properties(test_internlm_task_contract PROPERTIES ENABLE_EXPORTS ON)
  target_compile_options(test_internlm_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME internlm_task_contract COMMAND test_internlm_task_contract)
  set_tests_properties(internlm_task_contract PROPERTIES LABELS cpu)
  add_executable(test_internlm_runtime_geometry ../tests/cpp/test_runtime_geometry.cpp)
  target_include_directories(test_internlm_runtime_geometry PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_internlm_runtime_geometry SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_internlm_runtime_geometry PRIVATE trtmc_model_internlm trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_internlm_runtime_geometry PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME internlm_runtime_geometry COMMAND test_internlm_runtime_geometry)
  set_tests_properties(internlm_runtime_geometry PROPERTIES LABELS cpu)
  add_dependencies(test_internlm_task_contract test_internlm_sdk)
endif()
