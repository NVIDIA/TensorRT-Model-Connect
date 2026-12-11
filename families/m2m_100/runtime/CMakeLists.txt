# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_m2m_100 SHARED
  decode_runtime.cpp
  kv_cache.cpp
  plugin.cpp
  plugin_helpers.cpp
  unigram_tokenizer.cpp
)

target_include_directories(trtmc_model_m2m_100
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_m2m_100 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_m2m_100 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_m2m_100 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_m2m_100 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_m2m_100
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(_language IN ITEMS c cpp)
    add_executable(test_m2m_100_sdk_${_language} ../tests/sdk_consumer.${_language})
    target_link_libraries(test_m2m_100_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_m2m_100_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_dependencies(trtmc_model_m2m_100 test_m2m_100_sdk_${_language})
  endforeach()
  target_link_libraries(test_m2m_100_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)

  set(_m2m_100_fixture "${CMAKE_CURRENT_BINARY_DIR}/translation.bundle")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_command(OUTPUT "${_m2m_100_fixture}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder"
            ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/make_task_fixture.py" "${_m2m_100_fixture}"
    DEPENDS ../tests/cpp/make_task_fixture.py
    VERBATIM)
  add_custom_target(m2m_100_fixture_bundle DEPENDS "${_m2m_100_fixture}")
  add_executable(test_m2m_100_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_m2m_100_task_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_m2m_100_task_contract PRIVATE trtmc_model_m2m_100 trtmc_core)
  set_target_properties(test_m2m_100_task_contract PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_m2m_100_task_contract m2m_100_fixture_bundle)
  add_test(NAME m2m_100_task_contract COMMAND test_m2m_100_task_contract "${_m2m_100_fixture}")
  set_tests_properties(m2m_100_task_contract PROPERTIES LABELS cpu)

  add_executable(test_m2m_100_request_tokens
    ../tests/cpp/test_m2m_100_request_tokens.cpp
  )
  target_include_directories(test_m2m_100_request_tokens PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_m2m_100_request_tokens PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME m2m_100_request_tokens COMMAND test_m2m_100_request_tokens)
  set_tests_properties(m2m_100_request_tokens PROPERTIES LABELS cpu)

  add_executable(test_m2m_100_runtime_config
    ${PROJECT_SOURCE_DIR}/families/m2m_100/tests/cpp/test_m2m_100_runtime_config.cpp
  )
  target_include_directories(test_m2m_100_runtime_config PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_m2m_100_runtime_config PRIVATE trtmc_model_m2m_100)
  target_compile_options(test_m2m_100_runtime_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2m_100_runtime_config COMMAND test_m2m_100_runtime_config)

  add_executable(test_m2m_100_tokenizer_schema
    ${PROJECT_SOURCE_DIR}/families/m2m_100/tests/cpp/test_m2m_100_tokenizer_schema.cpp
  )
  target_include_directories(test_m2m_100_tokenizer_schema PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_m2m_100_tokenizer_schema PRIVATE trtmc_model_m2m_100)
  target_compile_options(test_m2m_100_tokenizer_schema PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2m_100_tokenizer_schema COMMAND test_m2m_100_tokenizer_schema)

  # CPU CUDA stubs live in the test, so allocation failures can be injected
  # without a GPU or cudart.
  add_executable(test_m2m_100_cross_kv_alloc
    ${PROJECT_SOURCE_DIR}/families/m2m_100/tests/cpp/test_m2m_100_cross_kv_alloc.cpp
  )
  target_include_directories(test_m2m_100_cross_kv_alloc PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_m2m_100_cross_kv_alloc SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_compile_options(test_m2m_100_cross_kv_alloc PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME m2m_100_cross_kv_alloc COMMAND test_m2m_100_cross_kv_alloc)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_m2m_100_kv_cache
    ${PROJECT_SOURCE_DIR}/families/m2m_100/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_m2m_100_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_m2m_100_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_m2m_100_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2m_100_kv_cache COMMAND test_m2m_100_kv_cache)
endif()
