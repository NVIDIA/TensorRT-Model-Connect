# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_marian SHARED
  distributed_runtime.cpp
  kv_cache.cpp
  plugin.cpp
  plugin_helpers.cpp
  unigram_tokenizer.cpp
)

target_include_directories(trtmc_model_marian
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_marian SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_marian PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_marian PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_marian PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_marian
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(_language IN ITEMS c cpp)
    add_executable(test_marian_sdk_${_language} ../tests/sdk_consumer.${_language})
    target_link_libraries(test_marian_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_marian_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_dependencies(trtmc_model_marian test_marian_sdk_${_language})
  endforeach()
  target_link_libraries(test_marian_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)

  set(_marian_fixture "${CMAKE_CURRENT_BINARY_DIR}/conditional.bundle")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_command(OUTPUT "${_marian_fixture}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder"
            ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/make_task_fixture.py" "${_marian_fixture}"
    DEPENDS ../tests/cpp/make_task_fixture.py
    VERBATIM)
  add_custom_target(marian_fixture_bundle DEPENDS "${_marian_fixture}")
  add_executable(test_marian_task_contract ../tests/cpp/test_task_contract.cpp)
  target_link_libraries(test_marian_task_contract PRIVATE trtmc_model_marian trtmc_core)
  set_target_properties(test_marian_task_contract PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_marian_task_contract marian_fixture_bundle)
  add_test(NAME marian_task_contract COMMAND test_marian_task_contract "${_marian_fixture}")
  set_tests_properties(marian_task_contract PROPERTIES LABELS cpu)

  add_executable(test_marian_runtime_config
    ${PROJECT_SOURCE_DIR}/families/marian/tests/cpp/test_marian_runtime_config.cpp
  )
  target_include_directories(test_marian_runtime_config PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_marian_runtime_config PRIVATE trtmc_model_marian)
  target_compile_options(test_marian_runtime_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME marian_runtime_config COMMAND test_marian_runtime_config)

  # CPU CUDA stubs live in the test, so allocation failures can be injected
  # without a GPU or cudart.
  add_executable(test_marian_cross_kv_alloc
    ${PROJECT_SOURCE_DIR}/families/marian/tests/cpp/test_marian_cross_kv_alloc.cpp
  )
  target_include_directories(test_marian_cross_kv_alloc PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_marian_cross_kv_alloc SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_compile_options(test_marian_cross_kv_alloc PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME marian_cross_kv_alloc COMMAND test_marian_cross_kv_alloc)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_marian_kv_cache
    ${PROJECT_SOURCE_DIR}/families/marian/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_marian_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_marian_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_marian_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME marian_kv_cache COMMAND test_marian_kv_cache)
endif()
