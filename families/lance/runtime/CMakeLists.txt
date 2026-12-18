# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_lance SHARED
  bpe_tokenizer.cpp
  image_preprocessor.cpp
  kv_cache.cpp
  pipeline.cpp
  task_bindings.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

set_source_files_properties(
  PROPERTIES LANGUAGE CUDA
)
set_source_files_properties(image_preprocessor.cpp PROPERTIES
  COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-pedantic;-Wno-unused-function"
)

target_include_directories(trtmc_model_lance
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_lance SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(trtmc_model_lance PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_lance PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_lance PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_lance
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_lance_vl_pipeline
    ${PROJECT_SOURCE_DIR}/families/lance/tests/cpp/test_lance_vl_pipeline.cpp
  )
  target_include_directories(test_lance_vl_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_lance_vl_pipeline SYSTEM PRIVATE
    ${TRTMC_TRT_INCLUDE_DIR}
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_lance_vl_pipeline PRIVATE
    trtmc_model_lance
    trtmc_backend_trt
    trtmc_core
    ${TRTMC_TRT_LIBRARY}
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_lance_vl_pipeline PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME test_lance_vl_pipeline COMMAND test_lance_vl_pipeline)
  set_tests_properties(test_lance_vl_pipeline PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
  )

  add_executable(test_lance_runtime_config_contract
    ${PROJECT_SOURCE_DIR}/families/lance/tests/cpp/test_lance_runtime_config_contract.cpp
    ${PROJECT_SOURCE_DIR}/families/lance/runtime/image_preprocessor.cpp
  )
  target_include_directories(test_lance_runtime_config_contract PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_lance_runtime_config_contract SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/stb
  )
  target_link_libraries(test_lance_runtime_config_contract PRIVATE
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_lance_runtime_config_contract PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME test_lance_runtime_config_contract
    COMMAND test_lance_runtime_config_contract
  )
  set_tests_properties(test_lance_runtime_config_contract PROPERTIES
    LABELS cpu
  )
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_lance_kv_cache
    ${PROJECT_SOURCE_DIR}/families/lance/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_lance_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_lance_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_lance_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME lance_kv_cache COMMAND test_lance_kv_cache)
  set(test_directory "${PROJECT_SOURCE_DIR}/families/lance/tests/cpp")
  add_executable(test_lance_task_contract ${test_directory}/test_task_contract.cpp)
  target_include_directories(test_lance_task_contract PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_lance_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_lance_task_contract PRIVATE trtmc_model_lance trtmc_core nlohmann_json::nlohmann_json)
  add_test(NAME test_lance_task_contract COMMAND test_lance_task_contract)
  set_tests_properties(test_lance_task_contract PROPERTIES LABELS cpu)

  add_executable(test_lance_sdk ${test_directory}/sdk_consumer.c ${test_directory}/sdk_consumer.cpp)
  target_include_directories(test_lance_sdk SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
  target_link_libraries(test_lance_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_lance_sdk PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" C_STANDARD 11 C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  add_dependencies(test_lance_task_contract test_lance_sdk)
endif()
