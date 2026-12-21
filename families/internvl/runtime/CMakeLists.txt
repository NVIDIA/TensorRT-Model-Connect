# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_internvl SHARED
  bpe_tokenizer.cpp
  distributed_runtime.cpp
  image_preprocessor.cpp
  kv_cache.cpp
  pipeline.cpp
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

target_include_directories(trtmc_model_internvl
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_internvl SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(trtmc_model_internvl PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  Threads::Threads
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_internvl PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_internvl PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_internvl
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_internvl_image_normalization
    ${PROJECT_SOURCE_DIR}/families/internvl/tests/cpp/test_image_normalization.cpp
    image_preprocessor.cpp
  )
  target_include_directories(test_internvl_image_normalization PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_internvl_image_normalization SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/stb
  )
  target_link_libraries(test_internvl_image_normalization PRIVATE
    nlohmann_json::nlohmann_json
    Threads::Threads
  )
  target_compile_options(test_internvl_image_normalization PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME internvl_image_normalization COMMAND test_internvl_image_normalization)
endif()

include(edge_llm/Adapter.cmake)

if(TRTMC_BUILD_TESTS)
  add_executable(test_internvl_tiling
    ${PROJECT_SOURCE_DIR}/families/internvl/tests/cpp/test_internvl_tiling.cpp
    image_preprocessor.cpp
  )
  set_source_files_properties(image_preprocessor.cpp TARGET_DIRECTORY test_internvl_tiling PROPERTIES
    COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-pedantic;-Wno-unused-function"
  )
  target_include_directories(test_internvl_tiling PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_include_directories(test_internvl_tiling SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/stb
  )
  target_link_libraries(test_internvl_tiling PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
  add_test(NAME internvl_tiling COMMAND test_internvl_tiling)
  set_tests_properties(internvl_tiling PROPERTIES LABELS "cpu")
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_internvl_kv_cache
    ${PROJECT_SOURCE_DIR}/families/internvl/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_internvl_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_internvl_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_internvl_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME internvl_kv_cache COMMAND test_internvl_kv_cache)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_internvl_task_contract ${PROJECT_SOURCE_DIR}/families/internvl/tests/cpp/test_task_contract.cpp)
  target_include_directories(test_internvl_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_internvl_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_internvl_task_contract PRIVATE trtmc_model_internvl trtmc_core nlohmann_json::nlohmann_json)
  add_test(NAME test_internvl_task_contract COMMAND test_internvl_task_contract)
  set_tests_properties(test_internvl_task_contract PROPERTIES LABELS cpu)
  add_executable(test_internvl_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_internvl_sdk_c PRIVATE trtmc_c)
  set_target_properties(test_internvl_sdk_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
  add_executable(test_internvl_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_internvl_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_internvl_sdk_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  foreach(target IN ITEMS test_internvl_sdk_c test_internvl_sdk_cpp)
    target_include_directories(${target} SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
