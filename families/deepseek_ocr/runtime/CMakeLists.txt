# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_deepseek_ocr SHARED
  bpe_tokenizer.cpp
  distributed_runtime.cpp
  image_preprocessor.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  runtime_config.cpp
  sampler.cpp
)

set_source_files_properties(
  PROPERTIES LANGUAGE CUDA
)
set_source_files_properties(image_preprocessor.cpp PROPERTIES
  COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-pedantic;-Wno-unused-function"
)

target_include_directories(trtmc_model_deepseek_ocr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_deepseek_ocr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(trtmc_model_deepseek_ocr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_deepseek_ocr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_deepseek_ocr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_deepseek_ocr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_deepseek_ocr_image_padding
    ../tests/cpp/test_image_padding.cpp
  )
  target_include_directories(test_deepseek_ocr_image_padding PRIVATE
    ${PROJECT_SOURCE_DIR}
  )
  target_link_libraries(test_deepseek_ocr_image_padding PRIVATE
    trtmc_model_deepseek_ocr
  )
  target_compile_options(test_deepseek_ocr_image_padding PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME deepseek_ocr_image_padding COMMAND test_deepseek_ocr_image_padding)
  set_tests_properties(deepseek_ocr_image_padding PROPERTIES LABELS cpu)

  add_executable(test_deepseek_ocr_runtime_config
    ../tests/cpp/test_runtime_config.cpp
  )
  target_include_directories(test_deepseek_ocr_runtime_config PRIVATE
    ${PROJECT_SOURCE_DIR}
  )
  target_link_libraries(test_deepseek_ocr_runtime_config PRIVATE
    trtmc_model_deepseek_ocr
  )
  target_compile_options(test_deepseek_ocr_runtime_config PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME deepseek_ocr_runtime_config
    COMMAND test_deepseek_ocr_runtime_config
  )

  add_executable(test_deepseek_ocr_sequence_prefill
    ../tests/cpp/test_sequence_prefill.cpp
  )
  target_include_directories(test_deepseek_ocr_sequence_prefill PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_deepseek_ocr_sequence_prefill SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_deepseek_ocr_sequence_prefill PRIVATE
    trtmc_model_deepseek_ocr
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_deepseek_ocr_sequence_prefill PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME deepseek_ocr_sequence_prefill
    COMMAND test_deepseek_ocr_sequence_prefill
  )
  set_tests_properties(deepseek_ocr_sequence_prefill PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS gpu
  )
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_deepseek_ocr_kv_cache
    ${PROJECT_SOURCE_DIR}/families/deepseek_ocr/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_deepseek_ocr_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_deepseek_ocr_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_deepseek_ocr_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME deepseek_ocr_kv_cache COMMAND test_deepseek_ocr_kv_cache)

  add_executable(test_deepseek_ocr_task_contract
    ${PROJECT_SOURCE_DIR}/families/deepseek_ocr/tests/cpp/test_task_contract.cpp
  )
  target_include_directories(test_deepseek_ocr_task_contract PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_deepseek_ocr_task_contract SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_deepseek_ocr_task_contract PRIVATE
    trtmc_model_deepseek_ocr
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_deepseek_ocr_task_contract PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME deepseek_ocr_task_contract COMMAND test_deepseek_ocr_task_contract)
  set_tests_properties(deepseek_ocr_task_contract PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_deepseek_ocr_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/deepseek_ocr/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_deepseek_ocr_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_deepseek_ocr_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_deepseek_ocr_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_deepseek_ocr_task_contract
    test_deepseek_ocr_sdk_c
    test_deepseek_ocr_sdk_cpp
  )
endif()
