# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_minicpm5_moe SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  distributed_runtime.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
)

target_include_directories(trtmc_model_minicpm5_moe
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_minicpm5_moe SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_minicpm5_moe PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_minicpm5_moe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_minicpm5_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_minicpm5_moe
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(minicpm5_moe_logits_trace
    ${PROJECT_SOURCE_DIR}/families/minicpm5_moe/tests/cpp/logits_trace.cpp
  )
  target_include_directories(minicpm5_moe_logits_trace PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(minicpm5_moe_logits_trace SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(minicpm5_moe_logits_trace PRIVATE
    trtmc_runtime
    trtmc_model_minicpm5_moe
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(minicpm5_moe_logits_trace PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_minicpm5_moe_kv_cache
    ${PROJECT_SOURCE_DIR}/families/minicpm5_moe/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_minicpm5_moe_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_minicpm5_moe_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_minicpm5_moe_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME minicpm5_moe_kv_cache COMMAND test_minicpm5_moe_kv_cache)
endif()
