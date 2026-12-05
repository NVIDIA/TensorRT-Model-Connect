# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_t5 SHARED
  distributed_runtime.cpp
  kv_cache.cpp
  plugin.cpp
  plugin_helpers.cpp
  unigram_tokenizer.cpp
)

target_include_directories(trtmc_model_t5
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_t5 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_t5 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_t5 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_t5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_t5
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_t5_unigram_scores
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_unigram_scores.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_unigram_scores PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_unigram_scores PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_unigram_scores PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_unigram_scores COMMAND test_t5_unigram_scores)

  add_executable(test_t5_unigram_pretokenizer
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_unigram_pretokenizer.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_unigram_pretokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_unigram_pretokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_unigram_pretokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_unigram_pretokenizer COMMAND test_t5_unigram_pretokenizer)

  add_executable(test_t5_unigram_unknown
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_unigram_unknown.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_unigram_unknown PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_unigram_unknown PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_unigram_unknown PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_unigram_unknown COMMAND test_t5_unigram_unknown)

  add_executable(test_t5_precompiled_normalizer
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_precompiled_normalizer.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_precompiled_normalizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_precompiled_normalizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_precompiled_normalizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_precompiled_normalizer COMMAND test_t5_precompiled_normalizer
    ${PROJECT_SOURCE_DIR}/families/t5/tests/data/precompiled-unigram.json
  )

  add_executable(test_t5_added_tokens
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_added_tokens.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_added_tokens PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_added_tokens PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_added_tokens PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_added_tokens COMMAND test_t5_added_tokens
    ${PROJECT_SOURCE_DIR}/families/t5/tests/data/precompiled-unigram.json
  )

  add_executable(test_t5_unigram_decode
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_unigram_decode.cpp
    unigram_tokenizer.cpp
  )
  target_include_directories(test_t5_unigram_decode PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_t5_unigram_decode PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_t5_unigram_decode PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_unigram_decode COMMAND test_t5_unigram_decode)

  add_executable(test_t5_runtime_config
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_t5_runtime_config.cpp
  )
  target_include_directories(test_t5_runtime_config PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_t5_runtime_config PRIVATE trtmc_model_t5)
  target_compile_options(test_t5_runtime_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_runtime_config COMMAND test_t5_runtime_config)

  # CPU CUDA stubs live in the test, so allocation failures can be injected
  # without a GPU or cudart.
  add_executable(test_t5_cross_kv_alloc
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_t5_cross_kv_alloc.cpp
  )
  target_include_directories(test_t5_cross_kv_alloc PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_t5_cross_kv_alloc SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_compile_options(test_t5_cross_kv_alloc PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME t5_cross_kv_alloc COMMAND test_t5_cross_kv_alloc)
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_t5_kv_cache
    ${PROJECT_SOURCE_DIR}/families/t5/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_t5_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_t5_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_t5_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME t5_kv_cache COMMAND test_t5_kv_cache)
endif()
