# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_qwen2_audio SHARED
  bpe_tokenizer.cpp
  frontend.cpp
  pipeline.cpp
  plugin.cpp
  prompt.cpp
  runtime_config.cpp
)
target_include_directories(trtmc_model_qwen2_audio PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_qwen2_audio SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_qwen2_audio PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_qwen2_audio PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_qwen2_audio PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_qwen2_audio LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_qwen2_audio_host
    ../tests/cpp/host.cpp bpe_tokenizer.cpp frontend.cpp prompt.cpp runtime_config.cpp
  )
  target_include_directories(test_qwen2_audio_host PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_qwen2_audio_host PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_qwen2_audio_host PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_qwen2_audio_host PRIVATE -mfma)
  endif()
  add_test(NAME qwen2_audio_host COMMAND test_qwen2_audio_host
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/data/tokenizer-parity.json")
  set_tests_properties(qwen2_audio_host PROPERTIES LABELS "cpu")

  add_executable(test_qwen2_audio_sdk_cpp ../tests/sdk_consumer.cpp)
  target_include_directories(test_qwen2_audio_sdk_cpp PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_qwen2_audio_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_qwen2_audio_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
