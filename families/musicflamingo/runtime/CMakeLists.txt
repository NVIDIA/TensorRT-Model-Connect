# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_musicflamingo SHARED
  bpe_tokenizer.cpp
  frontend.cpp
  pipeline.cpp
  plugin.cpp
  prompt.cpp
  runtime_config.cpp
)
target_include_directories(trtmc_model_musicflamingo PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_musicflamingo SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_musicflamingo PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_musicflamingo PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_musicflamingo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_musicflamingo LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

add_library(trtmc_cli_musicflamingo SHARED cli.cpp wav.cpp)
target_include_directories(trtmc_cli_musicflamingo PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_cli_musicflamingo PRIVATE trtmc_c nlohmann_json::nlohmann_json)
target_compile_options(trtmc_cli_musicflamingo PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_musicflamingo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_cli_musicflamingo LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_musicflamingo_host
    ../tests/cpp/host.cpp bpe_tokenizer.cpp frontend.cpp prompt.cpp runtime_config.cpp wav.cpp
  )
  target_include_directories(test_musicflamingo_host PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_musicflamingo_host PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_musicflamingo_host PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_musicflamingo_host PRIVATE -mfma)
  endif()
  add_test(NAME musicflamingo_host COMMAND test_musicflamingo_host
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/data/tokenizer-parity.json")
  set_tests_properties(musicflamingo_host PROPERTIES LABELS "cpu")

  add_executable(test_musicflamingo_sdk_cpp ../tests/sdk_consumer.cpp wav.cpp)
  target_include_directories(test_musicflamingo_sdk_cpp PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_musicflamingo_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_musicflamingo_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
