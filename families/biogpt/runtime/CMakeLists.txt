# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_biogpt SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_biogpt PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_biogpt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
# Synchronous host copies run on the calling thread's stream.
target_compile_definitions(trtmc_model_biogpt PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM=1)
target_link_libraries(trtmc_model_biogpt PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_biogpt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_biogpt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_biogpt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(biogpt_tokenizer
    ${PROJECT_SOURCE_DIR}/families/biogpt/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(biogpt_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(biogpt_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(biogpt_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(biogpt_e2e
    ${PROJECT_SOURCE_DIR}/families/biogpt/tests/cpp/e2e_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(biogpt_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(biogpt_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(biogpt_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
