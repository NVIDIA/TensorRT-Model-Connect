# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_hyperclovax SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_hyperclovax PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_hyperclovax SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_hyperclovax PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_hyperclovax PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_hyperclovax PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_hyperclovax LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(hyperclovax_tokenizer
    ${PROJECT_SOURCE_DIR}/families/hyperclovax/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(hyperclovax_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(hyperclovax_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(hyperclovax_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(hyperclovax_e2e
    ${PROJECT_SOURCE_DIR}/families/hyperclovax/tests/cpp/e2e_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(hyperclovax_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(hyperclovax_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(hyperclovax_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
