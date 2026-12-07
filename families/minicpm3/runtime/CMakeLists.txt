# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_minicpm3 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_minicpm3 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_minicpm3 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_minicpm3 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_minicpm3 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_minicpm3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_minicpm3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(minicpm3_tokenizer
    ${PROJECT_SOURCE_DIR}/families/minicpm3/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(minicpm3_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(minicpm3_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(minicpm3_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(minicpm3_e2e
    ${PROJECT_SOURCE_DIR}/families/minicpm3/tests/cpp/e2e_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(minicpm3_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(minicpm3_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(minicpm3_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
