# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_xlm_roberta_xl SHARED pipeline.cpp plugin.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_xlm_roberta_xl PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_xlm_roberta_xl PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_xlm_roberta_xl PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_xlm_roberta_xl PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_xlm_roberta_xl LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(xlm_roberta_xl_e2e
    ${PROJECT_SOURCE_DIR}/families/xlm_roberta_xl/tests/cpp/e2e_consumer.cpp unigram_tokenizer.cpp)
  target_include_directories(xlm_roberta_xl_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(xlm_roberta_xl_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(xlm_roberta_xl_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
