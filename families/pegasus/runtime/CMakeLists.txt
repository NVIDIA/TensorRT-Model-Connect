# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pegasus SHARED pipeline.cpp plugin.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_pegasus PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pegasus SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pegasus PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pegasus PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pegasus PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pegasus LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_pegasus_tokenizer
    ${PROJECT_SOURCE_DIR}/families/pegasus/tests/cpp/test_tokenizer.cpp
    unigram_tokenizer.cpp)
  target_include_directories(test_pegasus_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pegasus_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME pegasus_tokenizer COMMAND test_pegasus_tokenizer)

  add_executable(pegasus_e2e ${PROJECT_SOURCE_DIR}/families/pegasus/tests/cpp/e2e_consumer.cpp
    unigram_tokenizer.cpp)
  target_include_directories(pegasus_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(pegasus_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(pegasus_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
