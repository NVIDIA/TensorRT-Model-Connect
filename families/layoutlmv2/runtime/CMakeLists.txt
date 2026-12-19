# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_layoutlmv2 SHARED wordpiece_tokenizer.cpp document_input.cpp image_preprocess.cpp plugin.cpp)
target_include_directories(trtmc_model_layoutlmv2 PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_layoutlmv2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_layoutlmv2 PRIVATE trtmc_core nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_layoutlmv2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_layoutlmv2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_layoutlmv2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_layoutlmv2_tokenizer
    ${PROJECT_SOURCE_DIR}/families/layoutlmv2/tests/cpp/test_tokenizer.cpp)
  target_include_directories(test_layoutlmv2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_layoutlmv2_tokenizer PRIVATE
    trtmc_model_layoutlmv2 nlohmann_json::nlohmann_json)
  set_target_properties(test_layoutlmv2_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

if(TRTMC_BUILD_TESTS)
  target_include_directories(test_layoutlmv2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_executable(test_layoutlmv2_runtime ${PROJECT_SOURCE_DIR}/families/layoutlmv2/tests/cpp/test_runtime.cpp)
  target_link_libraries(test_layoutlmv2_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_layoutlmv2_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_layoutlmv2_preprocessing ../tests/cpp/test_preprocessing.cpp)
  target_include_directories(test_layoutlmv2_preprocessing PRIVATE ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_layoutlmv2_preprocessing PRIVATE trtmc_model_layoutlmv2 nlohmann_json::nlohmann_json)
  set_target_properties(test_layoutlmv2_preprocessing PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_layoutlmv2_preprocessing COMMAND test_layoutlmv2_preprocessing)
endif()
