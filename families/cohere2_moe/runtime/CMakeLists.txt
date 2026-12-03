# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_cohere2_moe SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_cohere2_moe PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_cohere2_moe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_cohere2_moe PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_cohere2_moe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_cohere2_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_cohere2_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_cohere2_moe_greedy
    ${PROJECT_SOURCE_DIR}/families/cohere2_moe/tests/cpp/test_greedy.cpp)
  target_include_directories(test_cohere2_moe_greedy PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_cohere2_moe_greedy COMMAND test_cohere2_moe_greedy)
  add_executable(test_cohere2_moe_unique_json
    ${PROJECT_SOURCE_DIR}/families/cohere2_moe/tests/cpp/test_unique_json.cpp)
  target_include_directories(test_cohere2_moe_unique_json PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_cohere2_moe_unique_json PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_cohere2_moe_unique_json COMMAND test_cohere2_moe_unique_json)
  add_executable(test_cohere2_moe_tokenizer
    ${PROJECT_SOURCE_DIR}/families/cohere2_moe/tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_cohere2_moe_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_cohere2_moe_tokenizer PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_test(NAME test_cohere2_moe_tokenizer COMMAND test_cohere2_moe_tokenizer)
  add_executable(cohere2_moe_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/cohere2_moe/tests/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(cohere2_moe_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(cohere2_moe_tokenizer_probe PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(cohere2_moe_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()
