# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_mimo_v2_flash SHARED pipeline.cpp plugin.cpp bpe.cpp)
target_include_directories(trtmc_model_mimo_v2_flash PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_mimo_v2_flash PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_mimo_v2_flash PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mimo_v2_flash PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
install(TARGETS trtmc_model_mimo_v2_flash LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(mimo_v2_flash_e2e ${PROJECT_SOURCE_DIR}/families/mimo_v2_flash/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(mimo_v2_flash_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  set_target_properties(mimo_v2_flash_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(mimo_v2_flash_tokenizer ${PROJECT_SOURCE_DIR}/families/mimo_v2_flash/tests/cpp/tokenizer_consumer.cpp bpe.cpp)
  target_include_directories(mimo_v2_flash_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(mimo_v2_flash_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(mimo_v2_flash_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
