# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_solar_open SHARED pipeline.cpp plugin.cpp bpe.cpp)
target_include_directories(trtmc_model_solar_open PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_solar_open PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_solar_open PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_solar_open PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
install(TARGETS trtmc_model_solar_open LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_solar_open_default_generation
    ${PROJECT_SOURCE_DIR}/families/solar_open/tests/cpp/test_default_generation.cpp)
  target_include_directories(test_solar_open_default_generation PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core)
  target_link_libraries(test_solar_open_default_generation PRIVATE
    trtmc_model_solar_open trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_test(NAME test_solar_open_default_generation COMMAND test_solar_open_default_generation)
  add_executable(solar_open_e2e ${PROJECT_SOURCE_DIR}/families/solar_open/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(solar_open_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  set_target_properties(solar_open_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(solar_open_tokenizer ${PROJECT_SOURCE_DIR}/families/solar_open/tests/cpp/tokenizer_consumer.cpp bpe.cpp)
  target_include_directories(solar_open_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(solar_open_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(solar_open_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
