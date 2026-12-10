# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_flex_olmo SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_flex_olmo PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_flex_olmo SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_flex_olmo PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_flex_olmo PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_flex_olmo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_flex_olmo LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(flex_olmo_e2e ../tests/cpp/e2e_consumer.cpp tokenizer.cpp)
  target_include_directories(flex_olmo_e2e PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(flex_olmo_e2e PRIVATE
    trtmc_c nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_executable(flex_olmo_tokenizer ../tests/cpp/tokenizer_consumer.cpp tokenizer.cpp)
  target_include_directories(flex_olmo_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(flex_olmo_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(flex_olmo_e2e flex_olmo_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
