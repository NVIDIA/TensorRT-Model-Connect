# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_vits SHARED pipeline.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_vits PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_vits SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_vits PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_vits PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vits PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_vits LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(vits_e2e ${PROJECT_SOURCE_DIR}/families/vits/tests/cpp/e2e_consumer.cpp)
  target_include_directories(vits_e2e PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(vits_e2e PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(vits_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(vits_tokenizer ${PROJECT_SOURCE_DIR}/families/vits/tests/cpp/tokenizer_consumer.cpp tokenizer.cpp)
  target_include_directories(vits_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(vits_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(vits_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(vits_noise ${PROJECT_SOURCE_DIR}/families/vits/tests/cpp/noise_consumer.cpp)
  target_include_directories(vits_noise PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(vits_noise PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(vits_noise PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
