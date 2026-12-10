# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_deplot SHARED pipeline.cpp plugin.cpp image_preprocess.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_deplot PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_deplot SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_deplot PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_deplot PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_deplot PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_deplot LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(deplot_e2e ${PROJECT_SOURCE_DIR}/families/deplot/tests/cpp/e2e_consumer.cpp)
  target_include_directories(deplot_e2e PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(deplot_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(deplot_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(deplot_preprocess ${PROJECT_SOURCE_DIR}/families/deplot/tests/cpp/preprocess_consumer.cpp image_preprocess.cpp)
  target_include_directories(deplot_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  set_target_properties(deplot_preprocess PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
