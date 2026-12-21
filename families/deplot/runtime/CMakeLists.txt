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
  add_executable(test_deplot_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_deplot_task_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_deplot_task_contract PRIVATE trtmc_model_deplot trtmc_core)
  add_test(NAME deplot_task_contract COMMAND test_deplot_task_contract)
  set_tests_properties(deplot_task_contract PROPERTIES LABELS cpu)

  add_executable(test_deplot_sdk_cpp ../tests/sdk_consumer.cpp ../tests/cpp/sdk_c.c)
  target_link_libraries(test_deplot_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_deplot_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(deplot_preprocess ${PROJECT_SOURCE_DIR}/families/deplot/tests/cpp/preprocess_consumer.cpp image_preprocess.cpp)
  target_include_directories(deplot_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  set_target_properties(deplot_preprocess PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
