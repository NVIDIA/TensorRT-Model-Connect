# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_hunyuandit SHARED
  pipeline.cpp
  plugin.cpp
  scheduler.cpp
  t5_tokenizer.cpp
  wordpiece_tokenizer.cpp
)
target_include_directories(trtmc_model_hunyuandit PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_hunyuandit SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_hunyuandit PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_hunyuandit PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_hunyuandit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_hunyuandit LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_hunyuandit_scheduler
    ${PROJECT_SOURCE_DIR}/families/hunyuandit/tests/cpp/test_scheduler.cpp
    scheduler.cpp
  )
  target_include_directories(test_hunyuandit_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_hunyuandit_scheduler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME hunyuandit_scheduler COMMAND test_hunyuandit_scheduler)
  add_executable(test_hunyuandit_tokenize
    ${PROJECT_SOURCE_DIR}/families/hunyuandit/tests/cpp/tokenize.cpp
    wordpiece_tokenizer.cpp
    t5_tokenizer.cpp
  )
  target_include_directories(test_hunyuandit_tokenize PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_hunyuandit_tokenize PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_hunyuandit_tokenize PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_hunyuandit_tokenize PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # Family CI builds the CTest target before the E2E tokenizer parity check.
  add_dependencies(test_hunyuandit_scheduler test_hunyuandit_tokenize)
  add_dependencies(trtmc_model_hunyuandit test_hunyuandit_tokenize)
endif()
