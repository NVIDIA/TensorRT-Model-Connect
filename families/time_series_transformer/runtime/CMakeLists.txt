# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_time_series_transformer SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_time_series_transformer PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_model_time_series_transformer PRIVATE trtmc_core)
target_compile_options(trtmc_model_time_series_transformer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_time_series_transformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
install(TARGETS trtmc_model_time_series_transformer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_time_series_transformer_preprocess ../tests/cpp/test_preprocess.cpp)
  target_include_directories(test_time_series_transformer_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME time_series_transformer_preprocess COMMAND test_time_series_transformer_preprocess)
  set_tests_properties(time_series_transformer_preprocess PROPERTIES LABELS cpu)
endif()
