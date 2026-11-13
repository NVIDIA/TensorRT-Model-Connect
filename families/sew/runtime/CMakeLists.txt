# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_sew SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_sew PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_sew SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_sew PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_sew PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_sew PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_sew LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_sew_sdk_cpp ${PROJECT_SOURCE_DIR}/families/sew/tests/sdk_consumer.cpp)
  target_link_libraries(test_sew_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sew_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_sew_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_sew_normalization ${PROJECT_SOURCE_DIR}/families/sew/tests/cpp/test_normalization.cpp)
  target_include_directories(test_sew_normalization PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_sew_normalization PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME sew_normalization COMMAND test_sew_normalization)
  set_tests_properties(sew_normalization PROPERTIES LABELS "cpu")
endif()
