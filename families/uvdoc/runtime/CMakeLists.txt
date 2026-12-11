# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_uvdoc SHARED pipeline.cpp plugin.cpp geometry.cpp)
target_include_directories(trtmc_model_uvdoc PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_uvdoc SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_uvdoc PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_uvdoc PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_uvdoc PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_uvdoc LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_uvdoc_sdk_cpp ${PROJECT_SOURCE_DIR}/families/uvdoc/tests/sdk_consumer.cpp)
  target_link_libraries(test_uvdoc_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_uvdoc_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_uvdoc_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_uvdoc_geometry ${PROJECT_SOURCE_DIR}/families/uvdoc/tests/cpp/test_geometry.cpp geometry.cpp)
  target_include_directories(test_uvdoc_geometry PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_uvdoc_geometry PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME uvdoc_geometry COMMAND test_uvdoc_geometry)
  set_tests_properties(uvdoc_geometry PROPERTIES LABELS "cpu")
endif()
