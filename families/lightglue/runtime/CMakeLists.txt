# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_lightglue SHARED plugin.cpp)
target_link_libraries(trtmc_model_lightglue PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_features(trtmc_model_lightglue PRIVATE cxx_std_20)
target_compile_options(trtmc_model_lightglue PRIVATE -Wall -Wextra -Wpedantic -Werror)
set_target_properties(trtmc_model_lightglue PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_lightglue LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_lightglue_runtime ../tests/cpp/run_matching.cpp)
  target_include_directories(test_lightglue_runtime SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/stb")
  target_link_libraries(test_lightglue_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_lightglue_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_lightglue_matching ../tests/cpp/test_matching.cpp)
  target_include_directories(test_lightglue_matching PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/runtime/include")
  target_compile_features(test_lightglue_matching PRIVATE cxx_std_20)
  target_compile_options(test_lightglue_matching PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME lightglue_matching COMMAND test_lightglue_matching)
  set_tests_properties(lightglue_matching PROPERTIES LABELS cpu)
endif()
