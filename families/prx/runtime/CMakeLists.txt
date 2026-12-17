# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_prx SHARED pipeline.cpp plugin.cpp sampling.cpp tokenizer.cpp)
set_source_files_properties(sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_prx PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/runtime/include")
target_link_libraries(trtmc_model_prx PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_prx PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_prx PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
install(TARGETS trtmc_model_prx LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")

if(TRTMC_BUILD_TESTS)
  add_executable(test_prx_host ../tests/host.cpp sampling.cpp tokenizer.cpp)
  target_include_directories(test_prx_host PRIVATE "${PROJECT_SOURCE_DIR}")
  target_link_libraries(test_prx_host PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_prx_host PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_prx_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME prx_host COMMAND test_prx_host)
  add_dependencies(trtmc_model_prx test_prx_host)
endif()
