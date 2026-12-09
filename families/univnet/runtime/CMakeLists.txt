# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_univnet SHARED plugin.cpp)
target_include_directories(trtmc_model_univnet PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_univnet SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_univnet PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_univnet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_univnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_univnet LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

add_library(trtmc_cli_univnet SHARED cli.cpp)
target_include_directories(trtmc_cli_univnet PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_cli_univnet PRIVATE trtmc_c trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_cli_univnet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_univnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_cli_univnet LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_univnet_atomic_wave ${CMAKE_CURRENT_LIST_DIR}/../tests/cpp/test_atomic_wave.cpp)
  target_include_directories(test_univnet_atomic_wave PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_compile_options(test_univnet_atomic_wave PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(trtmc_model_univnet test_univnet_atomic_wave)
  add_test(NAME univnet_atomic_wave COMMAND test_univnet_atomic_wave)
  set_tests_properties(univnet_atomic_wave PROPERTIES LABELS cpu)
endif()
