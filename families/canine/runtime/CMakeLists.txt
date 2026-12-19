# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_canine SHARED input.cpp plugin.cpp)
target_include_directories(trtmc_model_canine PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_canine SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_canine PRIVATE trtmc_core ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_canine PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_canine PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_canine LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_canine_input
    ${PROJECT_SOURCE_DIR}/families/canine/tests/cpp/test_input.cpp
    input.cpp
  )
  target_include_directories(test_canine_input PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_canine_input PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME canine_input COMMAND test_canine_input)
  set_tests_properties(canine_input PROPERTIES LABELS "cpu")
endif()
