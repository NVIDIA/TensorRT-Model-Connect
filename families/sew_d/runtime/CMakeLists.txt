# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_sew_d SHARED ctc.cpp plugin.cpp)
target_include_directories(trtmc_model_sew_d PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_sew_d SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_sew_d PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_sew_d PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_sew_d PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_sew_d LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_sew_d_ctc
    ctc.cpp
    ${PROJECT_SOURCE_DIR}/families/sew_d/tests/cpp/test_ctc.cpp
  )
  target_include_directories(test_sew_d_ctc PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_sew_d_ctc PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME sew_d_ctc COMMAND test_sew_d_ctc)
endif()
