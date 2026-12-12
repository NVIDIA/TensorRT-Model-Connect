# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_depth_pro SHARED geometry.cpp plugin.cpp)
target_include_directories(trtmc_model_depth_pro PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_depth_pro SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_depth_pro PRIVATE trtmc_core ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_depth_pro PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_depth_pro PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_depth_pro LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_depth_pro_geometry
    "${PROJECT_SOURCE_DIR}/families/depth_pro/tests/cpp/test_geometry.cpp"
    geometry.cpp
  )
  target_include_directories(test_depth_pro_geometry PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_depth_pro_geometry PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME depth_pro_geometry COMMAND test_depth_pro_geometry)
endif()
