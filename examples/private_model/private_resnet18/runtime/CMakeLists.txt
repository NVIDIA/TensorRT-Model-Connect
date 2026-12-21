# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_private_resnet18 SHARED plugin.cpp)
target_link_libraries(trtmc_model_private_resnet18 PRIVATE trtmc_core)
target_compile_options(trtmc_model_private_resnet18 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_private_resnet18 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_private_resnet18 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
