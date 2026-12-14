# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_slanext SHARED image.cpp plugin.cpp)
target_include_directories(trtmc_model_slanext PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_slanext SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_slanext PRIVATE trtmc_core)
target_compile_options(trtmc_model_slanext PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_slanext PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_slanext LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
