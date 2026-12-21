# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_efficientloftr SHARED plugin.cpp)
target_link_libraries(trtmc_model_efficientloftr PRIVATE trtmc_core)
target_compile_features(trtmc_model_efficientloftr PRIVATE cxx_std_20)
target_compile_options(trtmc_model_efficientloftr PRIVATE -Wall -Wextra -Wpedantic -Werror)
set_target_properties(trtmc_model_efficientloftr PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_efficientloftr LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_subdirectory(../tests/cpp "${CMAKE_CURRENT_BINARY_DIR}/tests")
endif()
