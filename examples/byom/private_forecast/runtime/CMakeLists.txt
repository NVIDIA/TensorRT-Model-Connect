# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(trtmc_byom_private_forecast_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET trtmc::trtmc_core)
  find_package(trtmc CONFIG REQUIRED COMPONENTS runtime)
endif()

add_library(trtmc_model_private_forecast SHARED plugin.cpp)
target_link_libraries(trtmc_model_private_forecast PRIVATE trtmc::trtmc_core)
target_compile_options(trtmc_model_private_forecast PRIVATE
  -Wall -Wextra -Wpedantic -pedantic-errors
)
set_target_properties(trtmc_model_private_forecast PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "\$ORIGIN"
  INSTALL_RPATH_USE_LINK_PATH FALSE
)
