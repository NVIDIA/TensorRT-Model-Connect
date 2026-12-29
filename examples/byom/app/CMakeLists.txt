# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(trtmc_byom_forecast_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET trtmc::c)
  find_package(trtmc CONFIG REQUIRED COMPONENTS sdk)
endif()

add_executable(forecast_app main.cpp)
target_link_libraries(forecast_app PRIVATE trtmc::c)
target_compile_options(forecast_app PRIVATE
  -Wall -Wextra -Wpedantic -pedantic-errors
)
set_target_properties(forecast_app PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "\$ORIGIN/../lib"
  INSTALL_RPATH_USE_LINK_PATH FALSE
)
