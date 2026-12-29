# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(trtmc_byom_example LANGUAGES CXX)

find_package(trtmc CONFIG REQUIRED COMPONENTS sdk runtime)

set(BYOM_DEPLOY_DIR "${CMAKE_BINARY_DIR}/deploy" CACHE PATH
    "Output directory for the staged native runtime closure (bin/ and lib/)")
if(NOT BYOM_DEPLOY_DIR)
  message(FATAL_ERROR "BYOM_DEPLOY_DIR must not be empty")
endif()

add_subdirectory(private_forecast/runtime)
add_subdirectory(app)

add_custom_target(stage_runtime
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BYOM_DEPLOY_DIR}/bin" "${BYOM_DEPLOY_DIR}/lib"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:forecast_app> "${BYOM_DEPLOY_DIR}/bin/"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:trtmc::c>
    "${BYOM_DEPLOY_DIR}/lib/$<TARGET_SONAME_FILE_NAME:trtmc::c>"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:trtmc_model_private_forecast>
    $<TARGET_FILE:trtmc::trtmc_core>
    $<TARGET_FILE:trtmc::trtmc_runtime>
    "$<TARGET_FILE_DIR:trtmc::trtmc_core>/libtrtmc_backend_trt.so"
    "${BYOM_DEPLOY_DIR}/lib/"
  DEPENDS forecast_app trtmc_model_private_forecast
  COMMENT "Staging pure-native BYOM runtime closure into ${BYOM_DEPLOY_DIR}"
  VERBATIM
)
