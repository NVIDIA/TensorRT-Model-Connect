# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU COMPONENTS uc i18n QUIET)
find_path(TRTMC_COSMOS_TRANSFER_OPENCV_INCLUDE opencv2/imgproc.hpp PATH_SUFFIXES opencv4)
find_library(TRTMC_COSMOS_TRANSFER_OPENCV_CORE NAMES opencv_core)
find_library(TRTMC_COSMOS_TRANSFER_OPENCV_IMGPROC NAMES opencv_imgproc)
if(NOT ICU_FOUND OR NOT TRTMC_COSMOS_TRANSFER_OPENCV_INCLUDE OR
   NOT TRTMC_COSMOS_TRANSFER_OPENCV_CORE OR NOT TRTMC_COSMOS_TRANSFER_OPENCV_IMGPROC)
  set(_cosmos_dependencies "Cosmos Transfer2.5 requires ICU and OpenCV core/imgproc development packages")
  if(NOT "*" IN_LIST TRTMC_BUILD_FAMILIES)
    message(FATAL_ERROR "${_cosmos_dependencies}")
  endif()
  message(STATUS "Skipping cosmos2_5: ${_cosmos_dependencies}")
  add_custom_target(trtmc_model_cosmos2_5
    COMMAND ${CMAKE_COMMAND} -E echo "${_cosmos_dependencies}"
    COMMAND ${CMAKE_COMMAND} -E false
    VERBATIM)
  return()
endif()

add_library(trtmc_model_cosmos2_5 SHARED
  blocklist.cpp
  edge_video.cpp
  face_guard.cpp
  pipeline.cpp
  plugin.cpp
  prompt_guard.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_cosmos2_5 PRIVATE
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_cosmos2_5 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${TRTMC_COSMOS_TRANSFER_OPENCV_INCLUDE}
)
target_link_libraries(trtmc_model_cosmos2_5 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
  ${TRTMC_COSMOS_TRANSFER_OPENCV_CORE}
  ${TRTMC_COSMOS_TRANSFER_OPENCV_IMGPROC}
)
target_compile_features(trtmc_model_cosmos2_5 PUBLIC cxx_std_20)
target_compile_options(trtmc_model_cosmos2_5 PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
set_target_properties(trtmc_model_cosmos2_5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_cosmos2_5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_cosmos2_5_sdk_cpp ../tests/sdk_consumer.cpp)
  add_subdirectory("../tests" "${CMAKE_CURRENT_BINARY_DIR}/tests")
endif()
