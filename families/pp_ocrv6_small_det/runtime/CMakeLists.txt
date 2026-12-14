# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_path(TRTMC_OCRV6_SMALL_DET_OPENCV_INCLUDE opencv2/imgproc.hpp PATH_SUFFIXES opencv4)
find_library(TRTMC_OCRV6_SMALL_DET_OPENCV_CORE NAMES opencv_core)
find_library(TRTMC_OCRV6_SMALL_DET_OPENCV_IMGPROC NAMES opencv_imgproc)
if(NOT TRTMC_OCRV6_SMALL_DET_OPENCV_INCLUDE OR NOT TRTMC_OCRV6_SMALL_DET_OPENCV_CORE OR
   NOT TRTMC_OCRV6_SMALL_DET_OPENCV_IMGPROC)
  message(STATUS "Skipping pp_ocrv6_small_det: install OpenCV core and imgproc development packages")
  return()
endif()

add_library(trtmc_model_pp_ocrv6_small_det SHARED detector.cpp plugin.cpp)
target_include_directories(trtmc_model_pp_ocrv6_small_det PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pp_ocrv6_small_det SYSTEM PRIVATE
  ${TRTMC_OCRV6_SMALL_DET_OPENCV_INCLUDE})
target_link_libraries(trtmc_model_pp_ocrv6_small_det PRIVATE
  trtmc_core ${TRTMC_OCRV6_SMALL_DET_OPENCV_CORE} ${TRTMC_OCRV6_SMALL_DET_OPENCV_IMGPROC})
target_compile_options(trtmc_model_pp_ocrv6_small_det PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_ocrv6_small_det PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pp_ocrv6_small_det
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime)
install(FILES ../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/pp_ocrv6_small_det COMPONENT runtime)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_ocrv6_small_det ../tests/cpp/test_detector.cpp detector.cpp)
  target_include_directories(test_pp_ocrv6_small_det PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_pp_ocrv6_small_det SYSTEM PRIVATE
    ${TRTMC_OCRV6_SMALL_DET_OPENCV_INCLUDE})
  target_link_libraries(test_pp_ocrv6_small_det PRIVATE
    ${TRTMC_OCRV6_SMALL_DET_OPENCV_CORE} ${TRTMC_OCRV6_SMALL_DET_OPENCV_IMGPROC})
  add_test(NAME test_pp_ocrv6_small_det COMMAND test_pp_ocrv6_small_det)
endif()
