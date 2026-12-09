# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set_source_files_properties(preprocess.cpp PROPERTIES
  COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>")
add_library(trtmc_model_glpn SHARED plugin.cpp preprocess.cpp)
target_include_directories(trtmc_model_glpn PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_glpn SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_glpn PRIVATE trtmc_core ${TRTMC_CUDART_LIBRARY})
set_target_properties(trtmc_model_glpn PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_glpn LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/glpn)

if(TRTMC_BUILD_TESTS)
  add_executable(test_glpn_preprocess ../tests/test_preprocess.cpp preprocess.cpp)
  target_include_directories(test_glpn_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/core/api/include)
  add_test(NAME glpn_preprocess COMMAND test_glpn_preprocess)
endif()
