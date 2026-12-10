# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pp_lcnet SHARED plugin.cpp preprocess.cpp)
target_include_directories(trtmc_model_pp_lcnet PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_pp_lcnet SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pp_lcnet PRIVATE trtmc_core ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pp_lcnet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_lcnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_pp_lcnet LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${PROJECT_SOURCE_DIR}/families/pp_lcnet/NOTICE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/pp_lcnet"
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_lcnet_preprocess ../tests/cpp/test_preprocess.cpp preprocess.cpp)
  target_include_directories(test_pp_lcnet_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_pp_lcnet_preprocess PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME pp_lcnet_preprocess COMMAND test_pp_lcnet_preprocess)
  set_tests_properties(pp_lcnet_preprocess PROPERTIES LABELS cpu)
endif()
