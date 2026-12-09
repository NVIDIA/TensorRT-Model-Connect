# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_align SHARED preprocess.cpp plugin.cpp)
target_compile_features(trtmc_model_align PRIVATE cxx_std_20)
target_include_directories(trtmc_model_align PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_align SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_align PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_align PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_align PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_align LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_align_preprocess ../tests/cpp/test_preprocess.cpp preprocess.cpp)
  target_compile_features(test_align_preprocess PRIVATE cxx_std_20)
  target_include_directories(test_align_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_align_preprocess PRIVATE ICU::uc)
  target_compile_options(test_align_preprocess PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME align_preprocess COMMAND test_align_preprocess)
endif()
