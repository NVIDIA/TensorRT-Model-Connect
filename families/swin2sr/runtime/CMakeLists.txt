# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_swin2sr SHARED contract.cpp image.cpp plugin.cpp)
target_include_directories(trtmc_model_swin2sr PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_swin2sr SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_swin2sr PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_swin2sr PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_swin2sr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_swin2sr LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_swin2sr_image ../tests/cpp/test_image.cpp contract.cpp image.cpp)
  target_include_directories(test_swin2sr_image PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_swin2sr_image PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_swin2sr_image PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME swin2sr_image COMMAND test_swin2sr_image)
  set_tests_properties(swin2sr_image PROPERTIES LABELS "cpu")
endif()
