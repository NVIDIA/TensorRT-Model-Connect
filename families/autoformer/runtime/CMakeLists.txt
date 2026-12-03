# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_autoformer SHARED plugin.cpp)
target_include_directories(trtmc_model_autoformer PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_autoformer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_autoformer PRIVATE trtmc_core nlohmann_json::nlohmann_json)
set_target_properties(trtmc_model_autoformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_autoformer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  foreach(_language IN ITEMS c cpp)
    add_executable(test_autoformer_sdk_${_language} ../tests/sdk_consumer.${_language})
    target_link_libraries(test_autoformer_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_autoformer_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_autoformer_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_executable(test_autoformer_forecast_input ../tests/cpp_forecast_input.cpp)
  target_include_directories(test_autoformer_forecast_input PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  add_test(NAME autoformer_forecast_input COMMAND test_autoformer_forecast_input)
  set_tests_properties(autoformer_forecast_input PROPERTIES LABELS cpu)
endif()
