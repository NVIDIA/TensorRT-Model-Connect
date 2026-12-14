# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_radio SHARED
  pipeline.cpp
  plugin.cpp
)


target_include_directories(trtmc_model_radio
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_radio SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_radio PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_radio PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_radio PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_radio
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_radio_sdk_c
    ${PROJECT_SOURCE_DIR}/families/radio/tests/sdk_consumer.c
  )
  target_link_libraries(test_radio_sdk_c PRIVATE trtmc_c m)
  target_compile_options(test_radio_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_radio_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_radio_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/radio/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_radio_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_radio_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_radio_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
