# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_seggpt SHARED image_ops.cpp plugin.cpp)
target_include_directories(trtmc_model_seggpt PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_model_seggpt PRIVATE trtmc_core)
target_compile_options(trtmc_model_seggpt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_seggpt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_seggpt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/seggpt/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/seggpt
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_seggpt_image_ops image_ops.cpp ../tests/cpp/test_image_ops.cpp)
  target_include_directories(test_seggpt_image_ops PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_seggpt_image_ops PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME seggpt_image_ops COMMAND test_seggpt_image_ops)
  set_tests_properties(seggpt_image_ops PROPERTIES LABELS "cpu")

  add_executable(test_seggpt_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_seggpt_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_seggpt_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_seggpt_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
