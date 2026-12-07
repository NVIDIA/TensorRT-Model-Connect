# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_fuyu SHARED input.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_fuyu PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
  ${PROJECT_SOURCE_DIR}/core/api/include
)
target_link_libraries(trtmc_model_fuyu PRIVATE trtmc_core nlohmann_json::nlohmann_json CUDA::cudart)
target_compile_options(trtmc_model_fuyu PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_fuyu PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_fuyu LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/fuyu)

if(TRTMC_BUILD_TESTS)
  add_executable(fuyu_input_probe input.cpp tokenizer.cpp ../tests/cpp/input_probe.cpp)
  target_include_directories(fuyu_input_probe PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/api/include
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(fuyu_input_probe PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(fuyu_input_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(fuyu_input_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_custom_target(test_fuyu_input_probe DEPENDS fuyu_input_probe)
  add_test(NAME fuyu_input_probe COMMAND fuyu_input_probe --self-test)
  set_tests_properties(fuyu_input_probe PROPERTIES LABELS "cpu")
endif()
