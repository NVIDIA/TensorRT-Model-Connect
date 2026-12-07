# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_tapas SHARED plugin.cpp table.cpp wordpiece_tokenizer.cpp)
target_include_directories(trtmc_model_tapas PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_tapas SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_tapas PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_tapas PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_tapas PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_tapas LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_tapas_table table.cpp wordpiece_tokenizer.cpp ../tests/cpp/test_table.cpp)
  target_include_directories(test_tapas_table PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_tapas_table PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_tapas_table PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME tapas_table COMMAND test_tapas_table)
  set_tests_properties(tapas_table PROPERTIES LABELS "cpu")
  foreach(_language IN ITEMS c cpp)
    add_executable(test_tapas_sdk_${_language} ../tests/sdk_consumer.${_language})
    target_link_libraries(test_tapas_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_tapas_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_tapas_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_dependencies(test_tapas_table test_tapas_sdk_${_language})
  endforeach()
  add_dependencies(trtmc_model_tapas test_tapas_table)
endif()
