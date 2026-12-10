# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_dac SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_dac PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_dac SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_dac PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_dac PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_dac PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_dac LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(dac_e2e ../tests/cpp/e2e_consumer.cpp ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c)
  target_link_libraries(dac_e2e PRIVATE trtmc_runtime trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(dac_e2e PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(test_dac_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_dac_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_dac_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_dac_task_contract PRIVATE trtmc_model_dac trtmc_core)
  target_compile_options(test_dac_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME dac_task_contract COMMAND test_dac_task_contract)
  set_tests_properties(dac_task_contract PROPERTIES LABELS cpu)
  set_target_properties(dac_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
