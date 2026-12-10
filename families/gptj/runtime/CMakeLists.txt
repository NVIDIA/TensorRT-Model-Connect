# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_gptj SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_gptj PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_gptj SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_gptj PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_gptj PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_gptj PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_gptj LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(gptj_e2e
    ../tests/cpp/e2e_consumer.cpp ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c bpe_tokenizer.cpp)
  target_include_directories(gptj_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(gptj_e2e PRIVATE trtmc_c trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(gptj_e2e PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(test_gptj_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_gptj_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_gptj_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_gptj_task_contract PRIVATE trtmc_model_gptj trtmc_core)
  target_compile_options(test_gptj_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME gptj_task_contract COMMAND test_gptj_task_contract)
  set_tests_properties(gptj_task_contract PROPERTIES LABELS cpu)
  set_target_properties(gptj_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
