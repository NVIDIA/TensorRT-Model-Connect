# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_falcon_mamba SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_falcon_mamba PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_falcon_mamba SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_falcon_mamba PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_falcon_mamba PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_falcon_mamba PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_falcon_mamba LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_falcon_mamba_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_falcon_mamba_task_contract PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_falcon_mamba_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_falcon_mamba_task_contract PRIVATE trtmc_model_falcon_mamba trtmc_core)
  target_compile_options(test_falcon_mamba_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME falcon_mamba_task_contract COMMAND test_falcon_mamba_task_contract)
  set_tests_properties(falcon_mamba_task_contract PROPERTIES LABELS cpu)
  add_executable(falcon_mamba_sdk_c ../tests/cpp/sdk_consumer.c)
  target_link_libraries(falcon_mamba_sdk_c PRIVATE trtmc_c)
  target_compile_options(falcon_mamba_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(falcon_mamba_sdk_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(falcon_mamba_e2e
    ${PROJECT_SOURCE_DIR}/families/falcon_mamba/tests/cpp/e2e_consumer.cpp
    ../tests/cpp/tokenizer_fixture.cpp bpe_tokenizer.cpp)
  target_include_directories(falcon_mamba_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(falcon_mamba_e2e PRIVATE trtmc_c trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_dependencies(falcon_mamba_e2e falcon_mamba_sdk_c)
  set_target_properties(falcon_mamba_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
