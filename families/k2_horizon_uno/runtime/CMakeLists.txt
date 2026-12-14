# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_k2_horizon_uno SHARED
  algorithm.cpp
  bpe_tokenizer.cpp
  chat_template.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_k2_horizon_uno
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_k2_horizon_uno SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_k2_horizon_uno PRIVATE
  trtmc_core
  ICU::uc
  ICU::i18n
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_k2_horizon_uno PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_k2_horizon_uno PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_k2_horizon_uno
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_k2_horizon_uno_sdk ../tests/cpp/sdk_consumer.c ../tests/cpp/sdk_consumer.cpp)
  target_link_libraries(test_k2_horizon_uno_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_k2_horizon_uno_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_k2_horizon_uno_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_k2_horizon_uno_task_contract ../tests/cpp/test_task_contract.cpp ../tests/cpp/task_host_cuda.cpp)
  target_include_directories(test_k2_horizon_uno_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_k2_horizon_uno_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_k2_horizon_uno_task_contract PRIVATE trtmc_model_k2_horizon_uno trtmc_core)
  target_compile_options(test_k2_horizon_uno_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_k2_horizon_uno_task_contract PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_k2_horizon_uno_task_contract test_k2_horizon_uno_sdk)
  add_test(NAME k2_horizon_uno_task_contract COMMAND test_k2_horizon_uno_task_contract)
  set_tests_properties(k2_horizon_uno_task_contract PROPERTIES LABELS cpu)
  foreach(test_name IN ITEMS
      test_k2_horizon_uno_algorithm
      test_k2_horizon_uno_chat_template
      test_k2_horizon_uno_runtime_config
  )
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/k2_horizon_uno/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_name} PRIVATE
      trtmc_model_k2_horizon_uno
      trtmc_core
      ${TRTMC_CUDART_LIBRARY}
    )
    target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${test_name} COMMAND ${test_name})
    set_tests_properties(${test_name} PROPERTIES LABELS cpu)
  endforeach()
endif()
