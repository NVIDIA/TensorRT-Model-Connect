# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_lumina SHARED
  pipeline.cpp
  plugin.cpp
  sampling.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_lumina PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_lumina SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_lumina PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_lumina PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_lumina PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_lumina LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_lumina_sampling
    ${PROJECT_SOURCE_DIR}/families/lumina/tests/cpp/test_sampling.cpp
    sampling.cpp
  )
  target_include_directories(test_lumina_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_lumina_sampling PRIVATE -Wall -Wextra -Wpedantic)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_lumina_sampling PRIVATE -mfma -ffp-contract=fast)
  endif()
  add_test(NAME lumina_sampling COMMAND test_lumina_sampling)
  add_executable(test_lumina_tokenizer
    ${PROJECT_SOURCE_DIR}/families/lumina/tests/cpp/tokenizer_check.cpp
    tokenizer.cpp
  )
  target_include_directories(test_lumina_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_lumina_tokenizer PRIVATE ICU::uc)
  target_compile_options(test_lumina_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_lumina_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_lumina_tokenizer_policy
    ${PROJECT_SOURCE_DIR}/families/lumina/tests/cpp/test_tokenizer_policy.cpp
    tokenizer.cpp
  )
  target_include_directories(test_lumina_tokenizer_policy PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_lumina_tokenizer_policy PRIVATE ICU::uc)
  target_compile_options(test_lumina_tokenizer_policy PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME lumina_tokenizer_policy COMMAND test_lumina_tokenizer_policy)
  # Family proof builds CTest targets against an installed runtime wheel.
  add_dependencies(test_lumina_tokenizer_policy test_lumina_tokenizer)
  add_dependencies(trtmc_model_lumina test_lumina_sampling test_lumina_tokenizer test_lumina_tokenizer_policy)
endif()
