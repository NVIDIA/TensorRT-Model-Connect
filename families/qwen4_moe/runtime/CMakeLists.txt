# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

set_source_files_properties(native_visual.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

add_library(trtmc_model_qwen4_moe SHARED
  chat_encoder.cpp
  experts.cpp
  lexical_table.cpp
  dflash_session.cpp
  mtp_session.cpp
  native_decoder.cpp
  native_visual.cpp
  ngram.cpp
  plugin.cpp
  positions.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_qwen4_moe SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_include_directories(trtmc_model_qwen4_moe PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_model_qwen4_moe PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
)
target_compile_options(trtmc_model_qwen4_moe PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_qwen4_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_qwen4_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/qwen4_moe/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/qwen4_moe)

if(TRTMC_BUILD_TESTS)
  set(_qwen4_moe_tests "${PROJECT_SOURCE_DIR}/families/qwen4_moe/tests")

  add_executable(qwen4_moe_sdk_runner ${_qwen4_moe_tests}/cpp/run_model.cpp)
  target_include_directories(qwen4_moe_sdk_runner PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(qwen4_moe_sdk_runner PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(qwen4_moe_sdk_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_qwen4_moe_host
    ${_qwen4_moe_tests}/cpp/test_host.cpp
    chat_encoder.cpp
    lexical_table.cpp
    native_visual.cpp
    ngram.cpp
    positions.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_qwen4_moe_host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_include_directories(test_qwen4_moe_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_qwen4_moe_host PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_qwen4_moe_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_qwen4_moe_host COMMAND test_qwen4_moe_host)
  set_tests_properties(test_qwen4_moe_host PROPERTIES LABELS "cpu")

  # FMA contraction stress test mirroring aarch64 GCC default -ffp-contract=fast.
  add_executable(test_qwen4_moe_host_fma
    ${_qwen4_moe_tests}/cpp/test_host.cpp
    chat_encoder.cpp
    lexical_table.cpp
    native_visual.cpp
    ngram.cpp
    positions.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_qwen4_moe_host_fma SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_include_directories(test_qwen4_moe_host_fma PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_qwen4_moe_host_fma PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_qwen4_moe_host_fma PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_qwen4_moe_host_fma PRIVATE -mfma)
  endif()
  add_test(NAME test_qwen4_moe_host_fma COMMAND test_qwen4_moe_host_fma)
  set_tests_properties(test_qwen4_moe_host_fma PROPERTIES LABELS "cpu")

  add_dependencies(trtmc_model_qwen4_moe qwen4_moe_sdk_runner)
  add_dependencies(test_qwen4_moe_host qwen4_moe_sdk_runner)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/edge_llm/Adapter.cmake)
