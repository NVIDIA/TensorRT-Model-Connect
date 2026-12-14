# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(inkling2_loop_visual_prod OBJECT native_visual.cpp)
set_target_properties(inkling2_loop_visual_prod PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(inkling2_loop_visual_prod PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(inkling2_loop_visual_prod PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
)
target_compile_options(inkling2_loop_visual_prod PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>"
)

add_library(trtmc_model_inkling2_loop SHARED
  $<TARGET_OBJECTS:inkling2_loop_visual_prod>
  chat_encoder.cpp
  experts.cpp
  native_decoder.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_inkling2_loop PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_model_inkling2_loop PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
)
target_compile_options(trtmc_model_inkling2_loop PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_inkling2_loop PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_inkling2_loop LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/inkling2_loop/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/inkling2_loop)

if(TRTMC_BUILD_TESTS)
  set(_inkling2_loop_tests "${PROJECT_SOURCE_DIR}/families/inkling2_loop/tests")

  add_executable(inkling2_loop_sdk_runner ${_inkling2_loop_tests}/cpp/run_model.cpp)
  target_include_directories(inkling2_loop_sdk_runner PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(inkling2_loop_sdk_runner PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(inkling2_loop_sdk_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_inkling2_loop_host
    ${_inkling2_loop_tests}/cpp/test_host.cpp
    $<TARGET_OBJECTS:inkling2_loop_visual_prod>
    chat_encoder.cpp
    experts.cpp
    native_decoder.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_inkling2_loop_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_inkling2_loop_host PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_inkling2_loop_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_inkling2_loop_host COMMAND test_inkling2_loop_host)
  set_tests_properties(test_inkling2_loop_host PROPERTIES LABELS "cpu")

  # FMA contraction stress test mirroring aarch64 GCC default -ffp-contract=fast.
  add_executable(test_inkling2_loop_host_fma
    ${_inkling2_loop_tests}/cpp/test_host.cpp
    chat_encoder.cpp
    experts.cpp
    native_decoder.cpp
    native_visual.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_inkling2_loop_host_fma PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_inkling2_loop_host_fma PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_inkling2_loop_host_fma PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_inkling2_loop_host_fma PRIVATE -mfma)
  endif()
  add_test(NAME test_inkling2_loop_host_fma COMMAND test_inkling2_loop_host_fma)
  set_tests_properties(test_inkling2_loop_host_fma PROPERTIES LABELS "cpu")

  add_dependencies(trtmc_model_inkling2_loop inkling2_loop_sdk_runner)
  add_dependencies(test_inkling2_loop_host inkling2_loop_sdk_runner)
endif()
