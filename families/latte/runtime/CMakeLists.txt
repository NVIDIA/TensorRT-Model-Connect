# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_latte SHARED
  pipeline.cpp
  plugin.cpp
  scheduler.cpp
  t5_tokenizer.cpp
  torch_random.cpp
)

# Host scheduler and RNG mirror reference float rounding; disable FMA contraction.
set_source_files_properties(scheduler.cpp torch_random.cpp PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off"
)

target_include_directories(trtmc_model_latte
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_latte SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_latte PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
)
target_compile_options(trtmc_model_latte PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_latte PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_latte
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/latte
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_latte_host
    ${PROJECT_SOURCE_DIR}/families/latte/tests/cpp/test_latte_host.cpp
    scheduler.cpp
    t5_tokenizer.cpp
  )
  target_include_directories(test_latte_host PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_latte_host PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_latte_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME latte_host COMMAND test_latte_host)
  set_tests_properties(latte_host PROPERTIES LABELS "cpu")
  foreach(_language IN ITEMS c cpp)
    add_executable(test_latte_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/latte/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_latte_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_latte_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_latte_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_latte_host test_latte_sdk_c test_latte_sdk_cpp)
endif()
