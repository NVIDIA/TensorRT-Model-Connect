# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PERSIMMON_SENTENCEPIECE REQUIRED sentencepiece=0.2.0)
pkg_get_variable(PERSIMMON_SENTENCEPIECE_INCLUDE_DIR sentencepiece includedir)
pkg_get_variable(PERSIMMON_SENTENCEPIECE_LIBDIR sentencepiece libdir)
find_library(PERSIMMON_SENTENCEPIECE_LIBRARY NAMES sentencepiece
  HINTS "${PERSIMMON_SENTENCEPIECE_LIBDIR}" NO_DEFAULT_PATH REQUIRED)

add_library(trtmc_model_persimmon SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_persimmon PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
  ${PERSIMMON_SENTENCEPIECE_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_persimmon PRIVATE
  trtmc_core nlohmann_json::nlohmann_json CUDA::cudart ICU::uc ${PERSIMMON_SENTENCEPIECE_LIBRARY}
)
target_compile_options(trtmc_model_persimmon PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_persimmon PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
install(TARGETS trtmc_model_persimmon LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  foreach(language IN ITEMS c cpp)
    add_executable(test_persimmon_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_persimmon_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_persimmon_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_persimmon_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  target_link_libraries(test_persimmon_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)
  find_library(PERSIMMON_SENTENCEPIECE_TRAIN_LIBRARY NAMES sentencepiece_train
    HINTS "${PERSIMMON_SENTENCEPIECE_LIBDIR}" NO_DEFAULT_PATH REQUIRED)
  add_executable(test_persimmon_tokenizer_probe ../tests/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(test_persimmon_tokenizer_probe PRIVATE
    ${PROJECT_SOURCE_DIR} ${PERSIMMON_SENTENCEPIECE_INCLUDE_DIR})
  target_link_libraries(test_persimmon_tokenizer_probe PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ${PERSIMMON_SENTENCEPIECE_LIBRARY}
    ${PERSIMMON_SENTENCEPIECE_TRAIN_LIBRARY})
  target_compile_options(test_persimmon_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_persimmon_tokenizer_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_persimmon_tokenizer_probe
    COMMAND test_persimmon_tokenizer_probe --self-test)
  add_dependencies(test_persimmon_sdk_cpp test_persimmon_sdk_c test_persimmon_tokenizer_probe)
endif()
