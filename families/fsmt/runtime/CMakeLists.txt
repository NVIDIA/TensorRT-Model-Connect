# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_fsmt SHARED plugin.cpp search.cpp tokenizer.cpp)
target_include_directories(trtmc_model_fsmt PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_fsmt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_fsmt PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_fsmt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_fsmt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_fsmt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/fsmt
)

if(TRTMC_BUILD_TESTS)
  set(fsmt_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests")
  add_executable(test_fsmt_search "${fsmt_tests}/cpp/test_search.cpp" search.cpp)
  target_include_directories(test_fsmt_search PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_fsmt_search PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME fsmt_search COMMAND test_fsmt_search)
  set_tests_properties(fsmt_search PROPERTIES LABELS cpu)

  add_executable(test_fsmt_tokenizer "${fsmt_tests}/cpp/tokenizer_consumer.cpp" tokenizer.cpp)
  target_include_directories(test_fsmt_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_fsmt_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)

  add_executable(test_fsmt_sdk "${fsmt_tests}/cpp/sdk_consumer.cpp")
  target_link_libraries(test_fsmt_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_fsmt_tokenizer test_fsmt_sdk PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_dependencies(test_fsmt_search test_fsmt_tokenizer test_fsmt_sdk)
endif()
