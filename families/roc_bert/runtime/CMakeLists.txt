# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU 72.0 REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_roc_bert SHARED
  tokenizer.cpp
  pipeline.cpp
  plugin.cpp
)
target_include_directories(trtmc_model_roc_bert PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_roc_bert SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_roc_bert PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_roc_bert PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_roc_bert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_roc_bert LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/roc_bert/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/roc_bert
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_roc_bert_tokenizer
    ${PROJECT_SOURCE_DIR}/families/roc_bert/tests/cpp/test_tokenizer.cpp
    tokenizer.cpp
  )
  target_include_directories(test_roc_bert_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_roc_bert_tokenizer PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_roc_bert_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_roc_bert_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_roc_bert_tokenizer COMMAND test_roc_bert_tokenizer)
  set_tests_properties(test_roc_bert_tokenizer PROPERTIES LABELS "cpu")

  add_executable(test_roc_bert_pipeline
    ${PROJECT_SOURCE_DIR}/families/roc_bert/tests/cpp/test_pipeline.cpp
    tokenizer.cpp
    pipeline.cpp
  )
  target_include_directories(test_roc_bert_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_roc_bert_pipeline SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_roc_bert_pipeline PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_roc_bert_pipeline PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_roc_bert_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_roc_bert_pipeline COMMAND test_roc_bert_pipeline)
  set_tests_properties(test_roc_bert_pipeline PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_roc_bert_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/roc_bert/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_roc_bert_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_roc_bert_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_roc_bert_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(trtmc_model_roc_bert test_roc_bert_sdk_c test_roc_bert_sdk_cpp)
endif()
