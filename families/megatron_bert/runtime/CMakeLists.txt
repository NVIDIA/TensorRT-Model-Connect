# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_megatron_bert SHARED plugin.cpp wordpiece_tokenizer.cpp)
target_include_directories(trtmc_model_megatron_bert PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_megatron_bert SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_megatron_bert PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_megatron_bert PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_megatron_bert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_megatron_bert LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES UNICODE-LICENSE.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/megatron_bert)

if(TRTMC_BUILD_TESTS)
  add_executable(test_megatron_bert_wordpiece ../tests/cpp/test_wordpiece.cpp wordpiece_tokenizer.cpp)
  target_include_directories(test_megatron_bert_wordpiece PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_megatron_bert_wordpiece PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME megatron_bert_wordpiece COMMAND test_megatron_bert_wordpiece)
  set_tests_properties(megatron_bert_wordpiece PROPERTIES LABELS cpu TIMEOUT 20)
  foreach(language IN ITEMS c cpp)
    add_executable(test_megatron_bert_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_megatron_bert_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_megatron_bert_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_megatron_bert_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  target_link_libraries(test_megatron_bert_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
