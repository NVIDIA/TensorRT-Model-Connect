# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set_source_files_properties(media.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
add_library(trtmc_model_ernie4_5_vl_moe SHARED media.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_ernie4_5_vl_moe PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ernie4_5_vl_moe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ernie4_5_vl_moe PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ernie4_5_vl_moe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ernie4_5_vl_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ernie4_5_vl_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

add_library(trtmc_cli_ernie4_5_vl_moe SHARED cli.cpp)
target_include_directories(trtmc_cli_ernie4_5_vl_moe PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_cli_ernie4_5_vl_moe SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
target_link_libraries(trtmc_cli_ernie4_5_vl_moe PRIVATE trtmc_c trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_cli_ernie4_5_vl_moe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_ernie4_5_vl_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_cli_ernie4_5_vl_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ernie4_5_vl_moe)

if(TRTMC_BUILD_TESTS)
  set(ernie_vl_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp")
  add_executable(test_ernie_vl_positions ${ernie_vl_tests}/test_positions.cpp)
  target_include_directories(test_ernie_vl_positions PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_ernie_vl_positions COMMAND test_ernie_vl_positions)

  add_executable(test_ernie_vl_media ${ernie_vl_tests}/test_media.cpp media.cpp)
  target_include_directories(test_ernie_vl_media PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME test_ernie_vl_media COMMAND test_ernie_vl_media)

  add_executable(ernie_vl_tokenizer_probe ${ernie_vl_tests}/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(ernie_vl_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(ernie_vl_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json)

  add_executable(test_ernie4_5_vl_moe_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_ernie4_5_vl_moe_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  add_dependencies(trtmc_model_ernie4_5_vl_moe ernie_vl_tokenizer_probe test_ernie4_5_vl_moe_sdk_cpp)
endif()
