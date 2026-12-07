# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_zaya SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_zaya PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_zaya SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_zaya PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_zaya PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_zaya PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_zaya LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/zaya/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/zaya)

if(TRTMC_BUILD_TESTS)
  add_executable(test_zaya_greedy
    ${PROJECT_SOURCE_DIR}/families/zaya/tests/cpp/test_greedy.cpp)
  target_include_directories(test_zaya_greedy PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_zaya_greedy PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_zaya_greedy COMMAND test_zaya_greedy)

  add_executable(test_zaya_unique_json
    ${PROJECT_SOURCE_DIR}/families/zaya/tests/cpp/test_unique_json.cpp)
  target_include_directories(test_zaya_unique_json PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_zaya_unique_json PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_zaya_unique_json PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_zaya_unique_json COMMAND test_zaya_unique_json)

  add_executable(test_zaya_tokenizer
    ${PROJECT_SOURCE_DIR}/families/zaya/tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_zaya_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_zaya_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_zaya_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_zaya_tokenizer COMMAND test_zaya_tokenizer)

  add_executable(zaya_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/zaya/tests/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(zaya_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(zaya_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(zaya_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()
