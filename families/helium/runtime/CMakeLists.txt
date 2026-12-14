# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_helium SHARED kv_cache.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_helium PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_helium SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_helium PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_helium PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_helium PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_helium LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/helium)

if(TRTMC_BUILD_TESTS)
  add_executable(test_helium_tokenizer_check ../tests/cpp/tokenizer_check.cpp tokenizer.cpp)
  target_include_directories(test_helium_tokenizer_check PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_helium_tokenizer_check PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  add_executable(test_helium_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_helium_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  add_dependencies(test_helium_tokenizer_check test_helium_sdk_cpp)
  add_test(NAME test_helium_tokenizer_check COMMAND test_helium_tokenizer_check --self-test)
  set_target_properties(test_helium_sdk_cpp test_helium_tokenizer_check PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
