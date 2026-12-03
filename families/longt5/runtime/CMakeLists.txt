# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_longt5 SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_longt5 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_longt5 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_longt5 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_longt5 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_longt5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_longt5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/longt5
)

if(TRTMC_BUILD_TESTS)
  set(longt5_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests")
  add_executable(test_longt5_runtime_config "${longt5_tests}/cpp/test_longt5_runtime_config.cpp")
  target_include_directories(test_longt5_runtime_config PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_longt5_runtime_config PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME longt5_runtime_config COMMAND test_longt5_runtime_config)
  set_tests_properties(longt5_runtime_config PROPERTIES LABELS cpu)

  add_executable(test_longt5_tokenizer "${longt5_tests}/cpp/tokenizer_consumer.cpp" tokenizer.cpp)
  target_include_directories(test_longt5_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_longt5_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)

  add_executable(test_longt5_sdk_c "${longt5_tests}/sdk_consumer.c")
  add_executable(test_longt5_sdk_cpp "${longt5_tests}/sdk_consumer.cpp")
  foreach(target test_longt5_sdk_c test_longt5_sdk_cpp)
    target_link_libraries(${target} PRIVATE trtmc_c)
  endforeach()
  foreach(target test_longt5_runtime_config test_longt5_tokenizer test_longt5_sdk_c test_longt5_sdk_cpp)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_longt5_runtime_config
    test_longt5_tokenizer test_longt5_sdk_c test_longt5_sdk_cpp
  )
endif()
