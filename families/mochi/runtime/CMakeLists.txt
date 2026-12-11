# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mochi SHARED pipeline.cpp plugin.cpp scheduler.cpp t5_tokenizer.cpp)
set_source_files_properties(scheduler.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_mochi PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_mochi SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mochi PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_mochi PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mochi PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mochi LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/mochi)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mochi_host ${PROJECT_SOURCE_DIR}/families/mochi/tests/cpp/test_mochi_host.cpp scheduler.cpp pipeline.cpp t5_tokenizer.cpp)
  target_include_directories(test_mochi_host PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_mochi_host SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_mochi_host PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_mochi_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_mochi_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME mochi_host COMMAND test_mochi_host)
  set_tests_properties(mochi_host PROPERTIES LABELS "cpu")
  foreach(language IN ITEMS c cpp)
    add_executable(test_mochi_sdk_${language} ${PROJECT_SOURCE_DIR}/families/mochi/tests/sdk_consumer.${language})
    target_link_libraries(test_mochi_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_mochi_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_mochi_sdk_${language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_dependencies(test_mochi_host test_mochi_sdk_${language})
  endforeach()
endif()
