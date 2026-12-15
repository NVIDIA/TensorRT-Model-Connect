# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Host-side decision logic shared by the runtime, the CLI and the probes.
add_library(trtmc_d1_host OBJECT decision.cpp prompt.cpp media.cpp tokenizer.cpp)
target_include_directories(trtmc_d1_host PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_d1_host PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(trtmc_d1_host PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_d1_host PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(trtmc_model_d1 SHARED plugin.cpp $<TARGET_OBJECTS:trtmc_d1_host>)
target_include_directories(trtmc_model_d1 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_d1 PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_d1 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_d1 PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_d1 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

add_library(trtmc_cli_d1 SHARED cli.cpp media_io.cpp $<TARGET_OBJECTS:trtmc_d1_host>)
target_include_directories(trtmc_cli_d1 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_cli_d1 PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_cli_d1 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_d1 PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_cli_d1 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
# Notices of the reproduced upstream code (NOTICE) and of the Unicode tables.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/d1)

if(TRTMC_BUILD_TESTS)
add_executable(d1_record_probe ../tests/record_probe.cpp media_io.cpp $<TARGET_OBJECTS:trtmc_d1_host>)
target_include_directories(d1_record_probe PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(d1_record_probe PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(d1_record_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(d1_task_probe ../tests/task_probe.cpp media_io.cpp $<TARGET_OBJECTS:trtmc_d1_host>)
target_include_directories(d1_task_probe PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(d1_task_probe PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
set_target_properties(d1_task_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")

add_executable(d1_plugin_test ../tests/plugin_test.cpp plugin.cpp $<TARGET_OBJECTS:trtmc_d1_host>)
target_include_directories(d1_plugin_test PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(d1_plugin_test PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
set_target_properties(d1_plugin_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")

# Pytest builds the probe it needs in TRTMC_NATIVE_BUILD_DIR; an explicit family build makes all of them.
add_dependencies(trtmc_model_d1 d1_record_probe d1_task_probe d1_plugin_test)
endif()
