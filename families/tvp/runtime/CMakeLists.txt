# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_tvp SHARED plugin.cpp preprocess.cpp wordpiece_tokenizer.cpp)
target_include_directories(trtmc_model_tvp PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_tvp PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_tvp PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_tvp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_tvp LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES UNICODE-LICENSE.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/tvp)

if(TRTMC_BUILD_TESTS)
  add_executable(test_tvp_task ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/test_task.cpp)
  target_link_libraries(test_tvp_task PRIVATE trtmc_c trtmc_model_tvp nlohmann_json::nlohmann_json)
  target_compile_options(test_tvp_task PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_tvp_task trtmc_model_tvp trtmc_backend_trt)
  add_test(NAME test_tvp_task COMMAND test_tvp_task)
  set_tests_properties(test_tvp_task PROPERTIES LABELS cpu)
endif()
