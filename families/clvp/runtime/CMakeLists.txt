# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_clvp SHARED pipeline.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_clvp PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_clvp SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_clvp PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_clvp PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_clvp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_clvp LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/clvp)

if(TRTMC_BUILD_TESTS)
  foreach(language IN ITEMS c cpp)
    add_executable(test_clvp_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_clvp_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_clvp_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_clvp_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_executable(test_clvp_bundle_json ../tests/cpp/test_bundle_json.cpp)
  target_include_directories(test_clvp_bundle_json PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_clvp_bundle_json PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_clvp_bundle_json PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_clvp_bundle_json COMMAND test_clvp_bundle_json)
  add_executable(test_clvp_tokenizer ../tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_clvp_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_clvp_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_clvp_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_clvp_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_clvp_tokenizer COMMAND test_clvp_tokenizer)
  add_executable(test_clvp_ddim ../tests/cpp/test_ddim.cpp)
  target_include_directories(test_clvp_ddim PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_clvp_ddim PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_clvp_ddim COMMAND test_clvp_ddim)
  add_executable(test_clvp_generation ../tests/cpp/test_generation.cpp)
  target_include_directories(test_clvp_generation PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_clvp_generation PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_clvp_generation COMMAND test_clvp_generation)
endif()
