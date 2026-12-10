# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pp_ocrv6_tiny_rec SHARED plugin.cpp recognition.cpp)
target_include_directories(trtmc_model_pp_ocrv6_tiny_rec PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pp_ocrv6_tiny_rec SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pp_ocrv6_tiny_rec PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_pp_ocrv6_tiny_rec PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_ocrv6_tiny_rec PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pp_ocrv6_tiny_rec
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime)
install(FILES ../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/pp_ocrv6_tiny_rec COMPONENT runtime)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_ocrv6_tiny_rec ../tests/cpp/test_recognition.cpp recognition.cpp)
  target_include_directories(test_pp_ocrv6_tiny_rec PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_pp_ocrv6_tiny_rec PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_pp_ocrv6_tiny_rec PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_pp_ocrv6_tiny_rec COMMAND test_pp_ocrv6_tiny_rec)
  set_tests_properties(test_pp_ocrv6_tiny_rec PROPERTIES LABELS "cpu")
endif()
