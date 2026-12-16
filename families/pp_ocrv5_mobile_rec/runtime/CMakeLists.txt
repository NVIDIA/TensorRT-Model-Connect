# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pp_ocrv5_mobile_rec SHARED plugin.cpp recognizer.cpp)
target_include_directories(trtmc_model_pp_ocrv5_mobile_rec PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_pp_ocrv5_mobile_rec PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_pp_ocrv5_mobile_rec PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_ocrv5_mobile_rec PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pp_ocrv5_mobile_rec
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime)
install(FILES ../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/pp_ocrv5_mobile_rec COMPONENT runtime)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_ocrv5_mobile_rec ../tests/cpp/test_recognizer.cpp recognizer.cpp)
  target_include_directories(test_pp_ocrv5_mobile_rec PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_pp_ocrv5_mobile_rec PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_pp_ocrv5_mobile_rec COMMAND test_pp_ocrv5_mobile_rec)
endif()
