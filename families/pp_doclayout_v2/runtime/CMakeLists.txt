# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pp_doclayout_v2 SHARED plugin.cpp inference.cpp postprocess.cpp)
target_include_directories(trtmc_model_pp_doclayout_v2 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_pp_doclayout_v2 PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_features(trtmc_model_pp_doclayout_v2 PRIVATE cxx_std_20)
target_compile_options(trtmc_model_pp_doclayout_v2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_doclayout_v2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pp_doclayout_v2
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime)
install(FILES ../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/pp_doclayout_v2 COMPONENT runtime)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_doclayout_v2_postprocess ../tests/cpp/test_postprocess.cpp postprocess.cpp)
  target_include_directories(test_pp_doclayout_v2_postprocess PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_features(test_pp_doclayout_v2_postprocess PRIVATE cxx_std_20)
  add_test(NAME pp_doclayout_v2_postprocess COMMAND test_pp_doclayout_v2_postprocess)
endif()
