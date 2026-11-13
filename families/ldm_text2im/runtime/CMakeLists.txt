# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ldm_text2im SHARED pipeline.cpp plugin.cpp wordpiece_tokenizer.cpp)
target_include_directories(trtmc_model_ldm_text2im PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ldm_text2im SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ldm_text2im PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ldm_text2im PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ldm_text2im PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ldm_text2im LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ldm_text2im)

if(TRTMC_BUILD_TESTS)
  add_executable(test_ldm_text2im_scheduler
    ${PROJECT_SOURCE_DIR}/families/ldm_text2im/tests/cpp/test_scheduler.cpp)
  target_include_directories(test_ldm_text2im_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_ldm_text2im_scheduler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ldm_text2im_scheduler COMMAND test_ldm_text2im_scheduler)
  set_tests_properties(ldm_text2im_scheduler PROPERTIES LABELS "cpu")
endif()
