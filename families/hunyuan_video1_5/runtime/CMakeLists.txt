# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_hunyuan_video1_5 SHARED
  pipeline.cpp plugin.cpp sampling.cpp tokenizer.cpp)
target_include_directories(trtmc_model_hunyuan_video1_5 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_hunyuan_video1_5 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_hunyuan_video1_5 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_hunyuan_video1_5 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_hunyuan_video1_5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_hunyuan_video1_5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/hunyuan_video1_5)

if(TRTMC_BUILD_TESTS)
  set(_tests ${PROJECT_SOURCE_DIR}/families/hunyuan_video1_5/tests)

  add_executable(test_hunyuan_video1_5_sampling ${_tests}/cpp/test_sampling.cpp sampling.cpp)
  target_include_directories(test_hunyuan_video1_5_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_hunyuan_video1_5_sampling PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME hunyuan_video1_5_sampling COMMAND test_hunyuan_video1_5_sampling)
  set_tests_properties(hunyuan_video1_5_sampling PROPERTIES LABELS "cpu")

  add_executable(test_hunyuan_video1_5_tokenizer_unit
    ${_tests}/cpp/test_tokenizer_unit.cpp tokenizer.cpp sampling.cpp pipeline.cpp plugin.cpp)
  target_include_directories(test_hunyuan_video1_5_tokenizer_unit PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_hunyuan_video1_5_tokenizer_unit SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_hunyuan_video1_5_tokenizer_unit PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
  target_compile_options(test_hunyuan_video1_5_tokenizer_unit PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME hunyuan_video1_5_tokenizer_unit COMMAND test_hunyuan_video1_5_tokenizer_unit)
  set_tests_properties(hunyuan_video1_5_tokenizer_unit PROPERTIES LABELS "cpu")

  add_executable(test_hunyuan_video1_5_tokenizer ${_tests}/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_hunyuan_video1_5_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_hunyuan_video1_5_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_hunyuan_video1_5_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_hunyuan_video1_5_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_hunyuan_video1_5_sdk_${_language} ${_tests}/sdk_consumer.${_language})
    target_link_libraries(test_hunyuan_video1_5_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_hunyuan_video1_5_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
