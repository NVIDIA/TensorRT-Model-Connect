# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
set_source_files_properties(media.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
add_library(trtmc_model_llava_onevision SHARED plugin.cpp tokenizer.cpp media.cpp sampler.cpp)
target_include_directories(trtmc_model_llava_onevision PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_llava_onevision SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_llava_onevision PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_llava_onevision PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_llava_onevision PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_llava_onevision LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/llava_onevision)

if(TRTMC_BUILD_TESTS)
  set(_llava_onevision_tests "${PROJECT_SOURCE_DIR}/families/llava_onevision/tests")
  add_executable(llava_onevision_inference_test ${_llava_onevision_tests}/cpp/run_model.cpp)
  target_include_directories(llava_onevision_inference_test PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(llava_onevision_inference_test PRIVATE trtmc_c nlohmann_json::nlohmann_json)

  add_executable(test_llava_onevision_media ${_llava_onevision_tests}/cpp/test_media.cpp media.cpp)
  target_include_directories(test_llava_onevision_media PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME test_llava_onevision_media COMMAND test_llava_onevision_media)

  add_executable(test_llava_onevision_sampler ${_llava_onevision_tests}/cpp/test_sampler.cpp sampler.cpp)
  target_include_directories(test_llava_onevision_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_llava_onevision_sampler COMMAND test_llava_onevision_sampler)

  add_executable(llava_onevision_tokenizer_probe ${_llava_onevision_tests}/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(llava_onevision_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(llava_onevision_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)

  add_dependencies(trtmc_model_llava_onevision llava_onevision_inference_test llava_onevision_tokenizer_probe)
  add_dependencies(test_llava_onevision_media llava_onevision_inference_test llava_onevision_tokenizer_probe)
endif()
