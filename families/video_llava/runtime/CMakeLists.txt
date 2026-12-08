# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set_source_files_properties(media.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
add_library(trtmc_model_video_llava SHARED plugin.cpp tokenizer.cpp media.cpp sampler.cpp)
target_include_directories(trtmc_model_video_llava PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_video_llava SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_video_llava PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_video_llava PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_video_llava PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_video_llava LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/video_llava)

if(TRTMC_BUILD_TESTS)
  set(_video_llava_tests "${PROJECT_SOURCE_DIR}/families/video_llava/tests")

  add_executable(video_llava_inference_test ${_video_llava_tests}/cpp/run_model.cpp)
  target_include_directories(video_llava_inference_test PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(video_llava_inference_test PRIVATE trtmc_c nlohmann_json::nlohmann_json)

  add_executable(video_llava_c_sdk_test ${_video_llava_tests}/cpp/run_model_c.c)
  target_include_directories(video_llava_c_sdk_test PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(video_llava_c_sdk_test PRIVATE trtmc_c)

  add_executable(test_video_llava_tokenizer ${_video_llava_tests}/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_video_llava_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_video_llava_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_video_llava_tokenizer COMMAND test_video_llava_tokenizer)

  add_executable(test_video_llava_media ${_video_llava_tests}/cpp/test_media.cpp media.cpp)
  target_include_directories(test_video_llava_media PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME test_video_llava_media COMMAND test_video_llava_media)

  add_executable(test_video_llava_sampler ${_video_llava_tests}/cpp/test_sampler.cpp sampler.cpp)
  target_include_directories(test_video_llava_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_video_llava_sampler COMMAND test_video_llava_sampler)

  add_executable(video_llava_tokenizer_probe ${_video_llava_tests}/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(video_llava_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(video_llava_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json)

  add_executable(video_llava_media_probe ${_video_llava_tests}/cpp/media_probe.cpp media.cpp)
  target_include_directories(video_llava_media_probe PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(video_llava_media_probe PRIVATE nlohmann_json::nlohmann_json)

  add_dependencies(trtmc_model_video_llava
    video_llava_inference_test video_llava_c_sdk_test
    video_llava_tokenizer_probe video_llava_media_probe)
  add_dependencies(test_video_llava_media
    video_llava_inference_test video_llava_c_sdk_test
    video_llava_tokenizer_probe video_llava_media_probe)
endif()
