# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_longcat_video_avatar SHARED
  audio_frontend.cpp
  image_preprocess.cpp
  json_utils.cpp
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  scheduler.cpp
  tokenizer.cpp
)

set_source_files_properties(
  audio_frontend.cpp
  image_preprocess.cpp
  scheduler.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)

target_include_directories(trtmc_model_longcat_video_avatar
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_longcat_video_avatar SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_longcat_video_avatar PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_longcat_video_avatar PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_longcat_video_avatar PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_longcat_video_avatar
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/longcat_video_avatar/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/longcat_video_avatar
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_longcat_video_avatar_host
    ${PROJECT_SOURCE_DIR}/families/longcat_video_avatar/tests/cpp/test_longcat_video_avatar_host.cpp
    audio_frontend.cpp
    image_preprocess.cpp
    json_utils.cpp
    pipeline.cpp
    runtime_config.cpp
    scheduler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_longcat_video_avatar_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_longcat_video_avatar_host PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_longcat_video_avatar_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
  )
  set_target_properties(test_longcat_video_avatar_host PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
  )
  add_test(NAME longcat_video_avatar_host COMMAND test_longcat_video_avatar_host)
  set_tests_properties(longcat_video_avatar_host PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_longcat_video_avatar_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/longcat_video_avatar/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_longcat_video_avatar_sdk_${_language} PRIVATE trtmc_c m)
    target_compile_options(test_longcat_video_avatar_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_longcat_video_avatar_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
      BUILD_RPATH "\$ORIGIN"
    )
  endforeach()
  add_dependencies(test_longcat_video_avatar_host
    test_longcat_video_avatar_sdk_c
    test_longcat_video_avatar_sdk_cpp
  )
endif()
