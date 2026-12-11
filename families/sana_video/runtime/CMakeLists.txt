# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_sana_video SHARED pipeline.cpp plugin.cpp scheduler.cpp tokenizer.cpp)
target_include_directories(trtmc_model_sana_video PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_sana_video SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_sana_video PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_sana_video PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_sana_video PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_sana_video LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/sana_video
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_sana_video_scheduler
    ${PROJECT_SOURCE_DIR}/families/sana_video/tests/cpp/test_scheduler.cpp scheduler.cpp
  )
  target_include_directories(test_sana_video_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_sana_video_scheduler PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME sana_video_scheduler COMMAND test_sana_video_scheduler)
  set_tests_properties(sana_video_scheduler PROPERTIES LABELS "cpu")
  add_executable(test_sana_video_tokenizer
    ${PROJECT_SOURCE_DIR}/families/sana_video/tests/cpp/test_tokenizer.cpp tokenizer.cpp
  )
  target_include_directories(test_sana_video_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_sana_video_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_sana_video_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME sana_video_tokenizer COMMAND test_sana_video_tokenizer)
  set_tests_properties(sana_video_tokenizer PROPERTIES LABELS "cpu")

  add_executable(sana_video_sdk_consumer ${PROJECT_SOURCE_DIR}/families/sana_video/tests/cpp/sdk_consumer.cpp)
  target_link_libraries(sana_video_sdk_consumer PRIVATE trtmc_c)
  target_compile_options(sana_video_sdk_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(sana_video_sdk_consumer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_sana_video_scheduler sana_video_sdk_consumer)
endif()
