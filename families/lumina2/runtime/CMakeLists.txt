# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_lumina2 SHARED pipeline.cpp plugin.cpp sampling.cpp tokenizer.cpp)
set_source_files_properties(pipeline.cpp sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_lumina2 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_lumina2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_lumina2 PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_lumina2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_lumina2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_lumina2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/lumina2)

if(TRTMC_BUILD_TESTS)
  add_executable(test_lumina2_sampling ../tests/cpp/test_sampling.cpp sampling.cpp)
  target_include_directories(test_lumina2_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_lumina2_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME lumina2_sampling COMMAND test_lumina2_sampling)
  add_executable(test_lumina2_tokenizer ../tests/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(test_lumina2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_lumina2_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_lumina2_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_lumina2_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # Selective E2E loads the packaged model and builds the family CTest targets.
  add_dependencies(test_lumina2_sampling test_lumina2_tokenizer)
  foreach(language IN ITEMS c cpp)
    add_executable(test_lumina2_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_lumina2_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_lumina2_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_lumina2_sdk_${language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_dependencies(trtmc_model_lumina2 test_lumina2_sdk_${language})
  endforeach()
endif()
