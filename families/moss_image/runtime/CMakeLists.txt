# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(
    sampling.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
  )
endif()

add_library(trtmc_model_moss_image SHARED
  pipeline.cpp
  plugin.cpp
  sampling.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_moss_image PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_moss_image SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_moss_image PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_moss_image PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_moss_image PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_moss_image LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/moss_image
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_moss_image_sampling
    ${PROJECT_SOURCE_DIR}/families/moss_image/tests/cpp/test_sampling.cpp
    sampling.cpp
  )
  target_include_directories(test_moss_image_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_moss_image_sampling PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_moss_image_sampling PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME moss_image_sampling COMMAND test_moss_image_sampling)

  add_executable(test_moss_image_tokenizer
    ${PROJECT_SOURCE_DIR}/families/moss_image/tests/cpp/tokenizer_check.cpp
    tokenizer.cpp
  )
  target_include_directories(test_moss_image_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_moss_image_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_moss_image_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_moss_image_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_moss_image_tokenizer_policy
    ${PROJECT_SOURCE_DIR}/families/moss_image/tests/cpp/test_tokenizer_policy.cpp
    tokenizer.cpp
  )
  target_include_directories(test_moss_image_tokenizer_policy PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_moss_image_tokenizer_policy PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_moss_image_tokenizer_policy PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME moss_image_tokenizer_policy COMMAND test_moss_image_tokenizer_policy)

  # Family proof builds CTest targets against an installed runtime wheel.
  add_dependencies(test_moss_image_tokenizer_policy test_moss_image_tokenizer)
  add_dependencies(trtmc_model_moss_image
    test_moss_image_sampling
    test_moss_image_tokenizer
    test_moss_image_tokenizer_policy
  )
endif()
