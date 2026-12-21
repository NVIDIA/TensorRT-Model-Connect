# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_mpt SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_mpt PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mpt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mpt PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_mpt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mpt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mpt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../UNICODE_LICENSE.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/mpt)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mpt_decoder ${PROJECT_SOURCE_DIR}/families/mpt/tests/cpp/test_decoder.cpp)
  target_include_directories(test_mpt_decoder PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_mpt_decoder PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_mpt_decoder COMMAND test_mpt_decoder)
  add_executable(mpt_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/mpt/tests/cpp/tokenizer_probe.cpp
    tokenizer.cpp
  )
  target_include_directories(mpt_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(mpt_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(mpt_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()
