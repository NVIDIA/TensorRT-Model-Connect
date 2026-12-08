# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_joyimage SHARED
  plugin.cpp
  bpe_tokenizer.cpp
  nfc.cpp
  sampling.cpp
  source_image.cpp
)
target_include_directories(trtmc_model_joyimage PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_joyimage SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_joyimage PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_joyimage PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_joyimage PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_joyimage LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  ${CMAKE_CURRENT_SOURCE_DIR}/../PILLOW_LICENSE.txt
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/joyimage)

if(TRTMC_BUILD_TESTS)
  add_executable(test_joyimage_host
    ../tests/cpp/test_host.cpp
    nfc.cpp
    sampling.cpp
    source_image.cpp
  )
  target_include_directories(test_joyimage_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_joyimage_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(test_joyimage_host PRIVATE ICU::uc)
  add_test(NAME joyimage_host COMMAND test_joyimage_host)
  set_tests_properties(joyimage_host PROPERTIES LABELS "cpu")

  add_executable(test_joyimage_tokenizer_probe
    ../tests/cpp/tokenizer_probe.cpp
    bpe_tokenizer.cpp
    nfc.cpp
  )
  target_include_directories(test_joyimage_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_joyimage_tokenizer_probe PRIVATE ICU::uc nlohmann_json::nlohmann_json)
  target_compile_options(test_joyimage_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_joyimage_tokenizer_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
