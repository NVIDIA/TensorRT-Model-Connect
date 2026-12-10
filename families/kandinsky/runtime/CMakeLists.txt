# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_kandinsky SHARED
  clip_tokenizer.cpp
  unigram_tokenizer.cpp
  pipeline.cpp
  plugin.cpp
  scheduler.cpp
)
target_include_directories(trtmc_model_kandinsky PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_kandinsky SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_kandinsky PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_kandinsky PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_kandinsky PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_kandinsky LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/kandinsky)

if(TRTMC_BUILD_TESTS)
  add_executable(test_kandinsky_scheduler ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/test_scheduler.cpp scheduler.cpp)
  target_include_directories(test_kandinsky_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_kandinsky_scheduler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME kandinsky_scheduler COMMAND test_kandinsky_scheduler)
  foreach(language IN ITEMS c cpp)
    add_executable(test_kandinsky_sdk_${language} ${CMAKE_CURRENT_SOURCE_DIR}/../tests/sdk_consumer.${language})
    target_link_libraries(test_kandinsky_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_kandinsky_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_kandinsky_sdk_${language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_executable(kandinsky_tokenizer_probe
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/tokenizer_probe.cpp clip_tokenizer.cpp unigram_tokenizer.cpp)
  target_include_directories(kandinsky_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(kandinsky_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(kandinsky_tokenizer_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # Family proof builds CTest targets separately from the wheel's model library.
  add_dependencies(test_kandinsky_scheduler kandinsky_tokenizer_probe)
  add_dependencies(trtmc_model_kandinsky test_kandinsky_sdk_c test_kandinsky_sdk_cpp kandinsky_tokenizer_probe)
endif()
