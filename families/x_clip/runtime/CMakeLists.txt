# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_x_clip SHARED frontend.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_x_clip PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(trtmc_model_x_clip PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_x_clip PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_x_clip PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_x_clip LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
    add_executable(test_x_clip_frontend ../tests/cpp/test_frontend.cpp)
    target_include_directories(test_x_clip_frontend PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_x_clip_frontend PRIVATE trtmc_model_x_clip trtmc_core)
    target_compile_options(test_x_clip_frontend PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_x_clip_frontend PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME x_clip_frontend COMMAND test_x_clip_frontend)
    set_tests_properties(x_clip_frontend PROPERTIES LABELS "cpu")

    add_executable(test_x_clip_sdk_cpp ../tests/sdk_consumer.cpp)
    target_link_libraries(test_x_clip_sdk_cpp PRIVATE trtmc_c)
    target_compile_options(test_x_clip_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_x_clip_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
