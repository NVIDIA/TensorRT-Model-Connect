# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_videoprism SHARED frontend.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_videoprism PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(trtmc_model_videoprism PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_videoprism PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_videoprism PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_videoprism LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES UNICODE-LICENSE.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/videoprism)

if(TRTMC_BUILD_TESTS)
    add_executable(test_videoprism_tokenizer ../tests/frontend_probe.cpp)
    target_include_directories(test_videoprism_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_videoprism_tokenizer PRIVATE trtmc_model_videoprism trtmc_core)
    target_compile_options(test_videoprism_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)

    add_executable(test_videoprism_sdk_cpp ../tests/sdk_consumer.cpp)
    target_link_libraries(test_videoprism_sdk_cpp PRIVATE trtmc_c)
    target_compile_options(test_videoprism_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_videoprism_tokenizer test_videoprism_sdk_cpp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
