# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_florence2 SHARED plugin.cpp image_preprocess.cpp detokenizer.cpp)
target_include_directories(trtmc_model_florence2 PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_florence2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_florence2 PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_florence2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_florence2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_florence2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
    foreach(language IN ITEMS c cpp)
        add_executable(test_florence2_sdk_${language} ../tests/sdk_consumer.${language})
        target_link_libraries(test_florence2_sdk_${language} PRIVATE trtmc_c)
        target_compile_options(test_florence2_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        set_target_properties(test_florence2_sdk_${language}
            PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    endforeach()
endif()
