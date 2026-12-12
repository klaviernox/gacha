cmake_minimum_required(VERSION 3.20)
project(gacha_wasm VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(GACHA_DIST_DIR "${CMAKE_CURRENT_BINARY_DIR}/dist")

add_executable(gacha wasm_bindings.cpp)
target_include_directories(gacha PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(EMSCRIPTEN)
    target_compile_options(gacha PRIVATE -O3 -fexceptions -Wall -Wextra -Wpedantic)
    target_link_options(gacha PRIVATE
        -O3
        -fexceptions
        -lembind
        -sMODULARIZE=1
        -sEXPORT_NAME=createGachaModule
        -sALLOW_MEMORY_GROWTH=1
        -sENVIRONMENT=web,worker
        -sNO_EXIT_RUNTIME=1
    )
endif()

set_target_properties(gacha PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${GACHA_DIST_DIR}"
)

foreach(asset IN ITEMS index.html style.css app.js worker.js)
    add_custom_command(TARGET gacha POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/${asset}"
            "${GACHA_DIST_DIR}/${asset}"
    )
endforeach()
