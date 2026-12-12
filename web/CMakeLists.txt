cmake_minimum_required(VERSION 3.16)
project(gene_gym_wasm VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(GENE_GYM_DIST_DIR "${CMAKE_CURRENT_BINARY_DIR}/dist")

add_executable(gene_gym wasm_bindings.cpp)
target_include_directories(gene_gym PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(EMSCRIPTEN)
    target_compile_options(gene_gym PRIVATE -O3 -fexceptions -Wall -Wextra -Wpedantic)
    target_link_options(gene_gym PRIVATE
        -O3
        -fexceptions
        -lembind
        -sMODULARIZE=1
        -sEXPORT_NAME=createGeneGymModule
        -sALLOW_MEMORY_GROWTH=1
        -sENVIRONMENT=web,worker
        -sNO_EXIT_RUNTIME=1
    )
endif()

set_target_properties(gene_gym PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${GENE_GYM_DIST_DIR}"
)

foreach(asset IN ITEMS index.html style.css app.js worker.js)
    add_custom_command(TARGET gene_gym POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/${asset}"
            "${GENE_GYM_DIST_DIR}/${asset}"
    )
endforeach()
