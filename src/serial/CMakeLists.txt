cmake_minimum_required(VERSION 3.20)

get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

PROJECT(${PROJECT_NAME} VERSION 1.0.0 LANGUAGES CXX CUDA)

# C++ language standard set
add_definitions(-std=c++17)
add_definitions(-DAPI_EXPORTS)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

ADD_SUB_DIRS(.)