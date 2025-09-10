cmake_minimum_required(VERSION 3.20)
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
message(STATUS "EXECUTABLE:${PROJECT_NAME}")
PROJECT(${PROJECT_NAME} VERSION 1.0.0 LANGUAGES CXX)

# Set C++ Standard
add_definitions(-std=c++11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Executable
add_executable(${PROJECT_NAME} ${PROJECT_NAME}.cpp)

FLOpenCV()
FLCUDA()
FLTENSORRT()

target_link_libraries(${PROJECT_NAME} ins_seg)

add_definitions(-O2 -pthread)