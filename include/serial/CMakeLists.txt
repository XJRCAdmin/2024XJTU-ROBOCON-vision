cmake_minimum_required(VERSION 3.20)
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
message(STATUS "SHARED LIBRARY:${PROJECT_NAME}")
project(${PROJECT_NAME} VERSION 1.0 LANGUAGES CXX)

# Set C++ Standard
add_definitions(-std=c++11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Collect all source files
file(GLOB_RECURSE SOURCES "src/*.cpp")
# Create library
add_library(${PROJECT_NAME} SHARED ${SOURCES})
# Set include directories
target_include_directories(${PROJECT_NAME} PUBLIC "include/")

FLboost()
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(${PROJECT_NAME} PUBLIC Threads::Threads)