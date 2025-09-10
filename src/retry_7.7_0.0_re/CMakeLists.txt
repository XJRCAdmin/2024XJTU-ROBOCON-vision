cmake_minimum_required(VERSION 3.20)

get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
message(STATUS "EXECUTABLE:${PROJECT_NAME}")

PROJECT(${PROJECT_NAME} VERSION 1.0.0 LANGUAGES CXX)

# C++ language standard set
add_definitions(-std=c++17)
add_definitions(-DAPI_EXPORTS)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Executable
add_executable(${PROJECT_NAME} ${PROJECT_NAME}.cpp)

FLOpenCV()
FLrealsense2()
FLcommon()
FLboost()
FLpython3()

target_link_libraries(${PROJECT_NAME} botsort)
target_link_libraries(${PROJECT_NAME} tensorrt)
target_link_libraries(${PROJECT_NAME} serial)
target_link_libraries(${PROJECT_NAME} stable_headers)