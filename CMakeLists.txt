cmake_minimum_required(VERSION 3.20)

PROJECT(yolov8 VERSION 1.0.0 LANGUAGES CXX CUDA)

# properties
set(CMAKE_BUILD_TYPE Debug)

# C++ language standard set
add_definitions(-std=c++17 -DAPI_EXPORTS)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

# Set install directories
set(CMAKE_INSTALL_BINDIR bin)
set(CMAKE_INSTALL_LIBDIR lib)
set(CMAKE_INSTALL_INCLUDEDIR include)

# <3rdParty/>
message(STATUS "<3rdParty/>")
# OpenCV
message(STATUS "<OpenCV>")
set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv-4.8.0/build")
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV_DIR:${OpenCV_DIR}")
MACRO(FLOpenCV)
  find_package(OpenCV REQUIRED)
  target_include_directories(${PROJECT_NAME} PUBLIC ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS})
ENDMACRO()

# Eigen3 
message(STATUS "<Eigen3>")
set(Eigen3_DIR "${CMAKE_SOURCE_DIR}/3rdparty/eigen/build")
find_package(Eigen3 REQUIRED)
MACRO(FLEigen3)
  find_package(Eigen3 REQUIRED)
  include_directories(${EIGEN3_INCLUDE_DIR})
  target_link_libraries(${PROJECT_NAME} Eigen3::Eigen)
ENDMACRO()

# TensorRT
message(STATUS "<TensorRT>")
set(TensorRT_ROOT "${CMAKE_SOURCE_DIR}/3rdparty/TensorRT-8.5.1.7/targets/x86_64-linux-gnu")
message(STATUS "TensorRT_ROOT:${TensorRT_ROOT}")
MACRO(FLTensorRT)
  set(TENSORRT_LIBS)
  find_library(TRT_NVINFER NAMES nvinfer HINTS ${TensorRT_ROOT} PATH_SUFFIXES lib lib64 lib/x64)
  find_library(TRT_NVINFER_PLUGIN NAMES nvinfer_plugin HINTS ${TensorRT_ROOT} PATH_SUFFIXES lib lib64 lib/x64)
  find_library(TRT_NVONNX_PARSER NAMES nvonnxparser HINTS ${TensorRT_ROOT} PATH_SUFFIXES lib lib64 lib/x64)
  find_library(TRT_NVCAFFE_PARSER NAMES nvcaffe_parser HINTS ${TensorRT_ROOT} PATH_SUFFIXES lib lib64 lib/x64)
  find_path(TENSORRT_INCLUDE_DIR NAMES NvInfer.h HINTS ${TensorRT_ROOT} PATH_SUFFIXES include)
  list(APPEND TENSORRT_LIBS ${TRT_NVINFER} ${TRT_NVINFER_PLUGIN} ${TRT_NVONNX_PARSER} ${TRT_NVCAFFE_PARSER})
  target_include_directories(${PROJECT_NAME} PUBLIC "${TENSORRT_INCLUDE_DIR}")
  target_link_libraries(${PROJECT_NAME} ${TENSORRT_LIBS})
ENDMACRO()

# realsense2
message(STATUS "<realsense2>")
find_package(realsense2 REQUIRED)
message(STATUS "realsense2_LIBRARY:${realsense2_LIBRARY}")
MACRO(FLrealsense2)
  find_package(realsense2 REQUIRED)
  target_link_libraries(${PROJECT_NAME} ${realsense2_LIBRARY})
ENDMACRO()

# CUDA Preset Properties
# Summary:https://zhuanlan.zhihu.com/p/633473214
# Nvidia GPU and ARCHITECHTURE
# Geforce RTX4060 => ARCHITECHTURE=8.9
# https://blog.csdn.net/qq_42751676/article/details/124120045 
# https://developer.nvidia.com/cuda-gpus
# Nvdia Driver and cuda
# >=525.60.13 => Any cuda
# https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
# cuda and ARCHITECHTURE
# ARCHITECHTURE=8.9 => cuda >= 11.8
# https://zhuanlan.zhihu.com/p/633473214
# cuda and cudnn
# cudnn depends only on cuda
# https://developer.nvidia.com/rdp/cudnn-archive
# cuda and Pytorch
# Pytorch 2.1.1 => cuda >= 11.8
# https://pytorch.org/get-started/previous-versions/
# https://blog.csdn.net/qq_43674552/article/details/129887994
# https://blog.csdn.net/weixin_44842318/article/details/127492491
# pytorch and ARCHITECHTURE
# 
# cuda and TensorRT
# TensorRT 8.4.1 => cuda 10.2~11.7
# cuda 11.8 => TensorRT >= 8.5.1
# https://blog.csdn.net/weixin_41540237/article/details/131589929

# CUDA CMAKE
# https://cmake.org/cmake/help/v3.28/module/FindCUDAToolkit.html#findcudatoolkit
# https://cmake-doc.readthedocs.io/zh-cn/latest/module/FindCUDAToolkit.html
# CUDA nvcc props
  # target_compile_options(${PROJECT_NAME} PUBLIC
  #    $<$<COMPILE_LANGUAGE:CUDA>:--default-stream per-thread -lineinfo; --use_fast_math --disable-warnings>)
set(CUDAToolkit_DIR "/usr/local/cuda-11.8")
find_package(CUDAToolkit REQUIRED)
set(CUDNN_INCLUDE_DIR /usr/local/cuda/include)
set(CUDNN_LIBRARY /usr/local/cuda/lib64)

set(CMAKE_CUDA_ARCHITECTURES 89)
message(STATUS "<CUDAToolkit Properties/>")
message(STATUS "CMAKE_CUDA_ARCHITECTURES:${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CMAKE_CUDA_COMPILER:${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDAToolkit_INCLUDE_DIRS:${CUDAToolkit_INCLUDE_DIRS}")
message(STATUS "</CUDAToolkit Properties>")
MACRO(FLCUDA)
  enable_language(CUDA)
  option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
  target_include_directories(${PROJECT_NAME} PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(${PROJECT_NAME} CUDA::cudart CUDA::cublas CUDA::cublasLt)

  # cudnn also needed
ENDMACRO()
# cudnn
# https://developer.nvidia.com/cudnn

# samples/common
set(SAMPLES_COMMON_DIR "${TensorRT_ROOT}/samples/common")
MACRO(FLcommon)
  target_include_directories(${PROJECT_NAME} PUBLIC "${SAMPLES_COMMON_DIR}")
ENDMACRO()

# boost
set(BOOST_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/boost_1_83_0")
MACRO(FLboost)
  target_include_directories(${PROJECT_NAME} PUBLIC "${BOOST_INCLUDE_DIR}")
  set(CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS} "-std=c++17 -pthread")
ENDMACRO()

message(STATUS "</3rdParty>")


#python3.11.5
#https://blog.csdn.net/zhizhengguan/article/details/111826697
MACRO(FLpython3)
  find_package(PkgConfig REQUIRED)
  set(ENV{PKG_CONFIG_PATH} "/home/rc/robocon/python/pyVenv/venvs/yolov8/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
  pkg_check_modules(python3 REQUIRED python-3.11 python-3.11-embed IMPORTED_TARGET)
  target_link_libraries(${PROJECT_NAME} PkgConfig::python3)
ENDMACRO()
#</3rdParty>

# https://www.oomake.com/question/2034387
MACRO(SUBDIRLIST result curdir)
  FILE(GLOB children RELATIVE ${curdir} "${curdir}/*")
  SET(dirlist "")
  FOREACH(child ${children})
    IF(IS_DIRECTORY "${curdir}/${child}")
      LIST(APPEND dirlist "${child}")
    ENDIF()
  ENDFOREACH()
  SET(${result} ${dirlist})
ENDMACRO()

MACRO(ADD_SUB_DIRS curdir)
  SUBDIRLIST(subdirs "${PROJECT_SOURCE_DIR}/${curdir}")
  list(REMOVE_ITEM subdirs ".git")
  foreach(subdir ${subdirs})
    add_subdirectory("${PROJECT_SOURCE_DIR}/${curdir}/${subdir}")
  endforeach()
ENDMACRO()


ADD_SUB_DIRS(include)
ADD_SUB_DIRS(src)
