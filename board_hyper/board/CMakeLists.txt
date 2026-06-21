cmake_minimum_required(VERSION 3.16)
project(rk3588_hyper_ms_fp16_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(ZLIB REQUIRED)

find_path(
    RKNN_INCLUDE_DIR
    NAMES rknn_api.h
    HINTS
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn_include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn_runtime/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include
        $ENV{RKNN_RUNTIME_ROOT}/include
        /usr/include
        /usr/local/include
        /usr/include/rknn
        /usr/local/include/rknn
)

find_library(
    RKNNRT_LIBRARY
    NAMES rknnrt librknnrt
    HINTS
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn_lib
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn_lib/aarch64
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn_runtime/lib
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/lib
        $ENV{RKNN_RUNTIME_ROOT}/lib
        /usr/lib
        /usr/local/lib
        /usr/lib/aarch64-linux-gnu
        /usr/local/lib/aarch64-linux-gnu
)

if(NOT RKNN_INCLUDE_DIR)
    message(FATAL_ERROR "rknn_api.h not found. Set RKNN_RUNTIME_ROOT or install RKNN Runtime headers.")
endif()

if(NOT RKNNRT_LIBRARY)
    message(FATAL_ERROR "librknnrt not found. Set RKNN_RUNTIME_ROOT or install RKNN Runtime.")
endif()

add_executable(
    rknn_hyper_ms_compress
    src/rknn_hyper_ms_compress.cpp
    src/cnz_codec.cpp
)

target_include_directories(
    rknn_hyper_ms_compress
    PRIVATE
        include
        ${RKNN_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    rknn_hyper_ms_compress
    PRIVATE
        ${RKNNRT_LIBRARY}
        ${OpenCV_LIBS}
        ZLIB::ZLIB
)
