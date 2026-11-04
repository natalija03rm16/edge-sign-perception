cmake_minimum_required(VERSION 3.22)
project(edge_sign_perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # optimized build by default: we measure latency
endif()

option(BUILD_TESTS "Build the GoogleTest unit tests" ON)
option(ENABLE_SANITIZERS "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
add_compile_options(-Wall -Wextra)

# Prebuilt ONNX Runtime from https://github.com/microsoft/onnxruntime/releases, unpacked into third_party/
set(ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime install directory")
if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime not found in ${ONNXRUNTIME_DIR}")
endif()
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_DIR}/include")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)

# Code shared by the service and the tests
add_library(sign_core STATIC service/src/preprocess.cpp)
target_include_directories(sign_core PUBLIC service/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sign_core PUBLIC ${OpenCV_LIBS} nlohmann_json::nlohmann_json)

add_executable(sign_service service/src/main.cpp)
target_link_libraries(sign_service PRIVATE sign_core onnxruntime Threads::Threads)
set_target_properties(sign_service PROPERTIES BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")  # find libonnxruntime.so at run time

if(BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(unit_tests tests/cpp/test_queue.cpp tests/cpp/test_preprocess.cpp)
  target_link_libraries(unit_tests PRIVATE sign_core GTest::gtest_main Threads::Threads)
  include(GoogleTest)
  gtest_discover_tests(unit_tests)
endif()
