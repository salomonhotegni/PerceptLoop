cmake_minimum_required(VERSION 3.20)
project(perceptloop_cpp LANGUAGES CXX)

option(PERCEPTLOOP_DETECTOR "Build the ONNX Runtime detector and perceptloop-run" OFF)
set(PERCEPTLOOP_RUNTIME_DIRS "" CACHE STRING
    "Folders with the CUDA and cuDNN libraries that ONNX Runtime loads at run time")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(MSVC)
  add_compile_options(/W4)
else()
  # No fused multiply-add: keep arithmetic the same across CPUs.
  add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

add_library(perceptloop_tracker src/tracker.cpp)
target_include_directories(perceptloop_tracker PUBLIC include)

add_executable(perceptloop-track src/track_main.cpp)
target_link_libraries(perceptloop-track PRIVATE perceptloop_tracker)

if(PERCEPTLOOP_DETECTOR)
  # The release archives ship a CMake config with wrong library paths, so search directly.
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)
  find_package(OpenCV REQUIRED COMPONENTS core imgcodecs videoio)

  add_library(perceptloop_detector src/ssd.cpp src/yolox.cpp src/tiles.cpp src/detector.cpp)
  target_include_directories(perceptloop_detector SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(perceptloop_detector PUBLIC perceptloop_tracker
                                             PRIVATE ${ONNXRUNTIME_LIBRARY})

  add_executable(perceptloop-run src/run_main.cpp)
  target_link_libraries(perceptloop-run PRIVATE perceptloop_detector ${OpenCV_LIBS})
  if(PERCEPTLOOP_RUNTIME_DIRS AND UNIX)
    # ONNX Runtime opens its CUDA provider with dlopen. Only DT_RPATH reaches the
    # libraries that the provider itself needs.
    set_target_properties(perceptloop-run PROPERTIES BUILD_RPATH "${PERCEPTLOOP_RUNTIME_DIRS}")
    target_link_options(perceptloop-run PRIVATE -Wl,--disable-new-dtags)
  endif()
endif()
