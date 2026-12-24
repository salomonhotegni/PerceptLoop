cmake_minimum_required(VERSION 3.20)
project(perceptloop_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(perceptloop_tracker src/tracker.cpp)
target_include_directories(perceptloop_tracker PUBLIC include)

add_executable(perceptloop-track src/track_main.cpp)
target_link_libraries(perceptloop-track PRIVATE perceptloop_tracker)

foreach(target perceptloop_tracker perceptloop-track)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    # No fused multiply-add: keep filter arithmetic the same across CPUs.
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
  endif()
endforeach()
