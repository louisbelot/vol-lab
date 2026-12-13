cmake_minimum_required(VERSION 3.20)
project(vollab_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VL_TESTS "build the C++ tests" ON)
option(VL_WERROR "treat warnings as errors" OFF)

find_package(Threads REQUIRED)

add_library(vl STATIC cpp/src/mc.cpp cpp/src/pde.cpp cpp/src/rbergomi.cpp cpp/src/greeks.cpp
  cpp/src/fft.cpp cpp/src/spline.cpp cpp/src/divlattice.cpp cpp/src/lsv.cpp cpp/src/lifted.cpp)
target_include_directories(vl PUBLIC cpp/include)
target_compile_options(vl PUBLIC -Wall -Wextra -Wpedantic $<$<BOOL:${VL_WERROR}>:-Werror>)
target_link_libraries(vl PUBLIC Threads::Threads)
set_target_properties(vl PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(vollab_core SHARED cpp/src/capi.cpp)
target_link_libraries(vollab_core PRIVATE vl)
set_target_properties(vollab_core PROPERTIES
  PREFIX "lib"
  CXX_VISIBILITY_PRESET hidden
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/src/vollab
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/src/vollab
  ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
if(MINGW)
  target_link_options(vollab_core PRIVATE -static)
endif()

add_executable(bench_lsv cpp/bench/bench_lsv.cpp)
target_link_libraries(bench_lsv PRIVATE vl)
if(MINGW)
  target_link_options(bench_lsv PRIVATE -static)
endif()

if(VL_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(vl_tests cpp/tests/test_rng.cpp cpp/tests/test_ziggurat.cpp cpp/tests/test_mc.cpp
    cpp/tests/test_pde.cpp cpp/tests/test_rbergomi.cpp cpp/tests/test_aad.cpp
    cpp/tests/test_greeks.cpp cpp/tests/test_fft.cpp cpp/tests/test_spline.cpp
    cpp/tests/test_divlattice.cpp cpp/tests/test_lsv.cpp cpp/tests/test_lifted.cpp)
  target_link_libraries(vl_tests PRIVATE vl GTest::gtest_main)
  if(MINGW)
    target_link_options(vl_tests PRIVATE -static)
  endif()
  include(GoogleTest)
  gtest_discover_tests(vl_tests DISCOVERY_MODE PRE_TEST)
endif()
