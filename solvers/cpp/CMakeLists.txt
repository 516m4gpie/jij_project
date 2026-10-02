cmake_minimum_required(VERSION 3.24)
project(maintenance_starter LANGUAGES C CXX)
include(FetchContent)
# Provided setup: build the bundled HiGHS library. Candidates edit solver.hpp only.
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_CXX_EXE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(ZLIB OFF CACHE BOOL "" FORCE)
set(HIPO OFF CACHE BOOL "" FORCE)
set(FAST_BUILD ON CACHE BOOL "" FORCE)
FetchContent_Declare(highs
    URL "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor/highs-1.15.0.tar.gz"
    URL_HASH SHA256=40c662654f38488f0c02b5d48827ca4f704eb3b6fe422614eb359146d6758612
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(highs)
add_executable(maintenance-starter main.cpp)
target_compile_features(maintenance-starter PRIVATE cxx_std_20)
target_compile_options(maintenance-starter PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(maintenance-starter PRIVATE highs)
target_include_directories(maintenance-starter SYSTEM PRIVATE $<TARGET_PROPERTY:highs,INTERFACE_INCLUDE_DIRECTORIES>)
set_target_properties(maintenance-starter PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
# Standalone LP smoke test/example; no search algorithm is provided.
add_executable(lp-example lp_example.cpp)
target_compile_features(lp-example PRIVATE cxx_std_20)
target_link_libraries(lp-example PRIVATE highs)
target_include_directories(lp-example SYSTEM PRIVATE $<TARGET_PROPERTY:highs,INTERFACE_INCLUDE_DIRECTORIES>)
