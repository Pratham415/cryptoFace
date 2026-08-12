cmake_minimum_required(VERSION 3.13)
project(CNN_CKKS VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(SEAL 3.6 REQUIRED PATHS ${CMAKE_SOURCE_DIR}/cpu-ckks/single-key/seal-modified-3.6.6/build)
find_package(OpenMP REQUIRED)

add_subdirectory(common)
add_subdirectory(cpu-ckks/single-key/cnn)
add_subdirectory(cpu-ckks/single-key/comp)
add_subdirectory(cpu-ckks/single-key/ckks_bootstrapping)

add_executable(cnn run/run_cnn.cpp)

target_link_libraries(cnn PRIVATE 
    cnn_seal 
    comp_seal 
    bootstrapping 
    common 
    SEAL::seal 
    OpenMP::OpenMP_CXX
)

target_include_directories(cnn PRIVATE 
    ${CMAKE_SOURCE_DIR}/common 
    ${CMAKE_SOURCE_DIR}/cpu-ckks/single-key/cnn 
    ${CMAKE_SOURCE_DIR}/cpu-ckks/single-key/comp 
    ${CMAKE_SOURCE_DIR}/cpu-ckks/single-key/ckks_bootstrapping
)
