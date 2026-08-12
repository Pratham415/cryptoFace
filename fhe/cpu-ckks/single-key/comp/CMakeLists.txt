add_library(comp_seal STATIC
    program.cpp
    SEALcomp.cpp
    SEALfunc.cpp
)

target_include_directories(comp_seal PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/cpu-ckks/single-key/ckks_bootstrapping
)

target_link_libraries(comp_seal PUBLIC SEAL::seal)
