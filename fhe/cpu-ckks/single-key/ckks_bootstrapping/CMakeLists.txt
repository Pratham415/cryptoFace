add_library(bootstrapping STATIC
    Bootstrapper.cpp
    ModularReducer.cpp
)

target_include_directories(bootstrapping PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/common
)

target_link_libraries(bootstrapping PUBLIC SEAL::seal)
