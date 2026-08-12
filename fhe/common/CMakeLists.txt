add_library(common STATIC
    Choosemax.cpp
    MinicompFunc.cpp
    MinicompRemez.cpp
    Point.cpp
    PolyUpdate.cpp
    func.cpp
    Polynomial.cpp
    Remez.cpp
    RemezApp.cpp
)

target_include_directories(common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(common PUBLIC SEAL::seal ntl gmp)