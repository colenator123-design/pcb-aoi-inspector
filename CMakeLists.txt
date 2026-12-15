cmake_minimum_required(VERSION 3.20)
project(pcb_aoi_inspector VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs ml objdetect video)
if(OpenCV_VERSION_MAJOR GREATER_EQUAL 5)
    find_package(OpenCV REQUIRED COMPONENTS core geometry imgproc imgcodecs ml objdetect xobjdetect video)
endif()

add_library(aoi_core
    src/classifier.cpp
    src/inspector.cpp
)

target_include_directories(aoi_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(aoi_core PUBLIC ${OpenCV_LIBS})

target_compile_options(aoi_core PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall;-Wextra;-Wpedantic>
)

add_executable(pcb_aoi src/main.cpp)
target_link_libraries(pcb_aoi PRIVATE aoi_core)

add_executable(train_defect_classifier src/train_classifier.cpp)
target_link_libraries(train_defect_classifier PRIVATE aoi_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(aoi_synthetic_test tests/synthetic_test.cpp)
    target_link_libraries(aoi_synthetic_test PRIVATE aoi_core)
    add_test(NAME synthetic_defect_detection COMMAND aoi_synthetic_test)
endif()

