cmake_minimum_required(VERSION 3.18.2)
project(avionics_core_cpp LANGUAGES CXX)

option(AVIONICS_BUILD_PYTHON "Build the pybind11 extension" ON)

add_library(avionics_core STATIC flight_safety.cpp)
target_compile_features(avionics_core PUBLIC cxx_std_17)
target_include_directories(avionics_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(avionics_core PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(AVIONICS_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    set(PYBIND11_FINDPYTHON ON)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    find_package(pybind11 CONFIG REQUIRED HINTS "${pybind11_cmake_dir}")
    pybind11_add_module(_avionics_core bindings.cpp)
    target_link_libraries(_avionics_core PRIVATE avionics_core)
    install(TARGETS _avionics_core
        LIBRARY DESTINATION avionics_core_cpp
        RUNTIME DESTINATION avionics_core_cpp
    )
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(avionics_native_check native_check.cpp)
    target_link_libraries(avionics_native_check PRIVATE avionics_core)
    add_test(NAME avionics_native_check COMMAND avionics_native_check)
endif()
