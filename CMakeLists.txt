cmake_minimum_required(VERSION 3.21)
project(cafest LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# One target per C++ core. Only element-wise stages live here (no FFT / linear algebra).
pybind11_add_module(_probe MODULE src/cpp/probe.cpp)
target_compile_options(_probe PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS _probe LIBRARY DESTINATION cafest)

pybind11_add_module(_bank MODULE src/cpp/bank.cpp)
target_compile_options(_bank PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS _bank LIBRARY DESTINATION cafest)
