cmake_minimum_required(VERSION 3.16) #set required Cmake version to build project

project(GPUTensorCompiler LANGUAGES CXX) #names project GPUTesnorCompiler and specifies C++

set(CMAKE_CXX_STANDARD 17) #tells Cmake to use C++ 17
set(CMAKE_CXX_STANDARD_REQUIRED ON) #dont fall back to older standard of C++

add_executable(compiler_test
    compiler/src/main.cpp
    compiler/src/ir.cpp
    compiler/src/analysis.cpp
    compiler/src/fusion.cpp
    compiler/src/codegen.cpp
    compiler/src/hardware.cpp
    compiler/src/cost_model.cpp
    compiler/src/scheduler.cpp
) #tells Cmake to make an executable called compiler_test by compiling and linking the source files main.cpp and ir.cpp

target_include_directories(compiler_test PRIVATE
    compiler/include
) #tells compiler where to search for header files when building compiler_test, private means include directory used by this target only and not others
#public means include directory used by this target and others that depend on said target

#cmake -S . -B build (-S specifies where CmakeLists.txt is and . is the directory so . means current directory but could do ~/projects/gpu-tensor-compiler instead of . if in home)
# -B build specifies that generated build files should go in directory called build
#this statement configures project and generates build instructions doesnt compile

#cmake --build build - this compiles and links code and change build based on directory for repo root use build if already in build use . and so on
#execute program with ./build/compiler_test