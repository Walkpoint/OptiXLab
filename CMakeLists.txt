# OptiXLab - standalone OptiX renderer.
# Source code lives under src/. The glTF loader and shared scene data are local
# copies so the project can be configured and built without the other projects.
# Project conventions:
# - Scene world coordinates follow glTF: right-handed, Y-up, meters.
# - Node transforms use column vectors and parent_matrix * child_matrix.
# - Matrices use column vectors and column-major storage.
cmake_minimum_required(VERSION 3.27)

# Desktop IDEs may not inherit the shell CUDA path.
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND CMAKE_PROGRAM_PATH "/usr/local/cuda/bin")
endif()

set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "Target CUDA architectures")
project(OptiXLab LANGUAGES CUDA CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()

find_package(CUDAToolkit REQUIRED)
include(FetchContent)

find_package(Eigen3 CONFIG QUIET)
if(NOT TARGET Eigen3::Eigen)
    FetchContent_Declare(eigen
        URL https://deb.debian.org/debian/pool/main/e/eigen3/eigen3_3.4.0.orig.tar.bz2
        URL_HASH SHA256=b4c198460eba6f28d34894e3a5710998818515104d6e74e5cc331ce31e46e626
        SOURCE_SUBDIR headers_only)
    FetchContent_MakeAvailable(eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    target_include_directories(Eigen3::Eigen INTERFACE "${eigen_SOURCE_DIR}")
endif()

find_package(fastgltf 0.9.0 EXACT CONFIG QUIET)
if(NOT TARGET fastgltf::fastgltf)
    FetchContent_Declare(fastgltf
        GIT_REPOSITORY https://github.com/spnda/fastgltf.git
        GIT_TAG v0.9.0
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(fastgltf)
endif()

if(WIN32)
    set(_optix_default "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0")
else()
    set(_optix_default "$ENV{HOME}/SDK/OptiX-9.1")
endif()
set(OPTIX_SDK_ROOT "${_optix_default}"
    CACHE PATH
    "Path to the OptiX SDK root")

find_path(STB_INCLUDE_DIR stb_image.h
    PATHS "${OPTIX_SDK_ROOT}/SDK/support/tinygltf"
    PATH_SUFFIXES stb)
if(NOT STB_INCLUDE_DIR)
    FetchContent_Declare(stb
        URL https://github.com/nothings/stb/archive/f0569113c93ad095470c54bf34a17b36646bbbb5.tar.gz)
    FetchContent_MakeAvailable(stb)
    set(STB_INCLUDE_DIR "${stb_SOURCE_DIR}")
endif()

find_path(OPTIX_INCLUDE_DIR
    NAMES optix.h
    PATHS "${OPTIX_SDK_ROOT}/include")
add_library(OptiXShaders OBJECT
    src/cuda/raygen.cu
    src/cuda/hit.cu
    src/cuda/miss.cu
)

set_target_properties(OptiXShaders PROPERTIES
    CUDA_OPTIX_COMPILATION ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

target_include_directories(OptiXShaders PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPTIX_INCLUDE_DIR}"
)

target_compile_options(OptiXShaders PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>"
)

if(MSVC)
    target_compile_options(OptiXShaders PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
    )
endif()

if(NOT OPTIX_INCLUDE_DIR)
    message(FATAL_ERROR
        "OptiX headers were not found. Set OPTIX_SDK_ROOT to the OptiX SDK root.")
endif()

message(STATUS "OptiX include directory: ${OPTIX_INCLUDE_DIR}")

add_executable(OptiXLab
    src/main.cu
    src/application.cuh

    src/cudacheck.cuh
    src/random.cuh

    src/io/file.h
    src/io/gltfloader.h
    src/io/gltfloader.cpp

    src/vectormath.cuh
    src/host.cuh
    src/device.cuh

    src/hitgroupdata.h
    src/geometrydata.h
    src/materialdata.h
    src/perraydata.cuh

    src/record.h
    src/launchparameters.cuh

    src/primitive.h
    src/scenedata.h

    src/devicetexture.cuh
)

target_include_directories(OptiXLab PRIVATE
    "${STB_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPTIX_INCLUDE_DIR}"
)

target_link_libraries(OptiXLab PRIVATE
    Eigen3::Eigen
    fastgltf::fastgltf
    CUDA::cudart
    CUDA::cuda_driver
    ${CMAKE_DL_LIBS}
)

set_target_properties(OptiXLab PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(MSVC)
    target_compile_options(OptiXLab PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
endif()

set(OPTIX_SHADER_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shaders"
)

add_custom_target(CopyOptiXShaders
    COMMAND ${CMAKE_COMMAND} -E make_directory
    "${OPTIX_SHADER_DIR}"

    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_OBJECTS:OptiXShaders>
    "${OPTIX_SHADER_DIR}"

    COMMAND_EXPAND_LISTS
    VERBATIM
)

add_dependencies(CopyOptiXShaders OptiXShaders)

add_dependencies(OptiXLab CopyOptiXShaders)

target_compile_definitions(OptiXLab PRIVATE
    OPTIX_SHADER_DIR="${OPTIX_SHADER_DIR}"
    OPTIX_DEFAULT_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/suzanne.glb"
)
