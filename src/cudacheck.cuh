#ifndef OPTIXLAB_CUDACHECK_H
#define OPTIXLAB_CUDACHECK_H

// write by codex

#include <cuda_runtime.h>
#include <optix.h>

#include <stdexcept>
#include <string>

inline void cudaCheck(
    cudaError_t result,
    const char *call,
    const char *file,
    int line)
{
    if (result == cudaSuccess)
        return;

    throw std::runtime_error(
        std::string("CUDA error at ") + file + ":" +
        std::to_string(line) + " in " + call + ": " +
        cudaGetErrorName(result) + " - " +
        cudaGetErrorString(result));
}

inline void optixCheck(
    OptixResult result,
    const char *call,
    const char *file,
    int line)
{
    if (result == OPTIX_SUCCESS)
        return;

    throw std::runtime_error(
        std::string("OptiX error at ") + file + ":" +
        std::to_string(line) + " in " + call + ": " +
        optixGetErrorName(result) + " - " +
        optixGetErrorString(result));
}

#define CUDA_CHECK(call) \
    ::cudaCheck((call), #call, __FILE__, __LINE__)

#define OPTIX_CHECK(call) \
    ::optixCheck((call), #call, __FILE__, __LINE__)

#endif
