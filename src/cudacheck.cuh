#ifndef OPTIXLAB_CUDACHECK_H
#define OPTIXLAB_CUDACHECK_H

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

inline void cudaCheck(cudaError_t result, const char* call, const char* file,
                      int line) {
  if (result == cudaSuccess) return;

  throw std::runtime_error(std::string("CUDA error at ") + file + ":" +
                           std::to_string(line) + " in " + call + ": " +
                           cudaGetErrorName(result) + " - " +
                           cudaGetErrorString(result));
}

inline void optixCheck(OptixResult result, const char* call, const char* file,
                       int line) {
  if (result == OPTIX_SUCCESS) return;

  throw std::runtime_error(std::string("OptiX error at ") + file + ":" +
                           std::to_string(line) + " in " + call + ": " +
                           optixGetErrorName(result) + " - " +
                           optixGetErrorString(result));
}

inline void optixLogCallback(unsigned int level, const char* tag,
                             const char* message, void*) noexcept {
  std::fprintf(stderr, "[OptiX][%u][%s] %s\n", level, tag, message);
}

template <std::size_t N>
inline void optixCheckLog(OptixResult result, const char (&log)[N],
                          std::size_t log_size, const std::string& stage,
                          const char* file, int line) {
  if (result == OPTIX_SUCCESS) return;

  std::string message = std::string("OptiX error at ") + file + ":" +
                        std::to_string(line) + "\nStage: " + stage +
                        "\nError: " + optixGetErrorName(result) + " - " +
                        optixGetErrorString(result);
  if (log[0] != '\0') message += std::string("\nLog:\n") + log;
  if (log_size > N)
    message +=
        "\n[Log truncated, required " + std::to_string(log_size) + " bytes]";

  throw std::runtime_error(message);
}

#define OPTIX_CHECK_LOG(result, log, size, stage) \
  ::optixCheckLog((result), (log), (size), (stage), __FILE__, __LINE__)

#define CUDA_CHECK(call) ::cudaCheck((call), #call, __FILE__, __LINE__)

#define OPTIX_CHECK(call) ::optixCheck((call), #call, __FILE__, __LINE__)

#endif
