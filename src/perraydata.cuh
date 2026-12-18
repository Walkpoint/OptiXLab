#ifndef RAY_GEN_H
#define RAY_GEN_H

#include <cuda_runtime.h>

#include <cstdint>

struct __align__(16) PerRayData {
  float3 color;
  float3 position;
  float3 normal;
  float3 direction;
  float t;

  int primitive_id;
  int instance_id;
  int hit;

  unsigned int seed;
};

union Payload {
  PerRayData* ptr;
  uint2 dat;
};

__device__ __forceinline__ uint2 splitPointer(PerRayData* ptr) {
  Payload payload;

  payload.ptr = ptr;

  return payload.dat;
}

__device__ __forceinline__ PerRayData* mergePointer(unsigned int p0,
                                                    unsigned int p1) {
  Payload payload;

  payload.dat.x = p0, payload.dat.y = p1;

  return payload.ptr;
}

// 这里遇到没见过的内存布局了 optixTrace 的 payload 是 32 位寄存器，而 device
// 指针是 64 位 回头再好好了解

#endif
