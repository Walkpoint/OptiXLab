#include <optix.h>
#include <cuda_runtime.h>

#include "perraydata.cuh"
#include "vectormath.cuh"

extern "C" __global__ void __miss__radiance()
{
    PerRayData *prd = mergePointer(
        optixGetPayload_0(),
        optixGetPayload_1());

    prd->hit = 0;

    const float3 direction = normalize3(optixGetWorldRayDirection());
    const float t = 0.5f * (direction.y + 1.0f);
    prd->color = lerp3(
        make_float3(1.0f, 1.0f, 1.0f),
        make_float3(0.5f, 0.7f, 1.0f),
        t);

    prd->primitive_id = -1;
    prd->instance_id = -1;
}
