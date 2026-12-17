#include <optix.h>
#include <cuda_runtime.h>

#include "perraydata.cuh"

extern "C" __global__ void __miss__radiance()
{
    PerRayData *prd = mergePointer(
        optixGetPayload_0(),
        optixGetPayload_1());

    prd->hit = 0;

    prd->color = make_float3(
        0.1f,
        0.15f,
        0.2f);

    prd->primitive_id = -1;
    prd->instance_id = -1;
}
