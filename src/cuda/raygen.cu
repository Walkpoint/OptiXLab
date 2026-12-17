#include <optix.h>

#include "launchparameters.cuh"
#include "perraydata.cuh"
#include "vectormath.cuh"

extern "C"
{
    __constant__ LaunchParameters
        theLaunchParameters;
}

extern "C" __global__ void
__raygen__path__trace()
{
    const uint3 idx = optixGetLaunchIndex();

    const LaunchParameters &params =
        theLaunchParameters;

    const float u =
        2.0f * (idx.x + 0.5f) / params.resolution.x - 1.0f;

    const float v =
        2.0f * (idx.y + 0.5f) / params.resolution.y - 1.0f;

    const float3 origin = params.cameraP;

    const float3 direction = normalize3(
        add3(
            params.cameraW,
            add3(
                scale3(params.cameraU, u),
                scale3(params.cameraV, v))));

    PerRayData prd{};

    uint2 payload = splitPointer(&prd);

    optixTrace(
        params.handle,
        origin,
        direction,
        0.0001f,
        1.0e16f,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        RAY_TYPE_RADIANCE,
        RAY_TYPE_NUM,
        RAY_TYPE_RADIANCE,
        payload.x,
        payload.y);

    const unsigned int pixel_idx =
        idx.y * params.resolution.x + idx.x;

    params.buffer[pixel_idx] = make_float4(
        prd.color.x,
        prd.color.y,
        prd.color.z,
        1.0f);
}
