#include <optix.h>

#include "launchparameters.cuh"
#include "perraydata.cuh"
#include "vectormath.cuh"
#include "random.cuh"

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

    const unsigned int pixel_idx =
        idx.y * params.resolution.x + idx.x;
    float3 radiance = make_float3(0.0f, 0.0f, 0.0f);

    for (unsigned int s = 0; s < params.samples_per_launch; s++)
    {
        PerRayData prd{};
        float3 throughput = make_float3(1.0f, 1.0f, 1.0f);

        uint2 payload = splitPointer(&prd);

        prd.seed = tea<4>(
            pixel_idx,
            params.sample_base + s);

        const float2 jitter = rng2(prd.seed);
        const float u =
            2.0f * (idx.x + jitter.x) / params.resolution.x - 1.0f;
        const float v =
            2.0f * (idx.y + jitter.y) / params.resolution.y - 1.0f;

        prd.position = params.cameraP;
        prd.direction = normalize3(
            add3(
                params.cameraW,
                add3(
                    scale3(params.cameraU, u),
                    scale3(params.cameraV, v))));

        for (unsigned int depth = 0; depth < params.max_depth; ++depth)
        {
            optixTrace(
                params.handle,
                prd.position,
                prd.direction,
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

            if (!prd.hit)
            {
                radiance = add3(
                    radiance,
                    multiply3(throughput, prd.color));
                break;
            }

            throughput = multiply3(throughput, prd.color);
        }
    }

    radiance = scale3(radiance, 1.0f / params.samples_per_launch);
    params.buffer[pixel_idx] = make_float4(
        radiance.x,
        radiance.y,
        radiance.z,
        1.0f);
}
