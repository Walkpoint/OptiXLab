#pragma once

#ifndef LAUNCHPARAMETERS_CUH
#define LAUNCHPARAMETERS_CUH

#include <optix.h>
#include <cuda_runtime.h>

struct __align__(16) LaunchParameters
{
    OptixTraversableHandle handle;

    float3 cameraP;
    float3 cameraU;
    float3 cameraV;
    float3 cameraW;

    uint2 resolution;

    float4 *buffer;

    unsigned int samples_per_launch;
    unsigned int sample_base;
    unsigned int max_depth;
};

enum RayType : unsigned int
{
    RAY_TYPE_RADIANCE = 0,

    RAY_TYPE_NUM
};

#endif
