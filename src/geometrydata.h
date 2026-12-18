#ifndef GEOMETRY_DATA_H
#define GEOMETRY_DATA_H

#include <cuda_runtime.h>

struct GeometryData
{
    const float3 *positions = nullptr;
    const uint3 *indices = nullptr;
    const float2 *texcoords = nullptr;
};

#endif
