#ifndef GEOMETRY_DATA_H
#define GEOMETRY_DATA_H

#include <cuda_runtime.h>

struct GeometryData
{
    float3 *positions;
    uint3 *indices;
};

#endif
