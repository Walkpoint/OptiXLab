#ifndef MATERIAL_DATA_H
#define MATERIAL_DATA_H

#include <cuda_runtime.h>

struct MaterialData
{
    float4 base_color_factor{
        1.0f, 1.0f, 1.0f, 1.0f};

    cudaTextureObject_t base_color_texture = 0;
};

#endif
