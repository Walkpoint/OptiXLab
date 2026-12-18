#ifndef DEVICE_H
#define DEVICE_H

#include <cuda/buffer>
#include <cstddef>
#include <cstdint>

#include <vector>
#include <stdexcept>
#include <iostream>

#include <cuda_runtime.h>
#include <optix.h>

#include "devicetexture.cuh"

struct DevicePrim
{
    cuda::device_buffer<std::byte> d_vertices_;
    cuda::device_buffer<std::byte> d_indices_;
    cuda::device_buffer<std::byte> d_texcoords_;

    std::int32_t material_idx = -1;
};

struct DeviceResource
{
    std::vector<DevicePrim> d_prims;
    // CPU-side mapping into d_prims.
    std::vector<std::vector<std::uint32_t>> d_mesh_primitive_idx;
    std::vector<CUDAArray> d_images;
    std::vector<CUDATextureObject> d_textures;
    cuda::device_buffer<float4> d_frame_buffer;
};

cuda::device_buffer<std::byte> hostBufferToDeviceBuffer(
    const std::vector<std::byte> &h_buffer,
    cuda::stream_ref stream,
    cuda::device_memory_pool_ref &pool)
{
    return cuda::make_buffer<std::byte>(
        stream, pool, h_buffer.begin(), h_buffer.end());
}

#endif
