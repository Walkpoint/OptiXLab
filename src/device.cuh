#ifndef DEVICE_H
#define DEVICE_H

#include <cuda/buffer>
#include <cstddef>

#include <vector>
#include <stdexcept>
#include <iostream>

#include <cuda_runtime.h>
#include <optix.h>

struct DevicePrim
{
    cuda::device_buffer<std::byte> d_vertices_;
    cuda::device_buffer<std::byte> d_indices_;
    cuda::device_buffer<std::byte> d_texcoords_;

    std::int32_t material_idx = -1;
};

cuda::device_buffer<std::byte> hostBufferToDeviceBuffer(
    const std::vector<std::byte> &h_buffer,
    cuda::stream_ref stream,
    cuda::device_memory_pool_ref &pool)
{
    return cuda::make_buffer<std::byte>(
        stream, pool, h_buffer.begin(), h_buffer.end());
}

struct GAS
{
    OptixTraversableHandle handle;
    cuda::device_buffer<std::byte> d_output;
};

#endif
