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

struct DeviceMesh
{
    DeviceMesh() : gas_handle(0), d_gas(0)
    {
    }

    ~DeviceMesh()
    {
        if (d_gas)
        {
            CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_gas)));
        }
    }

    DeviceMesh(DeviceMesh &&that) noexcept
    {
        operator=(std::move(that));
    }
    DeviceMesh &operator=(const DeviceMesh &) = delete;
    DeviceMesh &operator=(DeviceMesh &) = delete;
    DeviceMesh &operator=(DeviceMesh &&that) noexcept
    {
        if (this != &that)
        {
            gas_handle = that.gas_handle;
            d_gas = that.d_gas;
            prims = std::move(that.prims);

            that.gas_handle = 0;
            that.d_gas = 0;
        }
        return *this;
    }

    OptixTraversableHandle gas_handle;
    CUdeviceptr d_gas;

    std::vector<DevicePrim> prims;
};

#endif
