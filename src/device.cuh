#ifndef DEVICE_H
#define DEVICE_H

#include <cuda_runtime.h>
#include <optix.h>

#include <cstddef>
#include <cstdint>
#include <cuda/buffer>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "devicetexture.cuh"
#include "host.cuh"

struct DevicePrim {
  cuda::device_buffer<std::byte> d_vertices_;
  cuda::device_buffer<std::byte> d_indices_;
  cuda::device_buffer<std::byte> d_texcoords_;

  std::int32_t material_idx = -1;
};

// 仅仅作标记作用
struct DeviceResource {
  std::vector<DevicePrim> d_prims;
  // CPU-side mapping into d_prims.
  std::vector<std::vector<std::uint32_t>> d_mesh_primitive_idx;
  std::vector<CUDAArray> d_images;
  std::vector<CUDATextureObject> d_textures;
  cuda::device_buffer<float4> d_frame_buffer;
};

cuda::device_buffer<std::byte> hostBufferToDeviceBuffer(
    const std::vector<std::byte>& h_buffer, cuda::stream_ref stream,
    cuda::device_memory_pool_ref& pool) {
  return cuda::make_buffer<std::byte>(stream, pool, h_buffer.begin(),
                                      h_buffer.end());
}

inline void hostPrimToDevicePrim(const std::vector<HostPrim>& host_prims,
                                 cuda::stream_ref upload_stream,
                                 cuda::device_memory_pool_ref& upload_pool,
                                 std::vector<DevicePrim>& device_prims) {
  device_prims.clear();
  device_prims.reserve(host_prims.size());
  for (const HostPrim& host_prim : host_prims) {
    device_prims.push_back(
        DevicePrim{hostBufferToDeviceBuffer(host_prim.h_vertices, upload_stream,
                                            upload_pool),
                   hostBufferToDeviceBuffer(host_prim.h_indices, upload_stream,
                                            upload_pool),
                   hostBufferToDeviceBuffer(host_prim.h_texcoords,
                                            upload_stream, upload_pool),
                   host_prim.material_idx});
  }
}

#endif
