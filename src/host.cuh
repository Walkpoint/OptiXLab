#ifndef HOST_H
#define HOST_H

#include <vector>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <vector_types.h>

#include "primitive.h"

struct HostPrim
{
    std::vector<std::byte> h_vertices;
    std::vector<std::byte> h_indices;
    std::vector<std::byte> h_texcoords;

    std::int32_t material_idx = -1;
};

// 仅仅作标记作用
struct HostResource
{
    std::vector<HostPrim> h_prims;
    std::vector<std::vector<std::uint32_t>> h_mesh_primitive_idx;
    std::vector<std::vector<std::byte>> h_pixels;
    std::vector<float4> h_frame_buffer;
};

template <typename T>
std::vector<std::byte> createHostBuffer(const std::vector<T> &v)
{
    std::vector<std::byte> buffer(sizeof(T) * v.size());
    if (!buffer.empty())
    {
        std::memcpy(buffer.data(), v.data(), buffer.size());
    }
    return buffer;
}

inline void meshPrimToHostPrim(
    std::vector<Primitive> mesh_prims,
    std::vector<HostPrim> &host_prims)
{
    host_prims.clear();
    host_prims.reserve(mesh_prims.size());
    for (const Primitive &prim : mesh_prims)
    {
        host_prims.push_back(HostPrim{
            createHostBuffer(prim.positions),
            createHostBuffer(prim.indices),
            createHostBuffer(prim.texcoords),
            prim.material_idx});
    }
}

inline void scenePixelToPixelPixel(
    std::vector<std::vector<std::uint8_t>> &pixels,
    std::vector<std::vector<std::byte>> &host_pixels)
{
    // 注意这里不能整块复制
    host_pixels.reserve(pixels.size());
    for (const auto &pixels : pixels)
    {
        host_pixels.push_back(
            createHostBuffer(pixels));
    }
}

#endif
