#ifndef HOST_H
#define HOST_H

#include <vector>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <vector_types.h>

struct HostPrim
{
    std::vector<std::byte> h_vertices;
    std::vector<std::byte> h_indices;
    std::vector<std::byte> h_texcoords;

    std::int32_t material_idx = -1;
};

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

#endif
