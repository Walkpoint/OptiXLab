#ifndef HOST_H
#define HOST_H

#include <vector>
#include <cstdint>
#include <cstring>
#include <cstddef>

struct HostPrim
{
    std::vector<std::byte> h_vertices;
    std::vector<std::byte> h_indices;
    std::vector<std::byte> h_texcoords;

    std::int32_t material_idx = -1;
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

struct HostMesh
{
    std::vector<HostPrim> prims;
};

#endif
