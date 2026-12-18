#ifndef SCENE_DATA_H
#define SCENE_DATA_H

#include <cstdint>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "primitive.h"

struct SceneNode
{
    std::vector<std::uint32_t> mesh_idx;
    std::vector<std::uint32_t> child_idx;

    // local -> parent and local -> world, including translation, rotation and
    // scale.
    Eigen::Affine3f local_to_parent =
        Eigen::Affine3f::Identity();

    Eigen::Affine3f local_to_world =
        Eigen::Affine3f::Identity();
};

struct SceneData
{
    std::uint32_t root_idx = 0;
    std::vector<SceneNode> nodes;
    // mesh_primitive_idx[mesh_idx][local_idx] indexes the flat primitive array.
    std::vector<std::vector<std::uint32_t>> mesh_primitive_idx;
    std::vector<Primitive> primitives;

    // 开始加材质和纹理

    std::vector<std::vector<std::uint8_t>> pixels;

    std::vector<std::uint32_t> image_widths;
    std::vector<std::uint32_t> image_heights;

    // 还没正式使用 留在这里占位
    std::vector<std::uint32_t> sample_wrap_s;
    std::vector<std::uint32_t> sample_wrap_t;
    std::vector<std::uint32_t> sample_min_filter;
    std::vector<std::uint32_t> sample_mag_filter;

    std::vector<std::uint32_t> texture_image_idx;
    std::vector<std::int32_t> texture_sample_idx;

    std::vector<Eigen::Vector4f> materials_base_color_factors;
    std::vector<std::int32_t> materials_base_color_texture_idx;
};

#endif
