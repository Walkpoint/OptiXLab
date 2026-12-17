#ifndef SCENE_DATA_H
#define SCENE_DATA_H

#include <cstdint>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "mesh.h"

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
    std::vector<Mesh> meshes;
};

#endif
