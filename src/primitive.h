#ifndef PRIMITIVE_H
#define PRIMITIVE_H

#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>
#include <cstdint>

struct Primitive
{
    std::vector<Eigen::Vector3f> positions;
    std::vector<std::uint32_t> indices;
    std::vector<Eigen::Vector2f> texcoords;

    std::int32_t material_idx = -1;
};

#endif
