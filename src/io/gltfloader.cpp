#include "io/gltfloader.h"

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>

#include <filesystem>

#include <iostream>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace io
{
    namespace
    {
        fastgltf::Asset FastgltfLoaded(const std::filesystem::path &file_path)
        {
            fastgltf::Expected<fastgltf::GltfDataBuffer> data = fastgltf::GltfDataBuffer::FromPath(file_path);
            if (data.error() != fastgltf::Error::None)
            {
                throw std::runtime_error("FastgltfLoaded: unable to read" +
                                         file_path.string());
            }

            fastgltf::Parser parser{};
            const std::filesystem::path asset_directory =
                file_path.parent_path().empty()
                    ? std::filesystem::current_path()
                    : file_path.parent_path();
            auto asset_expected = parser.loadGltf(data.get(),
                                                  asset_directory,
                                                  fastgltf::Options::LoadExternalBuffers | fastgltf::Options::GenerateMeshIndices);

            if (asset_expected.error() != fastgltf::Error::None)
            {
                throw std::runtime_error("FastgltfLoaded: unable to read" +
                                         file_path.string());
            }

            fastgltf::Asset asset = std::move(asset_expected.get());

            std::cout << "Successfully loaded glTF with "
                      << asset.meshes.size() << " meshes and "
                      << asset.nodes.size() << " nodes." << std::endl;

            return asset;
        }

        Eigen::Affine3f fastgltfMatrixToEigen(
            const fastgltf::math::nmat4x4 &matrix)
        {
            Eigen::Affine3f result = Eigen::Affine3f::Identity();

            for (int row = 0; row < 4; ++row)
            {
                for (int column = 0; column < 4; ++column)
                    result.matrix()(row, column) =
                        matrix[column][row];
            }

            return result;
        }

        std::uint32_t processFastgltfNode(
            const fastgltf::Asset &asset,
            std::size_t asset_node_idx,
            SceneData &scene_data,
            Eigen::Affine3f parent_to_world)
        {
            const std::uint32_t node_idx =
                static_cast<std::uint32_t>(scene_data.nodes.size());
            scene_data.nodes.emplace_back();

            SceneNode &node = scene_data.nodes[node_idx];
            const fastgltf::Node &asset_node =
                asset.nodes[asset_node_idx];

            node.local_to_parent =
                fastgltfMatrixToEigen(
                    fastgltf::getLocalTransformMatrix(asset_node));
            node.local_to_world =
                parent_to_world * node.local_to_parent;

            if (asset_node.meshIndex)
            {
                node.mesh_idx.push_back(
                    static_cast<std::uint32_t>(
                        *asset_node.meshIndex));
            }

            const Eigen::Affine3f node_to_world =
                node.local_to_world;
            for (const std::size_t child_idx :
                 asset_node.children)
            {
                const std::uint32_t child_scene_idx =
                    processFastgltfNode(
                        asset,
                        child_idx,
                        scene_data,
                        node_to_world);
                scene_data.nodes[node_idx].child_idx.push_back(
                    child_scene_idx);
            }

            return node_idx;
        }

        void setNodesToSceneData(
            const fastgltf::Asset &asset,
            SceneData &scene_data)
        {
            scene_data.root_idx = 0;
            scene_data.nodes.emplace_back();

            std::vector<std::size_t> root_indices;
            if (!asset.scenes.empty())
            {
                const std::size_t scene_idx =
                    asset.defaultScene.value_or(0);
                root_indices =
                    asset.scenes[scene_idx].nodeIndices;
            }
            else
            {
                std::vector<bool> has_parent(
                    asset.nodes.size(),
                    false);

                for (const fastgltf::Node &node : asset.nodes)
                {
                    for (const std::size_t child_idx : node.children)
                        has_parent[child_idx] = true;
                }

                for (std::size_t node_idx = 0;
                     node_idx < asset.nodes.size();
                     ++node_idx)
                {
                    if (!has_parent[node_idx])
                        root_indices.push_back(node_idx);
                }
            }

            for (const std::size_t root_idx : root_indices)
            {
                const std::uint32_t child_idx =
                    processFastgltfNode(
                        asset,
                        root_idx,
                        scene_data,
                        Eigen::Affine3f::Identity());
                scene_data.nodes[scene_data.root_idx]
                    .child_idx.push_back(child_idx);
            }
        }

        std::optional<SceneData> setMeshToSceneData(const fastgltf::Asset &asset)
        {
            SceneData scene_data;
            for (const fastgltf::Mesh &fgltf_mesh : asset.meshes)
            {
                Mesh mesh;
                mesh.name = fgltf_mesh.name;
                for (const fastgltf::Primitive &fgltf_prim : fgltf_mesh.primitives)
                {
                    Primitive prim;

                    auto position_attr = fgltf_prim.findAttribute("POSITION");
                    if (position_attr == fgltf_prim.attributes.end())
                    {
                        std::cerr << "ERROR: primitive has no POSITION attribute, skipped.\n";
                        continue;
                    }

                    const fastgltf::Accessor &position_accessor =
                        asset.accessors[position_attr->accessorIndex];

                    prim.positions.reserve(position_accessor.count);

                    fastgltf::iterateAccessor<fastgltf::math::fvec3>(
                        asset,
                        position_accessor,
                        [&](const fastgltf::math::fvec3 &position)
                        {
                            prim.positions.push_back(
                                Eigen::Vector3f{
                                    position[0],
                                    position[1],
                                    position[2]});
                        });

                    if (fgltf_prim.indicesAccessor)
                    {
                        const fastgltf::Accessor &indices_accessor =
                            asset.accessors[*fgltf_prim.indicesAccessor];

                        prim.indices.resize(indices_accessor.count);
                        fastgltf::copyFromAccessor<std::uint32_t>(
                            asset,
                            indices_accessor,
                            prim.indices.data());
                    }

                    mesh.primitives.push_back(prim);
                }
                scene_data.meshes.push_back(mesh);
            }

            setNodesToSceneData(asset, scene_data);

            return scene_data;
        }
    }

    SceneData readGLTF(const std::string &file_path)
    {
        fastgltf::Asset asset = FastgltfLoaded(file_path);

        auto scene_data = setMeshToSceneData(asset);
        if (!scene_data.has_value())
        {
            throw std::runtime_error(
                "readGLTF: fail to read file");
        }
        return scene_data.value();
    }
}
