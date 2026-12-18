#include "io/gltfloader.h"

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>

#include <filesystem>

#include <iostream>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <variant>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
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
                                                  fastgltf::Options::LoadExternalBuffers |
                                                  fastgltf::Options::LoadExternalImages |
                                                  fastgltf::Options::GenerateMeshIndices);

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
            std::vector<SceneNode> &nodes,
            Eigen::Affine3f parent_to_world)
        {
            const std::uint32_t node_idx =
                static_cast<std::uint32_t>(nodes.size());
            nodes.emplace_back();

            SceneNode &node = nodes[node_idx];
            const fastgltf::Node &asset_node =
                asset.nodes[asset_node_idx];

            node.local_to_parent =
                fastgltfMatrixToEigen(
                    fastgltf::getLocalTransformMatrix(asset_node));
            node.local_to_world =
                parent_to_world * node.local_to_parent;

            if (asset_node.meshIndex)
            {
                node.mesh_idx.push_back(static_cast<std::uint32_t>(*asset_node.meshIndex));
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
                        nodes,
                        node_to_world);
                nodes[node_idx].child_idx.push_back(
                    child_scene_idx);
            }

            return node_idx;
        }

        void setMaterialsToSceneData(
            const fastgltf::Asset &asset,
            std::vector<Eigen::Vector4f> &materials_base_color_factors,
            std::vector<std::int32_t> &materials_base_color_texture_idx)
        {
            const auto count = asset.materials.size();

            materials_base_color_factors.reserve(count);
            materials_base_color_texture_idx.reserve(count);

            for (const auto &material : asset.materials)
            {
                const auto &pbr = material.pbrData;
                const auto &c = pbr.baseColorFactor;
                materials_base_color_factors.emplace_back(
                    c[0], c[1], c[2], c[3]);

                const std::int32_t texture_idx =
                    pbr.baseColorTexture
                        ? static_cast<std::int32_t>(pbr.baseColorTexture->textureIndex)
                        : -1;

                materials_base_color_texture_idx.push_back(texture_idx);
            }
        }

        void setTexturesToSceneData(
            const fastgltf::Asset &asset,
            std::vector<std::uint32_t> &texture_image_idx,
            std::vector<std::int32_t> &texture_sample_idx)
        {
            const auto count = asset.textures.size();

            texture_image_idx.reserve(count);
            texture_sample_idx.reserve(count);

            for (const auto &texture : asset.textures)
            {
                if (!texture.imageIndex)
                {
                    throw std::runtime_error(
                        "Texture has no supported image");
                }

                texture_image_idx.push_back(
                    static_cast<std::uint32_t>(*texture.imageIndex));
                texture_sample_idx.push_back(
                    texture.samplerIndex
                        ? static_cast<std::int32_t>(*texture.samplerIndex)
                        : -1);
            }
        }

        void setSamplersToSceneData(
            const fastgltf::Asset &asset,
            std::vector<std::uint32_t> &sample_wrap_s,
            std::vector<std::uint32_t> &sample_wrap_t,
            std::vector<std::uint32_t> &sample_min_filter,
            std::vector<std::uint32_t> &sample_mag_filter)
        {
            for (const auto &sampler : asset.samplers)
            {
                sample_wrap_s.push_back(
                    static_cast<std::uint32_t>(sampler.wrapS));
                sample_wrap_t.push_back(
                    static_cast<std::uint32_t>(sampler.wrapT));
                sample_min_filter.push_back(
                    sampler.minFilter
                        ? static_cast<std::uint32_t>(*sampler.minFilter)
                        : 0u);
                sample_mag_filter.push_back(
                    sampler.magFilter
                        ? static_cast<std::uint32_t>(*sampler.magFilter)
                        : 0u);
            }
        }

        void setImagesToSceneData(
            const fastgltf::Asset &asset,
            std::vector<std::vector<std::uint8_t>> &pixels,
            std::vector<std::uint32_t> &image_widths,
            std::vector<std::uint32_t> &image_heights)
        {
            const auto count = asset.images.size();
            pixels.reserve(count);
            image_widths.reserve(count);
            image_heights.reserve(count);

            for (const auto &image : asset.images)
            {
                const auto label = "glTF image " + std::to_string(pixels.size());
                std::span<const std::byte> bytes;
                if (const auto *view = std::get_if<fastgltf::sources::BufferView>(&image.data))
                    bytes = fastgltf::DefaultBufferDataAdapter{}(asset, view->bufferViewIndex);
                else if (const auto *array = std::get_if<fastgltf::sources::Array>(&image.data))
                    bytes = {array->bytes.data(), array->bytes.size_bytes()};
                else if (const auto *vec = std::get_if<fastgltf::sources::Vector>(&image.data))
                    bytes = vec->bytes;
                else if (const auto *view = std::get_if<fastgltf::sources::ByteView>(&image.data))
                    bytes = view->bytes;
                else
                    throw std::runtime_error(label + ": unsupported image source");

                if (bytes.empty() || bytes.size() > std::numeric_limits<int>::max())
                    throw std::runtime_error(label + ": invalid encoded size");

                int width = 0, height = 0;
                std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
                    stbi_load_from_memory(
                        reinterpret_cast<const stbi_uc *>(bytes.data()),
                        static_cast<int>(bytes.size()), &width, &height, nullptr, STBI_rgb_alpha),
                    stbi_image_free);
                if (!rgba)
                    throw std::runtime_error(label + ": " + stbi_failure_reason());

                const auto size = static_cast<std::size_t>(width) * height * STBI_rgb_alpha;
                pixels.emplace_back(rgba.get(), rgba.get() + size);
                image_widths.push_back(width);
                image_heights.push_back(height);
            }
        }

        std::uint32_t setNodesToSceneData(
            const fastgltf::Asset &asset,
            std::vector<SceneNode> &nodes)
        {
            const auto root_idx = static_cast<std::uint32_t>(nodes.size());
            nodes.emplace_back();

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

            for (const std::size_t asset_root_idx : root_indices)
            {
                const std::uint32_t child_idx =
                    processFastgltfNode(
                        asset,
                        asset_root_idx,
                        nodes,
                        Eigen::Affine3f::Identity());
                nodes[root_idx]
                    .child_idx.push_back(child_idx);
            }
            return root_idx;
        }

        void setPrimitivesToSceneData(
            const fastgltf::Asset &asset,
            std::vector<Primitive> &primitives,
            std::vector<std::vector<std::uint32_t>> &mesh_primitive_idx)
        {
            mesh_primitive_idx.reserve(asset.meshes.size());
            for (const fastgltf::Mesh &fgltf_mesh : asset.meshes)
            {
                if (fgltf_mesh.primitives.empty())
                    throw std::runtime_error("Mesh has no primitives");
                if (fgltf_mesh.primitives.size() > std::numeric_limits<std::uint32_t>::max() - primitives.size())
                    throw std::overflow_error("Too many primitives");
                auto &indices = mesh_primitive_idx.emplace_back();
                indices.reserve(fgltf_mesh.primitives.size());
                for (const fastgltf::Primitive &fgltf_prim : fgltf_mesh.primitives)
                {
                    if (fgltf_prim.type != fastgltf::PrimitiveType::Triangles)
                        throw std::runtime_error("Only triangle primitives are supported");

                    Primitive prim;
                    if (fgltf_prim.materialIndex)
                        prim.material_idx = static_cast<std::int32_t>(*fgltf_prim.materialIndex);

                    auto position_attr = fgltf_prim.findAttribute("POSITION");
                    if (position_attr == fgltf_prim.attributes.end())
                        throw std::runtime_error("Missing POSITION attribute");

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

                    auto texcoord_attr =
                        fgltf_prim.findAttribute("TEXCOORD_0");
                    if (texcoord_attr != fgltf_prim.attributes.end())
                    {
                        const auto &accessor =
                            asset.accessors[texcoord_attr->accessorIndex];

                        if (accessor.count != prim.positions.size())
                            throw std::runtime_error("TEXCOORD_0 count differs from POSITION");
                        prim.texcoords.reserve(accessor.count);

                        fastgltf::iterateAccessor<fastgltf::math::fvec2>(
                            asset,
                            accessor,
                            [&](const fastgltf::math::fvec2 &uv)
                            {
                                prim.texcoords.emplace_back(
                                    uv[0],
                                    uv[1]);
                            });
                    }

                    if (prim.indices.empty() || prim.indices.size() % 3 != 0)
                        throw std::runtime_error("Invalid triangle index count");
                    for (const auto index : prim.indices)
                        if (index >= prim.positions.size())
                            throw std::runtime_error("Triangle index out of bounds");

                    indices.push_back(static_cast<std::uint32_t>(primitives.size()));
                    primitives.push_back(std::move(prim));
                }
            }
        }
    }

    SceneData readGLTF(const std::string &file_path)
    {
        const auto asset = FastgltfLoaded(file_path);
        const auto error = fastgltf::validate(asset);
        if (error != fastgltf::Error::None)
            throw std::runtime_error("Invalid glTF: " + std::string(fastgltf::getErrorMessage(error)));

        SceneData scene_data;
        setPrimitivesToSceneData(asset, scene_data.primitives, scene_data.mesh_primitive_idx);
        scene_data.root_idx = setNodesToSceneData(asset, scene_data.nodes);
        setMaterialsToSceneData(asset,
            scene_data.materials_base_color_factors,
            scene_data.materials_base_color_texture_idx);
        setTexturesToSceneData(asset,
            scene_data.texture_image_idx,
            scene_data.texture_sample_idx);
        setSamplersToSceneData(asset,
            scene_data.sample_wrap_s,
            scene_data.sample_wrap_t,
            scene_data.sample_min_filter,
            scene_data.sample_mag_filter);
        setImagesToSceneData(asset,
            scene_data.pixels,
            scene_data.image_widths,
            scene_data.image_heights);
        return scene_data;
    }
}
