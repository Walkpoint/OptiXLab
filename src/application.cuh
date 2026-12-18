#ifndef OPTIX_APPLICATION
#define OPTIX_APPLICATION

#include <cmath>
#include <utility>
#include <iostream>
#include <filesystem>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <optional>
#include <stdexcept>
#include <vector>

#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <optix.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/buffer>
#include <cuda/stream>

#include <Eigen/StdVector>
#include <Eigen/Dense>

#include "scenedata.h"
#include "io/file.h"
#include "io/gltfloader.h"
#include "cudacheck.cuh"
#include "vectormath.cuh"

#include "device.cuh"
#include "host.cuh"
#include "launchparameters.cuh"
#include "record.h"
#include "devicetexture.cuh"

void meshPrimToHostPrim(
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

void scenePixelToPixelPixel(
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

void hostPrimToDevicePrim(
    const std::vector<HostPrim> &host_prims,
    cuda::stream_ref upload_stream,
    cuda::device_memory_pool_ref &upload_pool,
    std::vector<DevicePrim> &device_prims)
{
    device_prims.clear();
    device_prims.reserve(host_prims.size());
    for (const HostPrim &host_prim : host_prims)
    {
        device_prims.push_back(DevicePrim{
            hostBufferToDeviceBuffer(
                host_prim.h_vertices,
                upload_stream,
                upload_pool),
            hostBufferToDeviceBuffer(
                host_prim.h_indices,
                upload_stream,
                upload_pool),
            hostBufferToDeviceBuffer(
                host_prim.h_texcoords,
                upload_stream,
                upload_pool),
            host_prim.material_idx});
    }
}

void hostPixelsToDeviceImage(
    const std::vector<std::vector<std::byte>> &host_pixels,
    const std::vector<std::uint32_t> &widths,
    const std::vector<std::uint32_t> &heights,
    cuda::stream_ref upload_stream,
    std::vector<CUDAArray> &device_images)
{
    for (std::size_t i = 0; i < host_pixels.size(); i++)
    {
        const auto width = widths.at(i);
        const auto height = heights.at(i);

        const std::size_t pitch =
            static_cast<std::size_t>(width) * sizeof(uchar4);

        if (!width || !height || host_pixels[i].size() / pitch != height ||
            host_pixels[i].size() % pitch != 0)
        {
            throw std::runtime_error(
                "Invalid RGBA8 image buffer size");
        }
    }

    device_images.clear();
    device_images.reserve(host_pixels.size());

    const cudaChannelFormatDesc channel_desc =
        cudaCreateChannelDesc<uchar4>();

    for (std::size_t i = 0; i < host_pixels.size(); i++)
    {
        const auto width = widths.at(i);
        const auto height = heights.at(i);
        const std::size_t pitch =
            static_cast<std::size_t>(width) * sizeof(uchar4);

        cudaArray_t array = nullptr;

        CUDA_CHECK(cudaMallocArray(
            &array,
            &channel_desc,
            width,
            height));

        CUDAArray owner(array);

        CUDA_CHECK(cudaMemcpy2DToArrayAsync(
            owner.get(),
            0, 0,
            host_pixels[i].data(),
            pitch,
            pitch,
            height,
            cudaMemcpyHostToDevice,
            upload_stream.get()));

        device_images.push_back(std::move(owner));
    }
}

void deviceImagesToDeviceTextures(
    const std::vector<CUDAArray> &device_images,
    const std::vector<std::uint32_t> &texture_image_idx,
    const std::vector<std::int32_t> &materials_base_color_texture_idx,
    std::vector<CUDATextureObject> &device_textures)
{
    device_textures.clear();
    device_textures.reserve(
        texture_image_idx.size());

    // 临时扁平数组
    std::vector<std::uint8_t> srgb(
        texture_image_idx.size(),
        0);

    for (const auto idx :
         materials_base_color_texture_idx)
    {
        if (idx >= 0)
        {
            srgb.at(idx) = 1;
        }
    }

    for (std::size_t i = 0;
         i < texture_image_idx.size(); i++)
    {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = device_images.at(texture_image_idx[i]).get();

        cudaTextureDesc desc{};
        desc.normalizedCoords = 1;
        desc.readMode = cudaReadModeNormalizedFloat;
        desc.addressMode[0] = cudaAddressModeWrap;
        desc.addressMode[1] = cudaAddressModeWrap;
        desc.filterMode = cudaFilterModeLinear;
        desc.sRGB = srgb[i];

        // 下面填采样 先留空

        cudaTextureObject_t object = 0;

        CUDA_CHECK(cudaCreateTextureObject(
            &object,
            &resource,
            &desc,
            nullptr));

        device_textures.push_back(
            CUDATextureObject(object));
    }
}

void devicePrimToBuildInput(
    const DevicePrim &prim,
    const unsigned int &triangle_flag,
    CUdeviceptr &vertex_buffer,
    OptixBuildInput &input)
{
    vertex_buffer = reinterpret_cast<CUdeviceptr>(prim.d_vertices_.data());
    input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

    auto &triangles = input.triangleArray;
    triangles.vertexBuffers = &vertex_buffer;
    triangles.numVertices = static_cast<unsigned int>(
        prim.d_vertices_.size() / sizeof(float3));
    triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangles.indexBuffer = reinterpret_cast<CUdeviceptr>(prim.d_indices_.data());
    triangles.numIndexTriplets = static_cast<unsigned int>(
        prim.d_indices_.size() / sizeof(uint3));
    triangles.indexStrideInBytes = sizeof(uint3);
    triangles.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    triangles.flags = &triangle_flag;
    triangles.numSbtRecords = 1;
}

void buildGAS(
    OptixDeviceContext context,
    const std::vector<DevicePrim> &device_prims,
    const std::vector<std::uint32_t> &primitive_idx,
    cuda::stream_ref upload_stream,
    cuda::device_memory_pool_ref &upload_pool,
    OptixTraversableHandle &gas_handle,
    std::optional<cuda::device_buffer<std::byte>> &d_gas_output)
{
    if (primitive_idx.empty())
    {
        gas_handle = 0;
        d_gas_output.reset();
        return;
    }
    if (primitive_idx.size() > std::numeric_limits<unsigned int>::max())
        throw std::overflow_error("Too many GAS build inputs");

    const unsigned int count = static_cast<unsigned int>(primitive_idx.size());
    // Build inputs borrow addresses from vertex_buffers and triangle_flag.
    std::vector<CUdeviceptr> vertex_buffers(count);
    std::vector<OptixBuildInput> inputs(count);
    const unsigned int triangle_flag = OPTIX_GEOMETRY_FLAG_NONE;
    for (unsigned int i = 0; i < count; ++i)
    {
        devicePrimToBuildInput(
            device_prims.at(primitive_idx[i]),
            triangle_flag,
            vertex_buffers[i],
            inputs[i]);
    }

    OptixAccelBuildOptions options{};
    options.buildFlags = OPTIX_BUILD_FLAG_NONE;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context, &options, inputs.data(), count, &sizes));

    auto temp = cuda::make_buffer<std::byte>(
        upload_stream, upload_pool, sizes.tempSizeInBytes, cuda::no_init);
    auto output = cuda::make_buffer<std::byte>(
        upload_stream, upload_pool, sizes.outputSizeInBytes, cuda::no_init);

    OptixTraversableHandle handle = 0;
    OPTIX_CHECK(optixAccelBuild(
        context, upload_stream.get(), &options, inputs.data(), count,
        reinterpret_cast<CUdeviceptr>(temp.data()), temp.size(),
        reinterpret_cast<CUdeviceptr>(output.data()), output.size(),
        &handle, nullptr, 0));

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));
    d_gas_output.emplace(std::move(output));
    gas_handle = handle;
}

void createSBTIndices(
    const std::vector<std::vector<std::uint32_t>> &mesh_primitive_idx,
    std::vector<unsigned int> &sbt_offsets,
    std::vector<std::uint32_t> &sbt_primitive_idx)
{
    // Hit records must follow each GAS's build input order, not storage order.
    static_assert(RAY_TYPE_NUM == 1);
    sbt_offsets.resize(mesh_primitive_idx.size());
    sbt_primitive_idx.clear();

    for (std::size_t i = 0; i < mesh_primitive_idx.size(); ++i)
    {
        const auto &indices = mesh_primitive_idx[i];
        if (indices.size() > std::numeric_limits<unsigned int>::max() - sbt_primitive_idx.size())
            throw std::overflow_error("Too many hit records");

        sbt_offsets[i] = static_cast<unsigned int>(sbt_primitive_idx.size());
        sbt_primitive_idx.insert(sbt_primitive_idx.end(), indices.begin(), indices.end());
    }
}

void createOptixInstances(
    const std::vector<SceneNode> &nodes,
    const std::vector<OptixTraversableHandle> &gas_handles,
    const std::vector<unsigned int> &sbt_offsets,
    std::vector<OptixInstance> &optix_instances)
{
    optix_instances.clear();
    for (const SceneNode &node : nodes)
    {
        for (const std::uint32_t mesh_idx : node.mesh_idx)
        {
            const OptixTraversableHandle gas_handle = gas_handles.at(mesh_idx);
            if (!gas_handle)
                continue;

            OptixInstance optix_instance{};
            optix_instance.flags = OPTIX_INSTANCE_FLAG_NONE;
            optix_instance.instanceId = static_cast<unsigned int>(optix_instances.size());
            optix_instance.sbtOffset = sbt_offsets.at(mesh_idx);
            optix_instance.visibilityMask = 255;
            optix_instance.traversableHandle = gas_handle;

            const Eigen::Matrix4f local_to_world =
                node.local_to_world.matrix();

            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 4; ++column)
                {
                    optix_instance.transform[row * 4 + column] =
                        local_to_world(row, column);
                }
            }

            optix_instances.push_back(optix_instance);
        }
    }

    if (optix_instances.empty())
        throw std::runtime_error("No non-empty mesh instances to render");
}

void buildIAS(
    OptixDeviceContext context,
    const std::vector<OptixInstance> &optix_instances,
    cuda::stream_ref upload_stream,
    cuda::device_memory_pool_ref &upload_pool,
    OptixTraversableHandle &ias_handle,
    std::optional<cuda::device_buffer<std::byte>> &d_ias_output)
{
    auto d_instances = cuda::make_buffer<OptixInstance>(
        upload_stream, upload_pool, optix_instances.begin(), optix_instances.end());

    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        reinterpret_cast<CUdeviceptr>(d_instances.data());
    input.instanceArray.numInstances =
        static_cast<unsigned int>(d_instances.size());

    OptixAccelBuildOptions options{};
    options.buildFlags = OPTIX_BUILD_FLAG_NONE;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context, &options, &input, 1, &sizes));

    auto temp = cuda::make_buffer<std::byte>(
        upload_stream, upload_pool, sizes.tempSizeInBytes, cuda::no_init);
    auto output = cuda::make_buffer<std::byte>(
        upload_stream, upload_pool, sizes.outputSizeInBytes, cuda::no_init);

    OptixTraversableHandle handle = 0;
    OPTIX_CHECK(optixAccelBuild(
        context, upload_stream.get(), &options, &input, 1,
        reinterpret_cast<CUdeviceptr>(temp.data()), temp.size(),
        reinterpret_cast<CUdeviceptr>(output.data()), output.size(),
        &handle, nullptr, 0));

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));
    d_ias_output.emplace(std::move(output));
    ias_handle = handle;
}

enum ModuleID : unsigned int
{
    MODULE_RAYGEN,
    MODULE_MISS,
    MODULE_HIT,
    MODULE_COUNT
};

enum ProgramGroupID : unsigned int
{
    PG_RAYGEN,
    PG_MISS_RADIANCE,
    PG_HIT_RADIANCE,
    PG_COUNT
};

void createModule(
    OptixDeviceContext context,
    const OptixModuleCompileOptions &mco,
    const OptixPipelineCompileOptions &pco,
    const std::string &file_path,
    OptixModule &module)
{
    const std::vector<char> data = io::readData(file_path);
    char log[8192]{};
    std::size_t log_size = sizeof(log);

    const OptixResult result = optixModuleCreate(
        context, &mco, &pco, data.data(), data.size(),
        log, &log_size, &module);

    OPTIX_CHECK_LOG(result, log, log_size, "optixModuleCreate: " + file_path);
}

void createProgramGroupDescriptions(
    const std::vector<OptixModule> &modules,
    std::vector<OptixProgramGroupDesc> &descriptions)
{
    descriptions.assign(PG_COUNT, OptixProgramGroupDesc{});

    OptixProgramGroupDesc *pgd = &descriptions[PG_RAYGEN];
    pgd->kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pgd->raygen.module = modules.at(MODULE_RAYGEN);
    pgd->raygen.entryFunctionName = "__raygen__path__trace";

    pgd = &descriptions[PG_MISS_RADIANCE];
    pgd->kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pgd->miss.module = modules.at(MODULE_MISS);
    pgd->miss.entryFunctionName = "__miss__radiance";

    pgd = &descriptions[PG_HIT_RADIANCE];
    pgd->kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd->hitgroup.moduleCH = modules.at(MODULE_HIT);
    pgd->hitgroup.entryFunctionNameCH = "__closesthit__radiance";
}

void createProgramGroups(
    OptixDeviceContext context,
    const std::vector<OptixProgramGroupDesc> &descriptions,
    std::vector<OptixProgramGroup> &groups)
{
    groups.resize(descriptions.size());
    OptixProgramGroupOptions options{};
    char log[8192]{};
    std::size_t log_size = sizeof(log);

    const OptixResult result = optixProgramGroupCreate(
        context, descriptions.data(), static_cast<unsigned int>(descriptions.size()),
        &options, log, &log_size, groups.data());

    if (result != OPTIX_SUCCESS)
    {
        std::string stage = "optixProgramGroupCreate";
        for (const OptixProgramGroupDesc &desc : descriptions)
        {
            const char *entry = nullptr;
            switch (desc.kind)
            {
            case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:
                entry = desc.raygen.entryFunctionName;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_MISS:
                entry = desc.miss.entryFunctionName;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:
                entry = desc.hitgroup.entryFunctionNameCH;
                break;
            default:
                break;
            }
            if (entry)
                stage += std::string("\n  ") + entry;
        }
        OPTIX_CHECK_LOG(result, log, log_size, stage);
    }
}

void createPipeline(
    OptixDeviceContext context,
    const OptixPipelineCompileOptions &pco,
    const OptixPipelineLinkOptions &plo,
    const std::vector<OptixProgramGroup> &groups,
    OptixPipeline &pipeline)
{
    char log[8192]{};
    std::size_t log_size = sizeof(log);

    const OptixResult result = optixPipelineCreate(
        context, &pco, &plo, groups.data(), static_cast<unsigned int>(groups.size()),
        log, &log_size, &pipeline);

    OPTIX_CHECK_LOG(result, log, log_size, "optixPipelineCreate");
}

void createGeometryData(
    const std::vector<DevicePrim> &device_prims,
    std::vector<GeometryData> &geometries)
{
    geometries.clear();
    geometries.reserve(device_prims.size());
    for (const DevicePrim &prim : device_prims)
    {
        GeometryData geometry{};
        geometry.positions =
            reinterpret_cast<const float3 *>(prim.d_vertices_.data());
        geometry.indices =
            reinterpret_cast<const uint3 *>(prim.d_indices_.data());
        if (prim.d_texcoords_.size() != 0)
            geometry.texcoords =
                reinterpret_cast<const float2 *>(prim.d_texcoords_.data());

        geometries.push_back(geometry);
    }
}

void createMaterialData(
    const std::vector<Eigen::Vector4f> &base_color_factors,
    const std::vector<std::int32_t> &base_color_texture_idx,
    const std::vector<CUDATextureObject> &device_textures,
    std::vector<MaterialData> &materials)
{
    if (base_color_factors.size() != base_color_texture_idx.size())
        throw std::runtime_error("Inconsistent material array sizes");

    materials.clear();
    materials.reserve(base_color_factors.size());
    for (std::size_t i = 0; i < base_color_factors.size(); ++i)
    {
        MaterialData material{};
        const Eigen::Vector4f &color = base_color_factors[i];
        material.base_color_factor =
            make_float4(color.x(), color.y(), color.z(), color.w());

        const std::int32_t texture_idx = base_color_texture_idx[i];
        if (texture_idx >= 0)
            material.base_color_texture = device_textures.at(texture_idx).get();

        materials.push_back(material);
    }
}

void bindSBT(
    const cuda::device_buffer<EmptyRecord> &d_rg,
    const cuda::device_buffer<EmptyRecord> &d_ms,
    const cuda::device_buffer<HitRecord> &d_hits,
    OptixShaderBindingTable &sbt)
{
    sbt = {};
    sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(d_rg.data());
    sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(d_ms.data());
    sbt.missRecordCount = static_cast<unsigned int>(d_ms.size());
    sbt.missRecordStrideInBytes = sizeof(EmptyRecord);
    sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(d_hits.data());
    sbt.hitgroupRecordCount = static_cast<unsigned int>(d_hits.size());
    sbt.hitgroupRecordStrideInBytes = sizeof(HitRecord);
}

void run()
{
    CUDA_CHECK(cudaFree(0));
    OPTIX_CHECK(optixInit());

    OptixDeviceContext context;
    OptixDeviceContextOptions context_option = {};
    context_option.logCallbackFunction = optixLogCallback;
#ifdef _DEBUG
    context_option.logCallbackLevel = 4;
    context_option.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
#else
    context_option.logCallbackLevel = 2;
#endif
    OPTIX_CHECK(optixDeviceContextCreate(
        0,
        &context_option,
        &context));

    // On failure the context also destroys any partially created OptiX objects.
    std::unique_ptr<std::remove_pointer_t<OptixDeviceContext>, decltype(&optixDeviceContextDestroy)>
        context_guard(context, &optixDeviceContextDestroy);

    cuda::stream upload_stream{cuda::device_ref{0}};
    cuda::device_memory_pool_ref upload_pool =
        cuda::device_default_memory_pool(cuda::devices[0]);

    SceneData scene_data = io::readGLTF("suzanne.glb");

    // Host resources
    decltype(HostResource::h_prims) h_prims;
    decltype(HostResource::h_mesh_primitive_idx) h_mesh_primitive_idx = scene_data.mesh_primitive_idx;
    decltype(HostResource::h_pixels) h_pixels;
    decltype(HostResource::h_frame_buffer) h_frame_buffer;

    // Device resources
    decltype(DeviceResource::d_prims) d_prims;
    decltype(DeviceResource::d_mesh_primitive_idx) d_mesh_primitive_idx;
    decltype(DeviceResource::d_images) d_images;
    decltype(DeviceResource::d_textures) d_textures;
    decltype(DeviceResource::d_frame_buffer) d_frame_buffer(upload_stream, upload_pool);

    meshPrimToHostPrim(scene_data.primitives, h_prims);
    scenePixelToPixelPixel(scene_data.pixels, h_pixels);
    hostPrimToDevicePrim(h_prims, upload_stream, upload_pool, d_prims);

    hostPixelsToDeviceImage(
        h_pixels,
        scene_data.image_widths,
        scene_data.image_heights,
        upload_stream,
        d_images);

    deviceImagesToDeviceTextures(
        d_images,
        scene_data.texture_image_idx,
        scene_data.materials_base_color_texture_idx,
        d_textures);

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));
    // The mapping stays on the CPU and now indexes d_prims.
    d_mesh_primitive_idx = std::move(h_mesh_primitive_idx);
    h_pixels.clear();
    h_prims.clear();

    std::vector<OptixTraversableHandle> gas_handles(d_mesh_primitive_idx.size(), 0);
    std::vector<std::optional<cuda::device_buffer<std::byte>>> d_gas_outputs(
        d_mesh_primitive_idx.size());
    for (std::size_t i = 0; i < d_mesh_primitive_idx.size(); ++i)
    {
        buildGAS(
            context,
            d_prims,
            d_mesh_primitive_idx[i],
            upload_stream,
            upload_pool,
            gas_handles[i],
            d_gas_outputs[i]);
    }

    std::vector<unsigned int> sbt_offsets;
    std::vector<std::uint32_t> sbt_primitive_idx;
    sbt_primitive_idx.reserve(d_prims.size());
    createSBTIndices(d_mesh_primitive_idx, sbt_offsets, sbt_primitive_idx);

    std::vector<OptixInstance> optix_instances;
    createOptixInstances(scene_data.nodes, gas_handles, sbt_offsets, optix_instances);

    OptixTraversableHandle ias_handle = 0;
    std::optional<cuda::device_buffer<std::byte>> d_ias_output;
    buildIAS(
        context,
        optix_instances,
        upload_stream,
        upload_pool,
        ias_handle,
        d_ias_output);

    OptixModuleCompileOptions mco{};

    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = false;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.numPayloadValues = 2;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "theLaunchParameters";

    // 这里值得注意
    pco.pipelineLaunchParamsSizeInBytes =
        sizeof(LaunchParameters);

    const std::string shader_dir = OPTIX_SHADER_DIR;
    std::vector<std::string> module_paths(MODULE_COUNT);
    module_paths[MODULE_RAYGEN] = shader_dir + "/raygen.optixir";
    module_paths[MODULE_MISS] = shader_dir + "/miss.optixir";
    module_paths[MODULE_HIT] = shader_dir + "/hit.optixir";

    std::vector<OptixModule> modules(MODULE_COUNT);
    for (std::size_t i = 0; i < modules.size(); ++i)
    {
        createModule(context, mco, pco, module_paths[i], modules[i]);
    }

    std::vector<OptixProgramGroupDesc> descriptions;
    createProgramGroupDescriptions(modules, descriptions);

    std::vector<OptixProgramGroup> program_groups;
    createProgramGroups(context, descriptions, program_groups);

    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;
    plo.maxTraversableGraphDepth = 2;

    OptixPipeline pipeline = nullptr;
    createPipeline(context, pco, plo, program_groups, pipeline);

    EmptyRecord rg{}, ms{};
    OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[PG_RAYGEN], &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[PG_MISS_RADIANCE], &ms));

    std::vector<GeometryData> geometries;
    createGeometryData(d_prims, geometries);

    std::vector<MaterialData> materials;
    createMaterialData(
        scene_data.materials_base_color_factors,
        scene_data.materials_base_color_texture_idx,
        d_textures,
        materials);

    std::vector<HitRecord> hits;
    hits.reserve(sbt_primitive_idx.size());
    for (const std::uint32_t primitive_idx : sbt_primitive_idx)
    {
        const DevicePrim &prim = d_prims.at(primitive_idx);
        HitRecord rec{};

        OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[PG_HIT_RADIANCE], &rec));
        rec.data.geometry_data = geometries.at(primitive_idx);
        if (prim.material_idx >= 0)
            rec.data.material_data = materials.at(prim.material_idx);

        hits.push_back(rec);
    }

    auto d_rg = cuda::make_buffer<EmptyRecord>(
        upload_stream, upload_pool, &rg, &rg + 1);
    auto d_ms = cuda::make_buffer<EmptyRecord>(
        upload_stream, upload_pool, &ms, &ms + 1);
    auto d_hits = cuda::make_buffer<HitRecord>(
        upload_stream, upload_pool, hits.begin(), hits.end());

    OptixShaderBindingTable sbt{};
    bindSBT(d_rg, d_ms, d_hits, sbt);

    const unsigned int width = 800;
    const unsigned int height = 600;

    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * height;

    d_frame_buffer =
        cuda::make_buffer<float4>(
            upload_stream,
            upload_pool,
            pixel_count,
            cuda::no_init);

    LaunchParameters params{};

    params.handle = ias_handle;
    params.resolution = make_uint2(width, height);
    params.buffer = d_frame_buffer.data();
    params.cameraP = make_float3(0.0f, 0.0f, 5.0f);
    params.cameraW = make_float3(0.0f, 0.0f, -1.0f);

    const float fov_y = 45.0f;
    const float aspect =
        static_cast<float>(width) / height;
    const float half_height =
        tanf(fov_y * 0.5f * 3.1415926f / 180.0f);
    const float half_width = half_height * aspect;
    params.cameraU = make_float3(half_width, 0.0f, 0.0f);
    params.cameraV = make_float3(0.0f, half_height, 0.0f);

    auto d_params = cuda::make_buffer<LaunchParameters>(
        upload_stream,
        upload_pool,
        &params,
        &params + 1);

    OPTIX_CHECK(optixLaunch(
        pipeline,
        upload_stream.get(),
        reinterpret_cast<CUdeviceptr>(
            d_params.data()),
        sizeof(LaunchParameters),
        &sbt,
        width,
        height,
        1));

    h_frame_buffer.resize(pixel_count);

    CUDA_CHECK(cudaMemcpyAsync(
        h_frame_buffer.data(),
        d_frame_buffer.data(),
        pixel_count * sizeof(float4),
        cudaMemcpyDeviceToHost,
        upload_stream.get()));

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));

    io::savePPM("render.ppm", h_frame_buffer, width, height);

    OPTIX_CHECK(optixPipelineDestroy(pipeline));

    for (OptixProgramGroup pg : program_groups)
    {
        OPTIX_CHECK(optixProgramGroupDestroy(pg));
    }
    for (OptixModule module : modules)
    {
        OPTIX_CHECK(optixModuleDestroy(module));
    }
    OPTIX_CHECK(optixDeviceContextDestroy(context_guard.release()));
}

#endif
