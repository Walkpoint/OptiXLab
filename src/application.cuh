#ifndef OPTIX_APPLICATION
#define OPTIX_APPLICATION

#include <algorithm>
#include <cmath>
#include <utility>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <limits>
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
#include "io/gltfloader.h"
#include "cudacheck.cuh"
#include "vectormath.cuh"

#include "device.cuh"
#include "host.cuh"
#include "launchparameters.cuh"
#include "record.h"
#include "devicetexture.cuh"

std::vector<char> readData(std::string const &file_name)
{
    std::ifstream file_stream(file_name, std::ios::binary);

    if (file_stream.fail())
    {
        throw std::runtime_error(
            "ERROR: readData() Failed to open file " + file_name + '\n');
    }

    file_stream.seekg(0, file_stream.end);
    std::streamsize size = file_stream.tellg();
    file_stream.seekg(0, file_stream.beg);

    if (size <= 0)
    {
        throw std::runtime_error(
            "ERROR: readData() File size of " +
            file_name +
            " is <= 0.\n");
    }

    std::vector<char> data(size);

    file_stream.read(data.data(), size);

    if (file_stream.fail())
    {
        throw std::runtime_error(
            "ERROR: readData() Failed to read file" +
            file_name +
            '\n');
    }

    return data;
}

void savePPM(const std::string &path,
             const std::vector<float4> &pixels,
             unsigned int width,
             unsigned int height)
{
    std::ofstream file(
        path,
        std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Failed to create image: " + path);
    }

    file << "P6\n"
         << width << " " << height << "\n"
         << "255\n";

    auto toByte = [](float value)
    {
        value = std::clamp(
            value, 0.0f, 1.0f);

        value = value <= 0.0031308f
                    ? 12.92f * value
                    : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;

        return static_cast<std::uint8_t>(
            value * 255.0f + 0.5f);
    };

    for (unsigned int row = 0; row < height; ++row)
    {
        const unsigned int y =
            height - 1 - row;

        for (unsigned int x = 0; x < width; x++)
        {
            const float4 &pixel =
                pixels[y * width + x];

            const std::uint8_t rgb[3] =
                {
                    toByte(pixel.x),
                    toByte(pixel.y),
                    toByte(pixel.z)};
            file.write(
                reinterpret_cast<const char *>(rgb),
                sizeof(rgb));
        }
    }

    if (!file)
    {
        throw std::runtime_error(
            "Failed to write image: " +
            path);
    }
}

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

        resource.resType =
            cudaResourceTypeArray;
        resource.res.array.array =
            device_images.at(texture_image_idx[i]).get();

        cudaTextureDesc desc{};

        desc.normalizedCoords = 1;

        desc.readMode =
            cudaReadModeNormalizedFloat;

        desc.addressMode[0] =
            cudaAddressModeWrap;

        desc.addressMode[1] =
            cudaAddressModeWrap;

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

void run()
{
    CUDA_CHECK(cudaFree(0));
    OPTIX_CHECK(optixInit());

    OptixDeviceContext context;
    OptixDeviceContextOptions context_option = {};
    OPTIX_CHECK(optixDeviceContextCreate(
        0,
        &context_option,
        &context));

    cuda::stream upload_stream{cuda::device_ref{0}};
    cuda::device_memory_pool_ref upload_pool =
        cuda::device_default_memory_pool(cuda::devices[0]);

    std::optional<cuda::device_buffer<OptixInstance>>
        d_instances;
    std::optional<cuda::device_buffer<std::byte>>
        d_ias_temp;
    std::optional<cuda::device_buffer<std::byte>>
        d_ias_output;
    OptixTraversableHandle ias_handle = 0;

    SceneData scene_data = io::readGLTF("suzanne.glb");

    std::vector<HostPrim> host_prims;
    meshPrimToHostPrim(scene_data.primitives, host_prims);

    std::vector<std::vector<std::uint32_t>> host_mesh_primitive_idx = scene_data.mesh_primitive_idx;

    std::vector<std::vector<std::byte>> h_pixels;
    scenePixelToPixelPixel(scene_data.pixels, h_pixels);

    if (scene_data.materials_base_color_factors.size() !=
        scene_data.materials_base_color_texture_idx.size())
    {
        throw std::runtime_error("Inconsistent material array sizes");
    }
    std::vector<std::byte> h_base_color_factors =
        createHostBuffer(scene_data.materials_base_color_factors);
    std::vector<std::byte> h_base_color_texture_idx =
        createHostBuffer(scene_data.materials_base_color_texture_idx);

    std::vector<DevicePrim> device_prims;
    hostPrimToDevicePrim(host_prims, upload_stream, upload_pool, device_prims);

    std::vector<CUDAArray> device_images;
    hostPixelsToDeviceImage(
        h_pixels,
        scene_data.image_widths,
        scene_data.image_heights,
        upload_stream,
        device_images);

    std::vector<CUDATextureObject> device_textures;
    deviceImagesToDeviceTextures(
        device_images,
        scene_data.texture_image_idx,
        scene_data.materials_base_color_texture_idx,
        device_textures);

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));
    // The mapping stays on the CPU and now indexes device_prims.
    const std::vector<std::vector<std::uint32_t>> device_mesh_primitive_idx =
        std::move(host_mesh_primitive_idx);
    h_pixels.clear();
    host_prims.clear();

    // Hit records must follow each GAS's build input order, not storage order.
    static_assert(RAY_TYPE_NUM == 1);
    std::vector<std::optional<GAS>> gases(device_mesh_primitive_idx.size());
    std::vector<unsigned int> sbt_offsets(device_mesh_primitive_idx.size());
    std::vector<std::uint32_t> sbt_primitive_idx;
    sbt_primitive_idx.reserve(device_prims.size());
    for (std::size_t i = 0; i < device_mesh_primitive_idx.size(); ++i)
    {
        const auto &indices = device_mesh_primitive_idx[i];
        if (indices.empty())
            continue;
        if (indices.size() > std::numeric_limits<unsigned int>::max() - sbt_primitive_idx.size())
            throw std::overflow_error("Too many hit records");

        const unsigned int count = static_cast<unsigned int>(indices.size());
        // Each build input points into this fixed-size array of device addresses.
        std::vector<CUdeviceptr> vertex_buffers(count);
        std::vector<OptixBuildInput> inputs(count);
        const unsigned int triangle_flag = OPTIX_GEOMETRY_FLAG_NONE;
        for (unsigned int j = 0; j < count; ++j)
        {
            const DevicePrim &prim = device_prims.at(indices[j]);
            vertex_buffers[j] = reinterpret_cast<CUdeviceptr>(prim.d_vertices_.data());
            OptixBuildInput &prim_input = inputs[j];
            prim_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            prim_input.triangleArray.vertexBuffers = &vertex_buffers[j];
            // device_buffer::size() is measured in bytes.
            prim_input.triangleArray.numVertices =
                static_cast<unsigned int>(
                    prim.d_vertices_.size() / sizeof(float3));
            prim_input.triangleArray.vertexFormat =
                OPTIX_VERTEX_FORMAT_FLOAT3;
            prim_input.triangleArray.indexBuffer =
                reinterpret_cast<CUdeviceptr>(prim.d_indices_.data());
            prim_input.triangleArray.numIndexTriplets =
                static_cast<unsigned int>(
                    prim.d_indices_.size() /
                    (sizeof(std::uint32_t) * 3));
            prim_input.triangleArray.indexStrideInBytes =
                sizeof(std::uint32_t) * 3;
            prim_input.triangleArray.indexFormat =
                OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
            prim_input.triangleArray.flags = &triangle_flag;
            prim_input.triangleArray.numSbtRecords = 1;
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
        gases[i].emplace(GAS{handle, std::move(output)});

        sbt_offsets[i] = static_cast<unsigned int>(sbt_primitive_idx.size());
        sbt_primitive_idx.insert(sbt_primitive_idx.end(), indices.begin(), indices.end());
    }

    std::vector<OptixInstance> optix_instances;
    for (const SceneNode &node : scene_data.nodes)
    {
        for (const std::uint32_t mesh_idx : node.mesh_idx)
        {
            const auto &gas = gases.at(mesh_idx);
            if (!gas)
                continue;

            OptixInstance optix_instance{};
            optix_instance.flags = OPTIX_INSTANCE_FLAG_NONE;
            optix_instance.instanceId = static_cast<unsigned int>(optix_instances.size());
            optix_instance.sbtOffset = sbt_offsets[mesh_idx];
            optix_instance.visibilityMask = 255;
            optix_instance.traversableHandle = gas->handle;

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

    d_instances.emplace(
        cuda::make_buffer<OptixInstance>(
            upload_stream,
            upload_pool,
            optix_instances.begin(),
            optix_instances.end()));

    OptixBuildInput ias_input = {};
    ias_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    ias_input.instanceArray.instances =
        reinterpret_cast<CUdeviceptr>(
            d_instances->data());
    ias_input.instanceArray.numInstances =
        static_cast<unsigned int>(
            d_instances->size());

    OptixAccelBuildOptions ias_option = {};
    ias_option.buildFlags = OPTIX_BUILD_FLAG_NONE;
    ias_option.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes ias_buffer_size;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context,
        &ias_option,
        &ias_input,
        1,
        &ias_buffer_size));

    d_ias_temp.emplace(
        cuda::make_buffer<std::byte>(
            upload_stream,
            upload_pool,
            ias_buffer_size.tempSizeInBytes,
            cuda::no_init));
    d_ias_output.emplace(
        cuda::make_buffer<std::byte>(
            upload_stream,
            upload_pool,
            ias_buffer_size.outputSizeInBytes,
            cuda::no_init));

    OPTIX_CHECK(optixAccelBuild(
        context,
        upload_stream.get(),
        &ias_option,
        &ias_input,
        1,
        reinterpret_cast<CUdeviceptr>(
            d_ias_temp->data()),
        d_ias_temp->size(),
        reinterpret_cast<CUdeviceptr>(
            d_ias_output->data()),
        d_ias_output->size(),
        &ias_handle,
        nullptr,
        0));

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));
    d_ias_temp.reset();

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

    OptixModule hit_module = nullptr;

    std::vector<char> hit_data =
        readData(shader_dir + "/hit.optixir");

    OPTIX_CHECK(optixModuleCreate(
        context,
        &mco,
        &pco,
        hit_data.data(),
        hit_data.size(),
        nullptr,
        nullptr,
        &hit_module));
    OptixModule raygen_module = nullptr;
    std::vector<char> raygen_data =
        readData(shader_dir + "/raygen.optixir");

    OPTIX_CHECK(optixModuleCreate(
        context,
        &mco,
        &pco,
        raygen_data.data(),
        raygen_data.size(),
        nullptr,
        nullptr,
        &raygen_module));
    OptixModule miss_module = nullptr;
    std::vector<char> miss_data =
        readData(shader_dir + "/miss.optixir");

    OPTIX_CHECK(optixModuleCreate(
        context,
        &mco,
        &pco,
        miss_data.data(),
        miss_data.size(),
        nullptr,
        nullptr,
        &miss_module));

    OptixProgramGroupDesc raygen_desc{};
    raygen_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygen_desc.raygen.module = raygen_module;
    raygen_desc.raygen.entryFunctionName =
        "__raygen__path__trace";

    OptixProgramGroupDesc miss_desc{};
    miss_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    miss_desc.miss.module = miss_module;
    miss_desc.miss.entryFunctionName =
        "__miss__radiance";

    OptixProgramGroupDesc hit_desc{};
    hit_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hit_desc.hitgroup.moduleCH = hit_module;
    hit_desc.hitgroup.entryFunctionNameCH =
        "__closesthit__radiance";

    const int PG_COUNT = 3;
    OptixProgramGroup program_groups[PG_COUNT] = {};
    const OptixProgramGroupDesc descriptions[PG_COUNT] = {
        raygen_desc, miss_desc, hit_desc};
    OptixProgramGroupOptions pgo{};
    OPTIX_CHECK(optixProgramGroupCreate(
        context, descriptions, PG_COUNT, &pgo,
        nullptr, nullptr, program_groups));

    OptixPipelineLinkOptions plo{};

    plo.maxTraceDepth = 1;
    plo.maxTraversableGraphDepth = 2;

    OptixPipeline pipeline = nullptr;
    char pipeline_log[8192]{};
    size_t pipeline_log_size =
        sizeof(pipeline_log);

    OptixResult pipeline_result =
        optixPipelineCreate(
            context,
            &pco,
            &plo,
            program_groups,
            PG_COUNT,
            pipeline_log,
            &pipeline_log_size,
            &pipeline);
    pipeline_log[sizeof(pipeline_log) - 1] = '\0';

    if (pipeline_log[0] != '\0')
    {
        std::cerr << pipeline_log << '\n';
    }

    OPTIX_CHECK(pipeline_result);

    EmptyRecord rg{}, ms{};
    OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[0], &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[1], &ms));

    std::vector<HitRecord> hits;
    hits.reserve(sbt_primitive_idx.size());
    for (const std::uint32_t primitive_idx : sbt_primitive_idx)
    {
        const DevicePrim &prim = device_prims.at(primitive_idx);
        HitRecord rec{};

        auto &geo = rec.data.geometry_data;
        OPTIX_CHECK(optixSbtRecordPackHeader(program_groups[2], &rec));
        geo.positions =
            reinterpret_cast<const float3 *>(prim.d_vertices_.data());
        geo.indices =
            reinterpret_cast<const uint3 *>(prim.d_indices_.data());
        geo.texcoords =
            prim.d_texcoords_.size() != 0
                ? reinterpret_cast<const float2 *>(prim.d_texcoords_.data())
                : nullptr;

        auto &mat = rec.data.material_data;
        const int m = prim.material_idx;

        if (m >= 0)
        {
            if (static_cast<std::size_t>(m) >= scene_data.materials_base_color_factors.size())
                throw std::out_of_range("Invalid primitive material index");
            static_assert(
                sizeof(Eigen::Vector4f) == sizeof(float4));
            std::memcpy(
                &mat.base_color_factor,
                h_base_color_factors.data() + m * sizeof(float4),
                sizeof(float4));

            std::int32_t t;
            std::memcpy(
                &t,
                h_base_color_texture_idx.data() + m * sizeof(t),
                sizeof(t));

            if (t >= 0)
            {
                mat.base_color_texture =
                    device_textures.at(t).get();
            }
        }

        hits.push_back(rec);
    }

    auto d_rg = cuda::make_buffer<EmptyRecord>(
        upload_stream, upload_pool, &rg, &rg + 1);
    auto d_ms = cuda::make_buffer<EmptyRecord>(
        upload_stream, upload_pool, &ms, &ms + 1);
    auto d_hits = cuda::make_buffer<HitRecord>(
        upload_stream, upload_pool, hits.begin(), hits.end());

    OptixShaderBindingTable sbt{};
    sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(d_rg.data());
    sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(d_ms.data());
    sbt.missRecordCount = 1;
    sbt.missRecordStrideInBytes = sizeof(EmptyRecord);
    sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(d_hits.data());
    sbt.hitgroupRecordCount = static_cast<unsigned int>(hits.size());
    sbt.hitgroupRecordStrideInBytes = sizeof(HitRecord);

    const unsigned int width = 800;
    const unsigned int height = 600;

    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * height;

    auto d_frame_buffer =
        cuda::make_buffer<float4>(
            upload_stream,
            upload_pool,
            pixel_count,
            cuda::no_init);

    LaunchParameters params{};

    params.handle = ias_handle;
    params.resolution = make_uint2(width, height);
    params.buffer = d_frame_buffer.data();

    params.cameraP = make_float3(
        0.0f, 0.0f, 5.0f);
    params.cameraW = make_float3(
        0.0f, 0.0f, -1.0f);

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

    std::vector<float4> h_frame_buffer(pixel_count);

    CUDA_CHECK(cudaMemcpyAsync(
        h_frame_buffer.data(),
        d_frame_buffer.data(),
        pixel_count * sizeof(float4),
        cudaMemcpyDeviceToHost,
        upload_stream.get()));

    CUDA_CHECK(cudaStreamSynchronize(upload_stream.get()));

    savePPM("render.ppm", h_frame_buffer, width, height);

    OPTIX_CHECK(optixPipelineDestroy(pipeline));

    for (OptixProgramGroup pg : program_groups)
    {
        OPTIX_CHECK(optixProgramGroupDestroy(pg));
    }
    OPTIX_CHECK(optixModuleDestroy(hit_module));
    OPTIX_CHECK(optixModuleDestroy(miss_module));
    OPTIX_CHECK(optixModuleDestroy(raygen_module));
    OPTIX_CHECK(optixDeviceContextDestroy(context));
}

#endif
