#ifndef DEVICE_TEXTURE
#define DEVICE_TEXTURE

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda/stream>
#include <cuda_runtime.h>

#include "cudacheck.cuh"

struct CUDAArrayDeleter
{
    void operator()(
        cudaArray_t array) const noexcept
    {
        cudaFreeArray(array);
    }
};

using CUDAArray = std::unique_ptr<
    std::remove_pointer_t<cudaArray_t>,
    CUDAArrayDeleter>;

class CUDATextureObject
{
public:
    explicit CUDATextureObject(
        cudaTextureObject_t object = 0) noexcept : object_(object)
    {
    }

    ~CUDATextureObject()
    {
        if (object_)
            cudaDestroyTextureObject(object_);
    }

    CUDATextureObject(
        const CUDATextureObject &) = delete;

    CUDATextureObject &operator=(
        const CUDATextureObject &) = delete;

    CUDATextureObject(
        CUDATextureObject &&other) noexcept
        : object_(std::exchange(other.object_, 0))
    {
    }

    CUDATextureObject &operator=(
        CUDATextureObject &&other) noexcept
    {
        std::swap(object_, other.object_);

        return *this;
    }

    [[nodiscard]]
    cudaTextureObject_t get() const noexcept
    {
        return object_;
    }

private:
    cudaTextureObject_t object_ = 0;
};

inline void hostPixelsToDeviceImage(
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

inline void deviceImagesToDeviceTextures(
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

#endif
