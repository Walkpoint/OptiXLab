#ifndef DEVICE_TEXTURE
#define DEVICE_TEXTURE

#include <memory>
#include <type_traits>
#include <utility>

#include <cuda.h>
#include <cuda_runtime.h>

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

#endif