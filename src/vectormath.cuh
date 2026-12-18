#ifndef OPTIXLAB_VECTORMATH_H
#define OPTIXLAB_VECTORMATH_H

// write by codex

#include <cuda_runtime.h>

#include <cmath>

#if defined(__CUDACC__)
#define OPTIXLAB_VECTOR_INLINE \
    __host__ __device__ __forceinline__
#else
#define OPTIXLAB_VECTOR_INLINE inline
#endif

constexpr float kVectorEpsilon = 1e-8f;

OPTIXLAB_VECTOR_INLINE float2 add2(float2 a, float2 b)
{
    return make_float2(a.x + b.x, a.y + b.y);
}

OPTIXLAB_VECTOR_INLINE float2 sub2(float2 a, float2 b)
{
    return make_float2(a.x - b.x, a.y - b.y);
}

OPTIXLAB_VECTOR_INLINE float2 scale2(float2 v, float scale)
{
    return make_float2(v.x * scale, v.y * scale);
}
 
OPTIXLAB_VECTOR_INLINE float dot2(float2 a, float2 b)
{
    return a.x * b.x + a.y * b.y;
}

OPTIXLAB_VECTOR_INLINE float lengthSquared2(float2 v)
{
    return dot2(v, v);
}

OPTIXLAB_VECTOR_INLINE float length2(float2 v)
{
    return sqrtf(lengthSquared2(v));
}

OPTIXLAB_VECTOR_INLINE float2 normalize2(float2 v)
{
    const float squared_length = lengthSquared2(v);
    if (squared_length <= kVectorEpsilon * kVectorEpsilon)
        return make_float2(0.0f, 0.0f);
    return scale2(v, 1.0f / sqrtf(squared_length));
}

OPTIXLAB_VECTOR_INLINE float2 lerp2(
    float2 a,
    float2 b,
    float t)
{
    return add2(a, scale2(sub2(b, a), t));
}

OPTIXLAB_VECTOR_INLINE float3 add3(float3 a, float3 b)
{
    return make_float3(
        a.x + b.x,
        a.y + b.y,
        a.z + b.z);
}

OPTIXLAB_VECTOR_INLINE float3 sub3(float3 a, float3 b)
{
    return make_float3(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z);
}

OPTIXLAB_VECTOR_INLINE float3 multiply3(float3 a, float3 b)
{
    return make_float3(
        a.x * b.x,
        a.y * b.y,
        a.z * b.z);
}

OPTIXLAB_VECTOR_INLINE float3 scale3(float3 v, float scale)
{
    return make_float3(
        v.x * scale,
        v.y * scale,
        v.z * scale);
}

OPTIXLAB_VECTOR_INLINE float3 divide3(float3 a, float3 b)
{
    return make_float3(
        a.x / b.x,
        a.y / b.y,
        a.z / b.z);
}

OPTIXLAB_VECTOR_INLINE float dot3(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

OPTIXLAB_VECTOR_INLINE float3 cross3(float3 a, float3 b)
{
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

OPTIXLAB_VECTOR_INLINE float lengthSquared3(float3 v)
{
    return dot3(v, v);
}

OPTIXLAB_VECTOR_INLINE float length3(float3 v)
{
    return sqrtf(lengthSquared3(v));
}

OPTIXLAB_VECTOR_INLINE float3 normalize3(float3 v)
{
    const float squared_length = lengthSquared3(v);
    if (squared_length <= kVectorEpsilon * kVectorEpsilon)
        return make_float3(0.0f, 0.0f, 0.0f);
    return scale3(v, 1.0f / sqrtf(squared_length));
}

OPTIXLAB_VECTOR_INLINE float3 lerp3(
    float3 a,
    float3 b,
    float t)
{
    return add3(a, scale3(sub3(b, a), t));
}

OPTIXLAB_VECTOR_INLINE float3 reflect3(
    float3 direction,
    float3 normal)
{
    return sub3(
        direction,
        scale3(normal, 2.0f * dot3(direction, normal)));
}

OPTIXLAB_VECTOR_INLINE float3 refract3(
    float3 direction,
    float3 normal,
    float eta_1,
    float eta_2)
{
    float cos_theta_1 = dot3(direction, normal);
    float3 facing_normal = normal;
    float eta = 0.0f;

    if (cos_theta_1 < 0.0f)
    {
        cos_theta_1 = -cos_theta_1;
        eta = eta_1 / eta_2;
    }
    else
    {
        facing_normal = scale3(normal, -1.0f);
        eta = eta_2 / eta_1;
    }

    const float sin_theta_2_squared =
        eta * eta *
        (1.0f - cos_theta_1 * cos_theta_1);

    if (sin_theta_2_squared > 1.0f)
        return reflect3(direction, facing_normal);

    const float cos_theta_2 =
        sqrtf(1.0f - sin_theta_2_squared);

    return add3(
        scale3(direction, eta),
        scale3(
            facing_normal,
            eta * cos_theta_1 - cos_theta_2));
}

OPTIXLAB_VECTOR_INLINE float determinant3(
    float3 a,
    float3 b,
    float3 c)
{
    return dot3(a, cross3(b, c));
}

OPTIXLAB_VECTOR_INLINE float4 add4(float4 a, float4 b)
{
    return make_float4(
        a.x + b.x,
        a.y + b.y,
        a.z + b.z,
        a.w + b.w);
}

OPTIXLAB_VECTOR_INLINE float4 sub4(float4 a, float4 b)
{
    return make_float4(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z,
        a.w - b.w);
}

OPTIXLAB_VECTOR_INLINE float4 scale4(float4 v, float scale)
{
    return make_float4(
        v.x * scale,
        v.y * scale,
        v.z * scale,
        v.w * scale);
}

OPTIXLAB_VECTOR_INLINE float dot4(float4 a, float4 b)
{
    return a.x * b.x +
           a.y * b.y +
           a.z * b.z +
           a.w * b.w;
}

OPTIXLAB_VECTOR_INLINE float3 xyz3(float4 v)
{
    return make_float3(v.x, v.y, v.z);
}

OPTIXLAB_VECTOR_INLINE float3 perspectiveDivide3(float4 v)
{
    return make_float3(
        v.x / v.w,
        v.y / v.w,
        v.z / v.w);
}

static_assert(sizeof(float2) == 8);
static_assert(alignof(float2) == 8);
static_assert(sizeof(float3) == 12);
static_assert(alignof(float3) == 4);
static_assert(sizeof(float4) == 16);
static_assert(alignof(float4) == 16);

#endif
