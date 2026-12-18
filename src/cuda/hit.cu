#include <optix.h>
#include <cuda_runtime.h>

#include "hitgroupdata.h"
#include "perraydata.cuh"
#include "vectormath.cuh"

extern "C" __global__ void __closesthit__radiance()
{
    const HitGroupData *hit_group_data = reinterpret_cast<const HitGroupData *>(
        optixGetSbtDataPointer());

    const GeometryData &geometry =
        hit_group_data->geometry_data;

    PerRayData *prd = mergePointer(
        optixGetPayload_0(),
        optixGetPayload_1());

    const unsigned int primitive_idx =
        optixGetPrimitiveIndex();

    const MaterialData &mat =
        hit_group_data->material_data;

    float4 color = mat.base_color_factor;

    const uint3 tri = geometry.indices[primitive_idx];

    const float3 p0 = geometry.positions[tri.x];
    const float3 p1 = geometry.positions[tri.y];
    const float3 p2 = geometry.positions[tri.z];

    const float3 e1 = sub3(p1, p0);
    const float3 e2 = sub3(p2, p0);

    const float3 object_normal =
        cross3(e1, e2);

    const float3 world_normal =
        normalize3(
            optixTransformNormalFromObjectToWorldSpace(
                object_normal));

    const float3 origin =
        optixGetWorldRayOrigin();

    const float3 direction =
        optixGetWorldRayDirection();

    const float t =
        optixGetRayTmax();

    const float3 position =
        add3(origin, scale3(direction, t));

    if (mat.base_color_texture &&
        geometry.texcoords)
    {
        const float2 bary = optixGetTriangleBarycentrics();

        const float w0 = 1.0f - bary.x - bary.y;
        const float w1 = bary.x;
        const float w2 = bary.y;

        const float2 uv1 = geometry.texcoords[tri.x];
        const float2 uv2 = geometry.texcoords[tri.y];
        const float2 uv3 = geometry.texcoords[tri.z];

        const float u =
            w0 * uv1.x +
            w1 * uv2.x +
            w2 * uv3.x;

        const float v =
            w0 * uv1.y +
            w1 * uv2.y +
            w2 * uv3.y;

        const float4 texel =
            tex2D<float4>(
                mat.base_color_texture,
                u, v);

        color.x *= texel.x;
        color.y *= texel.y;
        color.z *= texel.z;
    }

    prd->hit = 1;
    prd->t = t;
    prd->position = position;
    prd->normal = world_normal;

    prd->direction = reflect3(
        optixGetWorldRayDirection(),
        world_normal);

    prd->primitive_id = static_cast<int>(primitive_idx);

    prd->instance_id = static_cast<int>(optixGetInstanceId());

    prd->color = make_float3(
        color.x,
        color.y,
        color.z);
}
