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

    const float3 posision =
        add3(origin, scale3(direction, t));

    prd->hit = 1;
    prd->t = t;
    prd->position = posision;
    prd->normal = world_normal;

    prd->primitive_id = static_cast<int>(primitive_idx);

    prd->instance_id = static_cast<int>(optixGetInstanceId());

    prd->color = make_float3(
        world_normal.x * 0.5f + 0.5f,
        world_normal.y * 0.5f + 0.5f,
        world_normal.z * 0.5f + 0.5f);
}
