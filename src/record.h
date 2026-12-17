#pragma once

#include <optix.h>
#include "hitgroupdata.h"

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptyRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];

    HitGroupData data;
};
