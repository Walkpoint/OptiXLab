#ifndef GLTF_LOADER_H
#define GLTF_LOADER_H

#include <string>

#include "scenedata.h"

namespace io
{
    SceneData readGLTF(const std::string &file_path);
}

#endif
