#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace io
{
    inline std::vector<char> readData(std::string const &file_name)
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

    inline void savePPM(const std::string &path,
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
}
