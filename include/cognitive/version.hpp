#pragma once

/**
 * @file version.hpp
 * @brief Library version (kept equal to `project(cognitive VERSION ...)`; a test checks it).
 */

#define COGNITIVE_VERSION_MAJOR 0
#define COGNITIVE_VERSION_MINOR 5
#define COGNITIVE_VERSION_PATCH 0
#define COGNITIVE_VERSION_STRING "0.5.0"

namespace cognitive {
    inline constexpr int version_major = COGNITIVE_VERSION_MAJOR;
    inline constexpr int version_minor = COGNITIVE_VERSION_MINOR;
    inline constexpr int version_patch = COGNITIVE_VERSION_PATCH;
    inline constexpr const char* version_string = COGNITIVE_VERSION_STRING;
}
