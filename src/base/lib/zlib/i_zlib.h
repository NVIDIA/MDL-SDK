/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief The third-party compression library module.
///
/// Trivial front-end to make the zlib module known to the system. We didn't write zlib, and the
/// remainder of this module is called directly by other modules like EXR, TIFF, and PNG. That's
/// a violation of the coding standard, but we didn't write EXR, TIFF, and PNG either. This module
/// front-end is needed to make the module name known for error messages, and for accessing zlib
/// functionality from modules that we _did_ write.

#ifndef BASE_LIB_ZLIB_H
#define BASE_LIB_ZLIB_H

#include "zlib.h"                       // the actual main ZLIB header file

#include <base/system/main/types.h>
#include <cstddef>

namespace MI {
namespace ZLIB {

/// Compute/Update a CRC hash over a buffer.
///
/// \param crc  CRC to be taken into account when computing the new one.
/// \param buf  Buffer to hash.
/// \param len  Number of bytes in the buffer.
///
/// \return Computed crc.
Uint32 crc32(Uint32 crc, const void* buf, size_t len);

/// Compute a CRC hash over a buffer. Used for ATTR ID codes.
///
/// It's the equivalent of crc32(0, buf, len).
///
/// \param buf  Buffer to hash.
/// \param len  Number of bytes in the buffer.
///
/// \return Computed crc
Uint32 crc32(const void* buf, size_t len);

/// Combine 2 CRC-32 check values into one
///
/// \param crc1 First value.
/// \param crc2 Second value.
/// \param len2 Length of buffer from which the second value was obtained.
///
/// \return Combined CRC of crc1 and crc2.
Uint32 crc32_combine(Uint32 crc1, Uint32 crc2, size_t len2);

/// Set the verbosity level of the zlib. Void in non DEBUG builds.
/// \param level    New level, default 0, higher levels report more.
void set_z_verbose(int level);

/// Get the verbosity level of the zlib.
/// \return verbosity level or 0 in non DEBUG builds
int get_z_verbose();

}
}

#endif
