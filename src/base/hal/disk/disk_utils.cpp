/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Simple file-related utilities.

#include "pch.h"

#include "disk_utils.h"

#include <mi/base/config.h>

#ifdef MI_PLATFORM_WINDOWS
#include <io.h>
#include <base/util/string_utils/i_string_utils.h>
#else
#include <unistd.h>
#endif

namespace MI {

namespace DISK {

bool access( const char* path, bool for_writing)
{
    if( !path)
        return false;

#ifdef MI_PLATFORM_WINDOWS
    std::wstring wpath( STRING::utf8_to_wchar( path));
    bool success = ::_waccess( wpath.c_str(), for_writing ? 0x02 : 0x00) == 0;
#else
    bool success = ::access( path, for_writing ? W_OK : R_OK) == 0;
#endif

    return success;
}

std::string to_string( const std::filesystem::path& path)
{
#ifdef MI_PLATFORM_WINDOWS
#if (__cplusplus >= 202002L)
    std::u8string tmp( path.u8string());
    return { reinterpret_cast<char*>( tmp.c_str()), tmp.size() };
#else
    return path.u8string();
#endif
#else
    return path.string();
#endif
}

std::string get_extension( const std::string& filename)
{
    if( filename.empty())
        return {};

    size_t i = filename.size() - 1;

    while( true) {
        char c = filename[i];
        if( (c == '.') && (i > 0))
            return filename.substr( i+1);
        if( c == '/' || c == '\\')
            break;
        if( i == 0)
            break;
        --i;
    }

    return {};
}

} // namespace DISK

} // namespace MI
