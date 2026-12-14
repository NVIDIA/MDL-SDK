/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef MDL_ARNOLD_UTILS_H
#define MDL_ARNOLD_UTILS_H

#include <string>
#include <cstdio>
#include <cstdlib>
#include <set>

#include <ai.h>
#include <ai_msg.h>

#include <mi/mdl_sdk.h>

#include <example_shared.h>

// some function exported by the current shared library
AI_EXPORT_LIB bool NodeLoader(int i, AtNodeLib* node);

// get the path of the shared library this function is compiled in
inline std::string get_current_binary_directory()
{
    std::string current_shared_library_path = "";

    // get the path of the current dll/so
#ifdef MI_PLATFORM_WINDOWS
    #ifdef UNICODE
        wchar_t buffer[MAX_PATH];
    #else
        char buffer[MAX_PATH];
    #endif
    HMODULE hm = NULL;

    if (GetModuleHandleEx(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        (LPCTSTR) &NodeLoader, &hm) == 0 ||
        GetModuleFileName(hm, buffer, sizeof(buffer)) == 0)
    {
        return current_shared_library_path;
    }
    #ifdef UNICODE
        current_shared_library_path = mi::examples::strings::wstr_to_str(std::wstring(buffer));
    #else
        current_shared_library_path = std::string(buffer);
    #endif

#else // MI_PLATFORM_WINDOWS
     Dl_info info;
     if (dladdr((void*)"NodeLoader", &info))
     {
        current_shared_library_path = std::string(info.dli_fname);
     }
#endif // MI_PLATFORM_WINDOWS

    // get the (normalized) parent path
     current_shared_library_path = mi::examples::io::normalize(current_shared_library_path);
    size_t last_sep = current_shared_library_path.find_last_of('/');
    if ((last_sep != std::string::npos) && (last_sep + 1 < current_shared_library_path.size()))
        current_shared_library_path = current_shared_library_path.substr(0, last_sep + 1);
    return current_shared_library_path;
}

#endif
