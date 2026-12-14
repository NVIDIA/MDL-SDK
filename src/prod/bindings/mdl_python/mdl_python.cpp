/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "mdl_python.h"

#include <utils/loading.cpp>

mi::neuraylib::INeuray* g_neuray;

/// Indicates whether \p t is a suffix of \p s.
bool ends_with(const std::string& s, const std::string& t)
{
    if (t.size() > s.size())
        return false;
    return std::equal(t.rbegin(), t.rend(), s.rbegin());
}

mi::neuraylib::INeuray* load_and_get_ineuray(const char* filename)
{
    if (!filename || filename[0] == '\0') {
        mi::neuraylib::INeuray* result = mi::examples::mdl::load_and_get_ineuray();
        g_neuray = result;
        return result;
    }

    std::string lib = filename;
    if (!ends_with(lib, MI_BASE_DLL_FILE_EXT))
        lib += MI_BASE_DLL_FILE_EXT;

    mi::neuraylib::INeuray* result = mi::examples::mdl::load_and_get_ineuray(lib.c_str());
    g_neuray = result;
    return result;
}

bool load_plugin(mi::neuraylib::INeuray* neuray, const char* filename)
{
    if (!neuray || !filename)
        return false;

    std::string lib = filename;
    if (!ends_with(lib, MI_BASE_DLL_FILE_EXT))
        lib += MI_BASE_DLL_FILE_EXT;

    return mi::examples::mdl::load_plugin(neuray, lib.c_str()) == 0;
}

bool unload()
{
    g_neuray = nullptr;
    return mi::examples::mdl::unload();
}
