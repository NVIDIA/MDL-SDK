/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "search_path.h"

// Get the number of search paths.
size_t MDL_search_path::get_search_path_count(Path_set set) const
{
    // supports only the compliant path
    return set == mi::mdl::IMDL_search_path::MDL_SEARCH_PATH ? m_roots.size() : 0;
}

// Get the i'th search path.
char const *MDL_search_path::get_search_path(Path_set set, size_t i) const
{
    // supports only the compliant path
    if (set != mi::mdl::IMDL_search_path::MDL_SEARCH_PATH)
        return NULL;

    if (i >= m_roots.size())
        return NULL;
    return m_roots[i].c_str();
}

// Constructor.
MDL_search_path::MDL_search_path()
: m_roots()
{
}
