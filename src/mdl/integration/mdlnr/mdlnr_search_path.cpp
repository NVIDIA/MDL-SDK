/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdlnr_search_path.h"

#include <mi/mdl/mdl_mdl.h>
#include "base/system/main/access_module.h"
#include "base/lib/path/i_path.h"

namespace MI {
namespace MDLC {

MDL_search_path::MDL_search_path(mi::mdl::IAllocator *alloc)
: Base(alloc)
, tmp()
{
}

// Get the number of search paths.
size_t MDL_search_path::get_search_path_count(Path_set set) const
{
    SYSTEM::Access_module<PATH::Path_module> m_path_module( false);
    PATH::Kind kind = set == mi::mdl::IMDL_search_path::MDL_SEARCH_PATH ?
        PATH::MDL : PATH::RESOURCE;

    return m_path_module->get_path_count( kind);
}

// Get the i'th search path.
char const *MDL_search_path::get_search_path(Path_set set, size_t i) const
{
    SYSTEM::Access_module<PATH::Path_module> m_path_module( false);
    PATH::Kind kind = set == mi::mdl::IMDL_search_path::MDL_SEARCH_PATH ?
        PATH::MDL : PATH::RESOURCE;

    tmp = m_path_module->get_path( kind, i);
    return tmp.c_str();
}

MDL_search_path *MDL_search_path::create(mi::mdl::IAllocator *alloc)
{
    mi::mdl::Allocator_builder builder(alloc);

    return builder.create<MDL_search_path>(alloc);
}

}  // MDLC
}  // MI
