/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Factory for the MDL Core library.

#include "pch.h"

#include <mdl/compiler/compilercore/compilercore_mdl.h>
#include <mdl/compiler/compilercore/compilercore_assert.h>
#include <mdl/compiler/compilercore/compilercore_fatal.h>
#include <base/system/version/i_version.h>

// This ensures that the version cookies (==@@==) in version.cpp are not optimized out.
static char const* s_pver = MI::VERSION::get_platform_version();


extern "C" MI_DLL_EXPORT
mi::mdl::IMDL *mi_mdl_factory(bool mat_ior_is_varying, mi::mdl::IAllocator *alloc)
{
    // if alloc == nullptr, MDL Core's debug allocator will be used automatically in debug builds
    return mi::mdl::initialize(mat_ior_is_varying, alloc);
}

// report assertion failure
extern "C"
void mi_report_assertion_failure(
    const char   *exp,      // the expression that failed
    const char   *file,     // file containing the assertion
    unsigned int line)      // line number of assertion in file
{
    mi::mdl::report_assertion_failure(exp, file, line);
}
