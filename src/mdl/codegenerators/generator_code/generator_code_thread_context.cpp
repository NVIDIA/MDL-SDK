/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include <mi/mdl/mdl_values.h>
#include <mi/mdl/mdl_symbols.h>
#include <mi/mdl/mdl_generated_code.h>

#include "mdl/compiler/compilercore/compilercore_assert.h"
#include "mdl/compiler/compilercore/compilercore_tools.h"
#include "generator_code_thread_context.h"

namespace mi {
namespace mdl {

// Constructor.
Code_generator_thread_context::Code_generator_thread_context(
    IAllocator         *alloc,
    Options_impl const *options)
: Base(alloc)
, m_msg_list(alloc, /*owner_fname=*/"")
, m_options(alloc, *options)
{
}

/// Access code generator messages of last operation.
Messages_impl const &Code_generator_thread_context::access_messages() const
{
    return m_msg_list;
}

// Access code generator messages of last operation.
Messages_impl &Code_generator_thread_context::access_messages()
{
    return m_msg_list;
}

// Access code generator options for the invocation.
Options_impl const &Code_generator_thread_context::access_options() const
{
    return m_options;
}

// Access code generator options for the invocation.
Options_impl &Code_generator_thread_context::access_options()
{
    return m_options;
}

} // mdl
} // mi
