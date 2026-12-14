/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_CODE_THREAD_CONTEXT_H
#define MDL_GENERATOR_CODE_THREAD_CONTEXT_H 1

#include <mi/mdl/mdl_code_generators.h>

#include "mdl/compiler/compilercore/compilercore_cc_conf.h"
#include "mdl/compiler/compilercore/compilercore_allocator.h"
#include "mdl/compiler/compilercore/compilercore_messages.h"
#include "mdl/compiler/compilercore/compilercore_options.h"

namespace mi {
namespace mdl {

/// Implementation of the ICode_genenator_thread_context interface.
class Code_generator_thread_context :
    public Allocator_interface_implement<ICode_generator_thread_context>
{
    typedef Allocator_interface_implement<ICode_generator_thread_context> Base;
    friend class Allocator_builder;
public:
    /// Access code generator messages of last operation.
    Messages_impl const &access_messages() const MDL_FINAL;

    /// Access code generator messages of last operation.
    Messages_impl &access_messages() MDL_FINAL;

    /// Access code generator options for the invocation.
    ///
    /// \note Options set in the thread context will overwrite options set on the backend
    ///       directly but are not persistent, i.e. only valid during the time this thread
    ///       context is in use.
    ///
    Options_impl const &access_options() const MDL_FINAL;

    /// Access code generator options for the invocation.
    ///
    /// \note Options set in the thread context will overwrite options set on the backend
    ///       directly but are not persistent, i.e. only valid during the time this thread
    ///       context is in use.
    ///
    Options_impl &access_options() MDL_FINAL;

public:
    /// Clear the compiler messages.
    void clear_messages() { m_msg_list.clear(); }

private:
    /// Constructor.
    ///
    /// \param alloc     the allocator
    /// \param options   the compiler options to inherit from
    explicit Code_generator_thread_context(
        IAllocator *alloc,
        Options_impl const *options);

private:
    /// Messages.
    Messages_impl m_msg_list;

    /// Options.
    Options_impl m_options;
};

}  // mdl
}  // mi

#endif // MDL_GENERATOR_CODE_TREAD_CONTEXT_H
