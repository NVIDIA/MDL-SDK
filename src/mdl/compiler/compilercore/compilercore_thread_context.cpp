/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "compilercore_thread_context.h"
#include "compilercore_mdl.h"

namespace mi {
namespace mdl {

// Access compiler messages of last  operation.
Messages const &Thread_context::access_messages() const
{
    return m_msg_list;
}

// Set the module replacement path.
void Thread_context::set_module_replacement_path(
    char const *module_name,
    char const *file_name)
{
    if (module_name == NULL || file_name == NULL ||
        module_name[0] == '\0' || file_name[0] == '\0')
    {
        m_repl_module_name.clear();
        m_repl_file_name.clear();
    } else {
        m_repl_module_name = module_name;
        m_repl_file_name = file_name;
    }
}

// Access compiler options for the invocation.
Options_impl const &Thread_context::access_options() const
{
    return m_options;
}

// Access compiler options for the invocation.
Options_impl &Thread_context::access_options()
{
    return m_options;
}

// Access compiler messages of last  operation.
Messages_impl &Thread_context::access_messages_impl()
{
    return m_msg_list;
}

// Get the user data.
mi::base::IInterface const *Thread_context::get_user_data() const {
    return m_options.get_interface_option(m_options.get_option_index(MDL::option_user_data));
}

// Get a string buffer.
char const *Thread_context::get_string_buffer(String_buffer_id id) const
{
    switch (id) {
    case SBI_MANGLE_BUFFER:     return m_mangle_buffer.c_str();
    case SBI_DAG_MANGLE_BUFFER: return m_dag_buffer.c_str();
    }
    return NULL;
}

// Set a string buffer.
char const *Thread_context::set_string_buffer(String_buffer_id id, char const *s)
{
    switch (id) {
    case SBI_MANGLE_BUFFER:     m_mangle_buffer = s; return m_mangle_buffer.c_str();
    case SBI_DAG_MANGLE_BUFFER: m_dag_buffer    = s; return m_dag_buffer.c_str();
    }
    return NULL;
}

// Constructor.
Thread_context::Thread_context(
    IAllocator         *alloc,
    Options_impl const *options)
: Base(alloc)
, m_mangle_buffer(alloc)
, m_dag_buffer(alloc)
, m_msg_list(alloc, /*owner_fname=*/"")
, m_options(alloc)
, m_rrh(NULL)
, m_front_path(alloc)
, m_virtual_root(alloc)
, m_repl_module_name(alloc)
, m_repl_file_name(alloc)
, m_all_warnings_are_off(false)
{
    // copy options
    for (int i = 0, n = options->get_option_count(); i < n; ++i) {
        Options_impl::Option const &opt = options->get_option(i);

        if (opt.is_binary()) {
            m_options.add_binary_option(opt.get_name(), opt.get_description());
        } else if (opt.is_interface()) {
            m_options.add_interface_option(opt.get_name(), opt.get_description());
        } else {
            m_options.add_option(opt.get_name(), opt.get_default_value(), opt.get_description());
        }
    }
}

}  // mdl
}  // mi

