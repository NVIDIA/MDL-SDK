/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IMdl_compiler
 **
 ** Implements the IMdl_compiler interface
 **/

#include "pch.h"

#include "mdl_mdl_compiler_impl.h"

#include <mi/mdl/mdl_mdl.h>

#include <base/lib/mem/mem.h>
#include <base/lib/path/i_path.h>
#include <base/lib/plug/i_plug.h>
#include <base/data/attr/attr.h>
#include <mdl/integration/mdlnr/i_mdlnr.h>


namespace MI {

namespace MDL {

Mdl_compiler_impl::Mdl_compiler_impl( Neuray_impl* neuray_impl)
  : m_neuray_impl( neuray_impl),
    m_attr_module( true),
    m_mdlc_module( true),
    m_mem_module( false),
    m_path_module( false),
    m_plug_module( false)
{
}

Mdl_compiler_impl::~Mdl_compiler_impl()
{
    m_neuray_impl = nullptr;
}

mi::Sint32 Mdl_compiler_impl::add_builtin_module(
    const char* module_name, const char* module_source)
{
    if (!module_name || !module_source)
        return -1;

    mi::base::Handle<mi::mdl::IMDL> compiler(m_mdlc_module->get_mdl());
    bool success = compiler->add_builtin_module(
        module_name,
        module_source,
        strlen(module_source),
        /*is_encoded*/ false,
        /*is_native*/ true);
    return success ? 0 : -1;
}

mi::Sint32 Mdl_compiler_impl::start()
{
    m_mdlc_module.set();
    m_attr_module.set();

    return 0;
}

mi::Sint32 Mdl_compiler_impl::shutdown()
{
    m_attr_module.reset();
    m_mdlc_module.reset();

    return 0;
}

} // namespace MDL



} // namespace MI


