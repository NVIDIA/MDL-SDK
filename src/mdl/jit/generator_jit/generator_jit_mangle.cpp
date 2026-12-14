/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <mi/mdl/mdl_symbols.h>

#include "mdl/compiler/compilercore/compilercore_function_instance.h"
#include "mdl/compiler/compilercore/compilercore_mangle.h"

#include "generator_jit_llvm.h"

namespace mi {
namespace mdl {

// Mangle a name for PTX output.
string LLVM_code_generator::mangle(
    mi::mdl::Function_instance const &inst,
    char const                       *name_prefix)
{
    if (!m_mangle_name) {
        // for x86 JIT code there is no need to mangle the name
        mi::mdl::IDefinition const *def = inst.get_def();
        string name(name_prefix, get_allocator());
        name.append(def->get_symbol()->get_name());
        return name;
    }
    IAllocator *alloc = get_allocator();
    string res(alloc);
    MDL_name_mangler mangle(alloc, res);

    mangle.mangle(name_prefix, inst);

    return res;
}

} // mdl
} // mi
