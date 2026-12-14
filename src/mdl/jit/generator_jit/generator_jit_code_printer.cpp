/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <mi/base/handle.h>
#include <mi/mdl/mdl_generated_executable.h>

#include <base/system/stlext/i_stlext_restore.h>

#include <llvm/Support/raw_ostream.h>
#include <llvm/IR/Module.h>

#include "generator_jit_code_printer.h"

namespace mi {
namespace mdl {

// Print the code to the given printer.
void JIT_code_printer::print(Printer *printer, mi::base::IInterface const *code) const
{
    mi::base::Handle<IGenerated_code_executable const> code_jit(
        code->get_interface<IGenerated_code_executable>());

    if (!code_jit.is_valid_interface())
        return;

    size_t size;
    printer->print(code_jit->get_source_code(size));
}

} // mdl
} // mi
