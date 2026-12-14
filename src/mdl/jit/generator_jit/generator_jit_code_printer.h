/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#ifndef MDL_GENERATOR_JIT_CODE_PRINTER
#define MDL_GENERATOR_JIT_CODE_PRINTER 1

#include <mi/mdl/mdl_generated_dag.h>
#include <mi/mdl/mdl_definitions.h>
#include <mi/mdl/mdl_printers.h>

#include <mdl/compiler/compilercore/compilercore_cc_conf.h>
#include <mdl/compiler/compilercore/compilercore_allocator.h>
#include <mdl/compiler/compilercore/compilercore_printers.h>

namespace mi {
namespace mdl {

///
/// A printer for JITed code.
///
class JIT_code_printer : public Allocator_interface_implement<IPrinter_interface>
{
    typedef Allocator_interface_implement<IPrinter_interface> Base;
public:
    /// Constructor.
    explicit JIT_code_printer(IAllocator *alloc)
    : Base(alloc)
    {
    }

    /// Print the code to the given printer.
    void print(Printer *printer, mi::base::IInterface const *code) const MDL_FINAL;
};

} // mdl
} // mi

#endif  // MDL_GENERATOR_JIT_CODE_PRINTER
