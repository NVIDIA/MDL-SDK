/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_HLSL_TOOLS_H
#define MDL_COMPILER_HLSL_TOOLS_H 1

#include <mdl/compiler/compilercore/compilercore_tools.h>

#include "compiler_hlsl_compiler.h"
#include "compiler_hlsl_compilation_unit.h"
#include "compiler_hlsl_printers.h"

namespace mi {
namespace mdl {

template<>
inline hlsl::Compilation_unit const *impl_cast(hlsl::ICompilation_unit const *u) {
    return static_cast<hlsl::Compilation_unit const *>(u);
}

template<>
inline hlsl::Compilation_unit *impl_cast(hlsl::ICompilation_unit *u) {
    return static_cast<hlsl::Compilation_unit *>(u);
}

template<>
inline hlsl::Compiler &impl_cast(hlsl::ICompiler &u) {
    return static_cast<hlsl::Compiler &>(u);
}

template<>
inline hlsl::Compiler *impl_cast(hlsl::ICompiler *u) {
    return static_cast<hlsl::Compiler *>(u);
}

template<>
inline hlsl::Printer *impl_cast(hlsl::IPrinter *u) {
    return static_cast<hlsl::Printer *>(u);
}

}  // mdl
}  // mi

#endif
