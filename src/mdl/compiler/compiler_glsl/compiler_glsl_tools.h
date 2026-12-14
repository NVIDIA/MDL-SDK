/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_GLSL_TOOLS_H
#define MDL_COMPILER_GLSL_TOOLS_H 1

#include <mdl/compiler/compilercore/compilercore_tools.h>

#include "compiler_glsl_compiler.h"
#include "compiler_glsl_compilation_unit.h"
#include "compiler_glsl_printers.h"

namespace mi {
namespace mdl {

template<>
inline glsl::Compilation_unit const *impl_cast(glsl::ICompilation_unit const *u) {
    return static_cast<glsl::Compilation_unit const *>(u);
}

template<>
inline glsl::Compilation_unit *impl_cast(glsl::ICompilation_unit *u) {
    return static_cast<glsl::Compilation_unit *>(u);
}

template<>
inline glsl::Compiler const *impl_cast(glsl::ICompiler const *u) {
    return static_cast<glsl::Compiler const *>(u);
}

template<>
inline glsl::Compiler *impl_cast(glsl::ICompiler *u) {
    return static_cast<glsl::Compiler *>(u);
}

template<>
inline glsl::Printer *impl_cast(glsl::IPrinter *u) {
    return static_cast<glsl::Printer *>(u);
}

}  // mdl
}  // mi

#endif
