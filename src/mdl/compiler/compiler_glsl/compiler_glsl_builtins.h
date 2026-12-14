/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_GLSL_BUILTINS_H
#define MDL_COMPILER_GLSL_BUILTINS_H 1

namespace mi {
namespace mdl {
namespace glsl {

class Compilation_unit;
class Type_cache;

/// Create GLSL builtin entities and put them into the predefined scope.
void enter_predefined_entities(
    Compilation_unit &unit,
    Type_cache       &tc);

}  // glsl
}  // mdl
}  // mi

#endif
