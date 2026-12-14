/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_HLSL_INTRINSICS_H
#define MDL_COMPILER_HLSL_INTRINSICS_H 1

namespace mi {
namespace mdl {
namespace hlsl {

class Compilation_unit;

/// Add all HLSL intrinsics to the given compilation unit.
///
/// \param unit  the unit we generate intrinsics for.
void enter_hlsl_intrinsics(Compilation_unit &unit);

}  // hlsl
}  // mdl
}  // mi

#endif
