/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_FATAL_H
#define MDL_COMPILERCORE_FATAL_H 1

#include <mi/mdl/mdl_fatal.h>

namespace mi {
namespace mdl {

extern IFatal_error *ifatal;

/// Issue a fatal message and maybe abort.
///
/// \param msg  the error message
void fatal_error(
    char const *msg);

}  // mdl
}  // mi

#endif
