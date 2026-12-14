/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstdio>
#include <cstdlib>

#include "compilercore_fatal.h"

namespace mi {
namespace mdl {

IFatal_error *ifatal = NULL;

// Issue a fatal message and maybe abort.
void fatal_error(
    char const *msg)
{
    if (ifatal)
        ifatal->fatal(msg);
    else {
        fprintf(stderr, "Fatal error: %s\n", msg);
        fflush(stderr);
        abort();
    }
}

}  // mdl
}  // mi
