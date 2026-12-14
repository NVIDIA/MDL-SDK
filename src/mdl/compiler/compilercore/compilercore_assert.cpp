/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstdio>
#include <cstdlib>

#include "compilercore_assert.h"

namespace mi {
namespace mdl {

IAsserter *iasserter = NULL;

// The MDL_ASSERT() macro calls this function to report an assertion failure.
void report_assertion_failure(
    char const   *exp,
    char const   *file,
    unsigned int line)
{
    if (iasserter)
        iasserter->assertfailed(exp, file, line);
    else {
        fprintf(stderr, "assertion failed in %s %u: \"%s\"\n", file, line, exp);
        fflush(stderr);
        abort();
    }
}

}  // mdl
}  // mi
