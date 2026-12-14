/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief

#include "pch.h"

#include "i_log_assert.h"
#include "i_log_logger.h"

#include <cstdlib> // for abort(3)
#include <cstdio>

namespace MI {

namespace LOG {

void report_assertion_failure(
    SYSTEM::Module_id mod,
    const char* expression,
    const char* file,
    unsigned int line)
{
    if( mod_log)
        mod_log->assertfailed( mod, expression, file, line);
    else {
        std::fprintf( stderr, "assertion failed in %s %d: \"%s\"\n", file, line, expression);
#ifdef WIN_NT
        std::fflush( stderr);
#endif
        std::abort();
    }
}

} // namespace LOG

} // namespace MI
