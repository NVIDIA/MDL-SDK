/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "mdl_assert.h"

#include <stdio.h>
#include <stdlib.h>

// Reporting function for failed mdl_assert().
void mdl_assert_fct( const char *file, int line, const char* fct, const char *msg) {
    fprintf( stderr,
             "ASSERT: MDL Project in file %s, line %u, function %s: \"%s\".\n",
             file, line, fct, msg);
    abort();
}

