/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief light-weight assertions
///
/// This file provides light-weight assertions, bypassing the log, that can
/// be enabled in release mode.

#ifndef BASE_SYSTEM_MAIN_I_ASSERT_H
#define BASE_SYSTEM_MAIN_I_ASSERT_H

#include <cstdio>
#include <cstdlib>


//
// Define assert which can be enabled in release builds as well as debug.
// Also ensure that ENABLE_ASSERT is defined in DEBUG builds.
//
#undef MI_ASSERT
#if !defined(DEBUG) && !defined(ENABLE_ASSERT)
#  define MI_ASSERT(X)       ((void)0)
#else                                   // DEBUG or ENABLE_ASSERT defined.
#  ifndef ENABLE_ASSERT                 // Always define ENABLE_ASSERT.
#    define ENABLE_ASSERT
#  endif
#  define MI_ASSERT(EXP) \
    do { \
        if (!(EXP)) { \
            ::fprintf(stderr,"assertion failed in %s %d: \"%s\"\n",__FILE__,__LINE__,#EXP); \
            ::abort(); \
        } \
    } while(0)
#endif

#endif //BASE_SYSTEM_MAIN_I_ASSERT_H
