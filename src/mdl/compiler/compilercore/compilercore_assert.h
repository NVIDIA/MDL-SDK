/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_ASSERT_H
#define MDL_COMPILERCORE_ASSERT_H 1

#include <mi/mdl/mdl_assert.h>

namespace mi {
namespace mdl {

extern IAsserter *iasserter;

/// The MDL_ASSERT() macro calls this function to report an assertion failure.
/// The function will usually not return.
/// \param exp   the expression that failed
/// \param file  name of the file containing the assertion
/// \param line  line number of assertion in file
void report_assertion_failure(
    char const   *exp,
    char const   *file,
    unsigned int line);

}  // mdl
}  // mi

//
// Define MDL_ASSERT and DEBUG_MDL_ASSERT. MDL_ASSERT is always available in debug builds
// and also in release builds if ENABLE_ASSERT is defined. DEBUG_MDL_ASSERT is
// *only* available in debug builds, which is useful to assert in code that
// is only compiled in debug versions.
//
#undef DEBUG_MDL_ASSERT
#undef MDL_ASSERT
#if !defined(DEBUG) && !defined(ENABLE_ASSERT)
#  define MDL_ASSERT(X)       ((void)0)
#  define DEBUG_MDL_ASSERT(X) ((void)0)
#else                                   // DEBUG or ENABLE_ASSERT defined.
#  ifndef ENABLE_ASSERT                 // Always define ENABLE_ASSERT.
#    define ENABLE_ASSERT
#  endif
#  define MDL_ASSERT(EXP)                                                   \
    do {                                                                \
     if (!(EXP))                                                        \
       ::mi::mdl::report_assertion_failure(#EXP,__FILE__,__LINE__);     \
    } while(false)
#  ifdef DEBUG
#    define DEBUG_MDL_ASSERT(EXP)                                           \
      do {                                                              \
       if (!(EXP))                                                      \
         ::mi::mdl::report_assertion_failure(#EXP,__FILE__,__LINE__);   \
      } while(false)
#  else
#    define DEBUG_MDL_ASSERT(EXP) ((void)0)
#  endif
#endif

#endif
