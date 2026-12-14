/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief Macros for assertions.

#ifndef BASE_LIB_LOG_I_LOG_ASSERT_H
#define BASE_LIB_LOG_I_LOG_ASSERT_H

#include <base/system/main/i_module_id.h>
#include <base/system/main/i_assert.h>

namespace MI {

namespace LOG {

/// The ASSERT() macro calls this function to report an assertion failure.
///
/// The function will usually not return. If mod_log is initialized, the message will be forwarded
/// to mod_log::assertfailed(). Otherwise, this function prints a message to the standard error
/// stream and aborts the process.
void report_assertion_failure(
    SYSTEM::Module_id module,
    const char* expression,
    const char* file,
    unsigned int line);

/// Define ASSERT and DEBUG_ASSERT.
///
/// ASSERT is defined debug builds or if ENABLE_ASSERT is defined. DEBUG_ASSERT is only defined in
/// debug builds, which is useful to assert in code that is only compiled in debug versions.
#undef ASSERT
#if defined(DEBUG) || defined(ENABLE_ASSERT)
#define ASSERT(M, EXP)                                                  \
    do {                                                                \
     if (!(EXP))                                                        \
       ::MI::LOG::report_assertion_failure(M,#EXP,__FILE__,__LINE__);   \
    } while(0)
#else
#define ASSERT(M, X) ((void)0)
#endif

#undef DEBUG_ASSERT
#if defined(DEBUG)
#define DEBUG_ASSERT(M, EXP)                                            \
    do {                                                                \
     if (!(EXP))                                                        \
       ::MI::LOG::report_assertion_failure(M,#EXP,__FILE__,__LINE__);   \
    } while(0)
#else
#define DEBUG_ASSERT(M, X) ((void)0)
#endif

} // namespace LOG

} // namespace MI

#endif // BASE_LIB_LOG_I_LOG_ASSERT_H
