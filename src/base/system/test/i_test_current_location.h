/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure
///
/// - class Current_location          identify a source code context
/// - MI_CURRENT_LOCATION             generate a location identifier
/// - MI_CURRENT_FUNCTION             name of the current function scope

#ifndef BASE_SYSTEM_TEST_CURRENT_LOCATION_H
#define BASE_SYSTEM_TEST_CURRENT_LOCATION_H

#include <string>
#include <ostream>

namespace MI { namespace TEST {

struct Current_location
{
    Current_location( std::string const &     f
                    , unsigned int              l
                    , std::string const &     func
                    )
    : file(f), line(l), function(func)
    {
    }

    std::string       file;
    unsigned int        line;
    std::string       function;
};

inline std::ostream & operator<< (std::ostream & os, Current_location const & l)
{
    return os << l.file << ':' << l.line << ':' << l.function;
}

#if defined(__FUNCSIG__)
#  define MI_CURRENT_FUNCTION __FUNCSIG__
#elif defined(__GNUC__) || (defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 199901))
#  define MI_CURRENT_FUNCTION __func__
#else
#  define MI_CURRENT_FUNCTION "unknown"
#endif

#if defined(__GNUC__)
#  define MI_CURRENT_FUNCTION_PRETTY __PRETTY_FUNCTION__
#else
#  define MI_CURRENT_FUNCTION_PRETTY MI_CURRENT_FUNCTION
#endif

#define MI_CURRENT_LOCATION MI::TEST::Current_location(__FILE__, __LINE__, MI_CURRENT_FUNCTION)

}} // MI::TEST

#endif // BASE_SYSTEM_TEST_CURRENT_LOCATION_H

