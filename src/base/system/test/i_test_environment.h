/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure
///
/// - mi_src_path()           resolve a relative path inside $MI_SRC
/// - mi_data_path()          resolve a relative path inside $MI_DATA
/// - mi_large_data_path()    resolve a relative path inside $MI_LARGE_DATA

#ifndef BASE_SYSTEM_TEST_ENVIRONMENT_H
#define BASE_SYSTEM_TEST_ENVIRONMENT_H

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace MI { namespace TEST {

inline char const * get_env_variable(char const * name)
{
    using namespace std;
    char const * const val( getenv(name) );
    if (val) return val;
    runtime_error err(string("required environment variable ${") + name + "} is not set");
    throw err;
}

inline std::string get_env_path(char const * varname, std::string const & path)
{
    std::string full_path( get_env_variable(varname) );
    full_path.append(1,'/').append(path);
    std::replace( full_path.begin(), full_path.end()
#ifdef WIN_NT
                  , '/', '\\'
#else
                  , '\\', '/'
#endif
                  );
    return full_path;
}

inline std::string mi_src_path(std::string const & path)
{
    return get_env_path("MI_SRC", path);
}

inline std::string mi_data_path(std::string const & path)
{
    return get_env_path("MI_DATA", path);
}

inline std::string mi_large_data_path(std::string const & path)
{
    return get_env_path("MI_LARGE_DATA", path);
}

}} // MI::TEST

#endif // BASE_SYSTEM_TEST_ENVIRONMENT_H

