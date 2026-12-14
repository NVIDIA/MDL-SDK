/**************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *************************************************/

/* \file
 * \brief Thread-safe caching of strings.
 */

#ifndef BASE_DATA_IDATA_IDATA_STRING_CACHE_H
#define BASE_DATA_IDATA_IDATA_STRING_CACHE_H

#include <list>
#include <mutex>
#include <vector>

#include <boost/core/noncopyable.hpp>

namespace MI {

namespace IDATA {

/// Thread-safe cache for strings.
///
/// The cache returns a C-style char pointer for each added string. The pointer is guaranteed to be
/// valid for the lifetime of the cache, indepent of the lifetime of the instance of the string
/// that was originally added.
///
/// The cache does not detect duplicate strings.
class String_cache : public boost::noncopyable
{
public:

    /// Adds the string \p s to the cache (also supports \c nullptr).
    const char* add( const char* s);

    /// Adds the string \p s to the cache.
    const char* add( const std::string& s);

private:
    std::mutex m_lock;
    std::list<std::string> m_cache;
};

inline const char* String_cache::add( const char* s)
{
    if( !s)
        return nullptr;

    std::lock_guard lock( m_lock);
    return m_cache.emplace_back( s).c_str();
}

inline const char* String_cache::add( const std::string& s)
{
    std::lock_guard lock( m_lock);
    return m_cache.emplace_back( s).c_str();
}

} // namespace IDATA

} // namespace MI

#endif // BASE_DATA_IDATA_IDATA_STRING_CACHE_H
