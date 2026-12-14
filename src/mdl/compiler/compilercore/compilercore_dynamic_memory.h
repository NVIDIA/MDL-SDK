/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DYNAMIC_MEMORY_H
#define MDL_COMPILERCORE_DYNAMIC_MEMORY_H 1

#include "compilercore_cc_conf.h"

#include <mi/base/handle.h>
#include <base/lib/mem/i_mem_consumption.h>

#if MDL_STD_HAS_UNORDERED
#include <unordered_map>
#include <unordered_set>
#endif

namespace mi {
namespace mdl {

// inside MDL pointers never have dynamic memory
template<typename T>
inline bool has_dynamic_memory_consumption(T const *) { return false; }

template<typename T>
inline size_t dynamic_memory_consumption(T const *) { return 0; }

template<typename T>
inline bool has_dynamic_memory_consumption(mi::base::Handle<T> const &) { return false; }

template<typename T>
inline size_t dynamic_memory_consumption(mi::base::Handle<T> const &) { return 0; }

#if MDL_STD_HAS_UNORDERED

template <class T1, class T2, class T3, class T4, class T5>
inline bool has_dynamic_memory_consumption(
    std::unordered_map<T1, T2, T3, T4, T5> const &)
{
    return true;
}

template <class T1 ,class T2, class T3, class T4, class T5>
inline size_t dynamic_memory_consumption(
    std::unordered_map<T1, T2, T3, T4, T5> const &the_map)
{
    typedef std::unordered_map<T1, T2, T3, T4, T5> Map_type;

    // bucket size is missing
    size_t total = sizeof(Map_type);

    // additional dynamic size of the map elements
    if (the_map.size() > 0) {
        const bool dynamic_memory_T1 = has_dynamic_memory_consumption(the_map.begin()->first);
        const bool dynamic_memory_T2 = has_dynamic_memory_consumption(the_map.begin()->second);
        if (dynamic_memory_T1 || dynamic_memory_T2) {
            typename Map_type::const_iterator it  = the_map.begin();
            const typename Map_type::const_iterator end = the_map.end();
            for (; it != end; ++it) {
                if (dynamic_memory_T1) total += dynamic_memory_consumption(it->first);
                if (dynamic_memory_T2) total += dynamic_memory_consumption(it->second);
            }
        }
    }
    return total;
}

#endif

}  // mdl
}  // mi

#endif
