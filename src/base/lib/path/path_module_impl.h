/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_LIB_PATH_PATH_MODULE_IMPL_H
#define BASE_LIB_PATH_PATH_MODULE_IMPL_H

#include "i_path.h"

#include <mi/base/lock.h>

namespace MI {

namespace PATH {

/// Implementation class of the PATH module
class Path_module_impl : public Path_module
{
public:
    // methods of SYSTEM::IModule

    bool init();

    void exit();

    // methods of Path_module

    mi::Sint32 set_search_path( Kind kind, const Search_path& paths);

    const Search_path& get_search_path( Kind kind) const;

    void clear_search_path( Kind kind);

    size_t get_path_count( Kind kind) const;

    mi::Sint32 set_path( Kind kind, size_t index, const Path& path);

    const Path& get_path( Kind kind, size_t index) const;

    mi::Sint32 add_path( Kind kind, const Path& path);

    mi::Sint32 remove_path( Kind kind, const Path& path);

    std::string search( Kind kind, const std::string& file_name) const;

private:
    /// Lock for m_search_paths.
    mutable mi::base::Lock m_lock;

    /// The stored search paths. Needs m_lock.
    Search_path m_search_paths[N_KINDS];

    /// An empty string (for const reference return values).
    static const Path s_empty_string;
};

} // namespace PATH

} // namespace MI

#endif // BASE_LIB_PATH_PATH_MODULE_IMPL_H
