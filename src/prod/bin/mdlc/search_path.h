/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef SEARCH_PATH_H
#define SEARCH_PATH_H 1

#include <cstdio>
#include <string>
#include <vector>

#include <mi/base/interface_implement.h>
#include <mi/mdl/mdl_mdl.h>

/// A module resolver.
class MDL_search_path : public mi::base::Interface_implement<mi::mdl::IMDL_search_path>
{
public:
    /// Get the number of search paths.
    ///
    /// \param set  the path set
    virtual size_t get_search_path_count(Path_set set) const;

    /// Get the i'th search path.
    ///
    /// \param set  the path set
    /// \param i    index of the path
    virtual char const *get_search_path(Path_set set, size_t i) const;

    /// Add a search path.
    void add_path(const char *path) { m_roots.push_back(path); }

public:
    /// Constructor.
    MDL_search_path();

private:
    /// The type of vectors of strings.
    typedef std::vector<std::string> String_vector;

    /// The search path roots.
    String_vector m_roots;
};

#endif
