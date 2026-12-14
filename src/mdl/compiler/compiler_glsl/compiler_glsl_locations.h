/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_GLSL_LOCATIONS_H
#define MDL_COMPILER_GLSL_LOCATIONS_H 1

#include <cstddef>

#include "compiler_glsl_cc_conf.h"

#include <mi/mdl/mdl_iowned.h>

namespace mi {
namespace mdl {
namespace glsl {

/// A source code location.
class Location : public Interface_owned
{
    typedef Interface_owned Base;
public:
    enum File_id { OWNER_FILE_IDX = 0 };

    /// Get the file ID.
    unsigned get_file_id() const { return m_file_id; }

    /// Get the line.
    unsigned get_line() const { return m_line; }

    /// Get the column:
    unsigned get_column() const { return m_column; }

public:
    /// Constructor.
    Location(
        size_t   file_id,
        unsigned line,
        unsigned column)
    : m_file_id(file_id)
    , m_line(line)
    , m_column(column)
    {
    }

    /// Copy-Constructor.
    Location(Location const &other)
    : m_file_id(other.m_file_id)
    , m_line(other.m_line)
    , m_column(other.m_column)
    {
    }

private:
    /// The file ID of this location.
    size_t m_file_id;
    /// The line of this location.
    unsigned m_line;
    /// The column of this location.
    unsigned m_column;
};

}  // glsl
}  // mdl
}  // mi

#endif
