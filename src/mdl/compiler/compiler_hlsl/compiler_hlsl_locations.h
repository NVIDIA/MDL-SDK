/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_HLSL_LOCATIONS_H
#define MDL_COMPILER_HLSL_LOCATIONS_H 1

#include "compiler_hlsl_cc_conf.h"

#include <mi/mdl/mdl_iowned.h>

namespace mi {
namespace mdl {
namespace hlsl {

/// A source code location.
class Location : public Interface_owned
{
    typedef Interface_owned Base;
public:
    enum File_id { OWNER_FILE_IDX = 0 };

    /// Get the line.
    unsigned get_line() const { return m_line; }

    /// Get the column.
    unsigned get_column() const { return m_column; }

    /// Get the file ID.
    unsigned get_file_id() const { return m_file_id; }

public:
    /// Constructor.
    Location(
        unsigned line,
        unsigned column,
        unsigned file_id = OWNER_FILE_IDX)
    : m_line(line)
    , m_column(column)
    , m_file_id(file_id)
    {
    }

private:
    /// The line of this location.
    unsigned m_line;
    /// The column of this location.
    unsigned m_column;
    /// The file ID of this location.
    unsigned m_file_id;
};

}  // hlsl
}  // mdl
}  // mi

#endif
