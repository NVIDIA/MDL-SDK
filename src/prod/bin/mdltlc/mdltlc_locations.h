/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDLTLC_LOCATIONS_H
#define MDLTLC_LOCATIONS_H 1

#include <cstddef>

#include <mi/mdl/mdl_iowned.h>

/// A source code location.
class Location : public mi::mdl::Interface_owned
{
    typedef mi::mdl::Interface_owned Base;
public:
    enum File_id { OWNER_FILE_IDX = 0 };

    /// Get the file ID.
    size_t get_file_id() const { return m_file_id; }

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
    // No assignment operator.
    Location &operator=(Location const &other);

private:
    /// The file ID of this location.
    size_t const m_file_id;
    /// The line of this location.
    unsigned const m_line;
    /// The column of this location.
    unsigned const m_column;
};

#endif
