/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DB_I_DB_JOURNAL_TYPE_H
#define BASE_DATA_DB_I_DB_JOURNAL_TYPE_H

#include <vector>

#include "i_db_tag.h"

#include <mi/base/types.h>

namespace MI {

namespace DB {

/// The journal type is a bit field that is used to track types of changes per DB element.
class Journal_type
{
public:
    /// Constructor.
    ///
    /// \param type   Initial value.
    explicit Journal_type( mi::Uint32 type = 0) : m_type( type) { }

    /// Default copy constructor.
    Journal_type( const Journal_type&) = default;

    /// Default assignment operator.
    Journal_type& operator=( const Journal_type&) = default;

    /// Sets the bits set in \p other.
    void add_journal( mi::Uint32 other) { m_type |= other; }

    /// Sets the bits set in \p other.
    void add_journal( Journal_type other) {  m_type |= other.get_type(); }

    /// Clears the bits not set in \p other.
    void restrict_journal( mi::Uint32 other) { m_type &= other; }

    /// Clears the bits not set in \p other.
    void restrict_journal( Journal_type other) { m_type &= other.get_type(); }

    /// Returns the bit field.
    mi::Uint32 get_type() const { return m_type; }

    /// Indicates whether all the bits set in \p other are set in this journal type.
    bool is_set( Journal_type other) const
    { return (m_type & other.get_type()) == other.get_type(); }

private:
    /// Representation of the bit field.
    mi::Uint32 m_type;
};

/// Equality operator for journal_types.
inline bool operator==( const Journal_type& lhs, const Journal_type& rhs)
{
    return lhs.get_type() == rhs.get_type();
}

/// Inequality operator for journal_types.
inline bool operator!=( const Journal_type& lhs, const Journal_type& rhs)
{
    return !(lhs == rhs);
}

/// Constant for a journal type with no bits set.
static const Journal_type JOURNAL_NONE( 0u);

/// Constant for a journal type with all bits set.
static const Journal_type JOURNAL_ALL( ~0u);

/// The result of journal query is a vector of tags with corresponding journal types describing
/// the kind of changes.
///
/// Note that the same tag can occur multiple times, with the same or different journal types.
using Journal_query_result = std::vector<std::pair<DB::Tag, Journal_type>>;

} // namespace DB

} // namespace MI

#endif // BASE_DATA_DB_I_DB_JOURNAL_TYPE_H
