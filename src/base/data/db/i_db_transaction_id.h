/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DB_I_DB_TRANSACTION_ID_H
#define BASE_DATA_DB_I_DB_TRANSACTION_ID_H

#include <mi/base/types.h>

#include <climits>

namespace MI {

namespace DB {

/// A wrap-around counter based on mi::Uint32.
//
/// This implements a wrap-around counter that allows the counters to overflow while letting
/// comparisons still return meaningful result. This is based on the assumption that the compared
/// IDs are never expected to be more than UINT_MAX/2 apart from each other. If they are, than an
/// overflow is assumed and compare operators behave accordingly.
//
/// \note These comparison operators do \em not implement a strict total ordering. Standard library
///       containers for Transaction_id require an explicit (different) key comparison function.
///
class Transaction_id
{
public:
    /// Default constructor.
    Transaction_id() = default;

    /// Constructor from mi::Uint32.
    explicit Transaction_id( mi::Uint32 id) : m_id( id) { }

    /// Copy constructor.
    Transaction_id( const Transaction_id&) = default;

    /// Assignment operator.
    Transaction_id& operator=( const Transaction_id& other) = default;

    /// Assignment from mi::Uint32.
    Transaction_id& operator=( mi::Uint32 other)
    {
        m_id = other;
        return *this;
    }

    /// Returns the id value.
    mi::Uint32 operator()() const { return m_id; }

    /// Returns the id value.
    mi::Uint32 get_uint() const { return m_id; }

    /// Postfix increment operator.
    const Transaction_id operator++( int)
    {
        Transaction_id id( m_id);
        m_id++;
        return id;
    }

    /// Prefix increment operator.
    Transaction_id& operator++() { ++m_id; return *this; }

    /// Postfix decrement operator.
    const Transaction_id operator--( int)
    {
        Transaction_id id( m_id);
        m_id--;
        return id;
    }

    /// Prefix decrement operator.
    Transaction_id& operator--() { --m_id; return *this; }

private:
    mi::Uint32 m_id = 0;
};

inline Transaction_id operator+( const Transaction_id& lhs, const Transaction_id& rhs)
{
    return Transaction_id( lhs() + rhs());
}

inline Transaction_id operator-( const Transaction_id& lhs, const Transaction_id& rhs)
{
    return Transaction_id( lhs() - rhs());
}

inline Transaction_id operator+( const Transaction_id& lhs, const mi::Uint32 rhs)
{
    return Transaction_id( lhs() + rhs);
}

inline Transaction_id operator-( const Transaction_id& lhs, const mi::Uint32 rhs)
{
    return Transaction_id( lhs() - rhs);
}

inline Transaction_id operator+( const mi::Uint32 lhs, const Transaction_id& rhs)
{
    return Transaction_id( lhs + rhs());
}

inline Transaction_id operator-( const mi::Uint32 lhs, const Transaction_id& rhs)
{
    return Transaction_id( lhs - rhs());
}

/// \name Comparison operators
///
/// If the difference between the two operands is greater than half of what the counter can hold, an
/// overflow is assumed.
///
/// \note These comparison operators do \em not implement a strict total ordering. Standard library
///       containers for Transaction_id require an explicit (different) key comparison function.
//@{

inline bool operator==( const Transaction_id& lhs, const Transaction_id& rhs)
{
    return lhs() == rhs();
}

inline bool operator!=( const Transaction_id& lhs, const Transaction_id& rhs)
{
    return lhs() != rhs();
}

inline bool operator<( const Transaction_id& lhs, const Transaction_id& rhs)
{
    if( lhs() == rhs())
        return false;
    if( lhs() > rhs())
        return lhs() - rhs() > UINT_MAX / 2;
    return rhs() - lhs() <= UINT_MAX / 2;
}

inline bool operator<=( const Transaction_id& lhs, const Transaction_id& rhs)
{
    if( lhs() == rhs())
        return true;
    if( lhs() > rhs())
        return lhs() - rhs() > UINT_MAX / 2;
    return rhs() - lhs() <= UINT_MAX / 2;
}

inline bool operator>( const Transaction_id& lhs, const Transaction_id& rhs)
{
    if( lhs() == rhs())
        return false;
    if( lhs() > rhs())
        return lhs() - rhs() <= UINT_MAX / 2;
    return rhs() - lhs() > UINT_MAX / 2;
}

inline bool operator>=( const Transaction_id& lhs, const Transaction_id& rhs)
{
    if( lhs() == rhs())
        return true;
    if( lhs() > rhs())
        return lhs() - rhs() <= UINT_MAX / 2;
    return rhs() - lhs() > UINT_MAX / 2;
}

//@}

} /// namespace DB

} /// namespace MI

#endif /// BASE_DATA_DB_I_DB_TRANSACTION_ID_H

