/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief Provide the inline functions for the time module. Inline functions for time module.

#ifndef BASE_HAL_TIME_INLINE_H
#define BASE_HAL_TIME_INLINE_H

namespace MI { namespace TIME {

// Constructor
inline Time::Time(double seconds) : m_seconds(seconds)
{
}

// Get the seconds of the class.
inline double Time::get_seconds() const
{
    return m_seconds;
}

// Compare a time to another time
inline bool Time::operator== (const Time & other) const
{
    return m_seconds == other.m_seconds;
}
inline bool Time::operator!= (const Time & other) const
{
    return m_seconds != other.m_seconds;
}
inline bool Time::operator< (const Time & other) const
{
    return m_seconds < other.m_seconds;
}
inline bool Time::operator<= (const Time & other) const
{
    return m_seconds <= other.m_seconds;
}
inline bool Time::operator> (const Time & other) const
{
    return m_seconds > other.m_seconds;
}
inline bool Time::operator>= (const Time & other) const
{
    return m_seconds >= other.m_seconds;
}

// Arithmetic for times
inline Time & Time::operator+= (const Time & other)
{
    m_seconds += other.m_seconds;
    return *this;
}
inline Time & Time::operator-= (const Time & other)
{
    m_seconds -= other.m_seconds;
    return *this;
}
inline Time Time::operator+ (const Time & other) const
{
    return m_seconds + other.m_seconds;
}
inline Time Time::operator- (const Time & other) const
{
    return m_seconds - other.m_seconds;
}
inline Time & Time::operator*= (const double & scalar)
{
    m_seconds *= scalar;
    return *this;
}
inline Time & Time::operator/= (const double & scalar)
{
    m_seconds /= scalar;
    return *this;
}
inline Time Time::operator* (const double & scalar) const
{
    return m_seconds * scalar;
}
inline Time Time::operator/ (const double & scalar) const
{
    return m_seconds / scalar;
}

}} // namespace MI::TIME

#endif // BASE_HAL_TIME_INLINE_H
