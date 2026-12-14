/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure
///
/// - show<T>()               format an object of type T and return a string
/// - pretty_function_name()  pretty-print a function name as readable text
/// - pad_to_length()         add padding to reach the specified length
/// - result_column()         pad progress indicator texts to this column
///
/// The functions provided in this module are mostly used by the test
/// driver, but they might also be useful to regression test writers --
/// particularly show().

#ifndef BASE_SYSTEM_TEST_PRETTY_PRINT_H
#define BASE_SYSTEM_TEST_PRETTY_PRINT_H

#include <string>
#include <vector>
#include <sstream>
#include <iterator>
#include <cctype>
#include <functional>
#include <algorithm>

namespace MI { namespace TEST {

template <class T>
inline std::string show(T const & val)
{
    std::ostringstream os;
    os.setf( std::ios::fixed );
    os.unsetf( std::ios::showpoint );
    os.precision( 16 );
    os << val;
    return os.str();
}

template <>
inline std::string show(std::ptrdiff_t const & val)
{
    std::ostringstream os;
    os << static_cast<long long int>(val);
    return os.str();
}

template <>
inline std::string show(char const & val)
{
    std::ostringstream os;            // TODO: Use isprint(3) to determine whether the
    os << '\'' << val << '\'';          // value is printable. If it isn't, show it in hex.
    return os.str();
}

#if (__cplusplus >= 201402L) || (defined(_MSC_VER) && _MSC_VER >= 1900)
template <>
inline std::string show(const std::nullptr_t&)
{
    return "<null>";
}
#endif

inline std::string pretty_function_name(std::string name)
{
    std::replace(name.begin(), name.end(), '_', ' ');
    return name;
}

inline std::string pad_to_length(std::string name, size_t pad_to_length)
{
    size_t pad( pad_to_length - std::min<size_t>(pad_to_length, name.size()) );
    if (pad)
    {
        name.push_back(' ');
        if (--pad) name.append(pad, '.');
    }
    return name;
}

inline size_t result_column() { return 63u; }

}} // MI::TEST

namespace std {

template <class Lhs, class Rhs>
inline std::ostream & operator<< (std::ostream & os, std::pair<Lhs,Rhs> const & p)
{
    return os << "(" << p.first << "," << p.second << ")";
}

template <typename T>
inline std::ostream& operator<<(std::ostream& str, const std::vector<T>& vec)
{
    std::copy(vec.begin(), vec.end(), std::ostream_iterator<T>(str, " "));
    return str;
}

} // std

#endif // BASE_SYSTEM_TEST_PRETTY_PRINT_H
