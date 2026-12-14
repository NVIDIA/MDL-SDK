/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief The definition of some basic types, eg \c True_type and \c False_type.

#include "stlext_type_traits_defs.h"

#ifndef BASE_SYSTEM_STLEXT_TYPE_TRAITS_BASE_TYPES_H
#define BASE_SYSTEM_STLEXT_TYPE_TRAITS_BASE_TYPES_H

namespace MI {
namespace STLEXT {

/// The base class for value-based type traits.
template <typename T, T val>
struct Integral_constant
{
    typedef Integral_constant<T, val>  type;
    typedef T                          value_type;
    MI_BOOST_STATIC_CONSTANT(T, value = val);
};

// Since we haven't defined this yet it should always be initialized here.
#if !defined(MI_BOOST_NO_INCLASS_MEMBER_INITIALIZATION)
template <typename T, T val>
T const Integral_constant<T, val>::value;
#endif

/// The convenient typedef for the \c true case.
typedef Integral_constant<bool, true>  True_type;
/// The convenient typedef for the \c false case.
typedef Integral_constant<bool, false> False_type;

}
}

#endif
