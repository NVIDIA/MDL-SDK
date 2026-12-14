/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief Some basic definitions and macros required for the type traits.

#ifndef BASE_SYSTEM_STLEXT_TYPE_TRAITS_DEFS_H
#define BASE_SYSTEM_STLEXT_TYPE_TRAITS_DEFS_H

/// The MI_BOOST_STATIC_CONSTANT workaround.
/// On compilers which don't allow in-class initialization of static integral constant members,
/// we must use enums as a workaround if we want the constants to be available at compile-time.
/// This macro gives us a convenient way to declare such constants.
#ifdef MI_BOOST_NO_INCLASS_MEMBER_INITIALIZATION
#  define MI_BOOST_STATIC_CONSTANT(type, assignment) enum { assignment }
#else
#  define MI_BOOST_STATIC_CONSTANT(type, assignment) static const type assignment
#endif

/// The MI_IS_POD macro which checks whether a given type is a POD or not.
/// This works reliable only on compilers with built-in intrinsics, hence the default is \c false.
#undef MI_IS_POD
#if defined(_MSC_VER) && (_MSC_VER >=1400)                  // since VC++ 8
#   define MI_IS_POD(T) (!__is_class(T) || (__is_pod(T) && __has_trivial_constructor(T)) )
#endif
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ > 2)   // since g++ 4.3
#   define MI_IS_POD(T) __is_pod(T)
#endif
#ifndef MI_IS_POD
#   define MI_IS_POD(T) false
#endif


#endif
