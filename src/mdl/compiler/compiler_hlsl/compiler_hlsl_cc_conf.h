/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_HLSL_CC_CONF_H
#define MDL_COMPILER_HLSL_CC_CONF_H 1

// compiler specific stuff

#ifndef __has_feature
# define __has_feature(x) 0
#endif

/// HLSL_DELETED_FUNCTION - Expands to = delete if the compiler supports it.
/// Use to mark functions as uncallable.
#if (__has_feature(cxx_deleted_functions) || defined(__GXX_EXPERIMENTAL_CXX0X__))
// No version of MSVC currently supports this.
#define HLSL_DELETED_FUNCTION = delete
#else
#define HLSL_DELETED_FUNCTION
#endif

/// HLSL_FINAL - Expands to 'final' if the compiler supports it.
/// Use to mark classes or virtual methods as final.
#if __has_feature(cxx_override_control) || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define HLSL_FINAL final
#else
#define HLSL_FINAL
#endif

/// HLSL_OVERRIDE - Expands to 'override' if the compiler supports it.
/// Use to mark virtual methods as overriding a base class method.
#if __has_feature(cxx_override_control) || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define HLSL_OVERRIDE override
#else
#define HLSL_OVERRIDE
#endif

/// HLSL_CONSTEXPR - Expands to 'constexpr' if the compiler supports it.
/// Use to mark functions computing constant expressions.
#if __has_feature(cxx_constexpr) || defined(__GXX_EXPERIMENTAL_CXX0X__)
# define HLSL_CONSTEXPR constexpr
#else
# define HLSL_CONSTEXPR
#endif

#endif // MDL_COMPILER_HLSL_CC_CONF_H
