/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_GLSL_CC_CONF_H_H
#define MDL_COMPILER_GLSL_CC_CONF_H_H 1

// compiler specific stuff

#ifndef __has_feature
# define __has_feature(x) 0
#endif

/// GLSL_DELETED_FUNCTION - Expands to = delete if the compiler supports it.
/// Use to mark functions as uncallable.
#if (__has_feature(cxx_deleted_functions) || defined(__GXX_EXPERIMENTAL_CXX0X__))
// No version of MSVC currently supports this.
#define GLSL_DELETED_FUNCTION = delete
#else
#define GLSL_DELETED_FUNCTION
#endif

/// GLSL_FINAL - Expands to 'final' if the compiler supports it.
/// Use to mark classes or virtual methods as final.
#if __has_feature(cxx_override_control) || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define GLSL_FINAL final
#else
#define GLSL_FINAL
#endif

/// GLSL_OVERRIDE - Expands to 'override' if the compiler supports it.
/// Use to mark virtual methods as overriding a base class method.
#if __has_feature(cxx_override_control) || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define GLSL_OVERRIDE override
#else
#define GLSL_OVERRIDE
#endif

/// GLSL_CONSTEXPR - Expands to 'constexpr' if the compiler supports it.
/// Use to mark functions computing constant expressions.
#if __has_feature(cxx_constexpr) || defined(__GXX_EXPERIMENTAL_CXX0X__)
# define GLSL_CONSTEXPR constexpr
#else
# define GLSL_CONSTEXPR
#endif

#endif // MDL_COMPILER_GLSL_CC_CONF_H_H
