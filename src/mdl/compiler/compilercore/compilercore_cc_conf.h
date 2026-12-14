/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_CC_CONF_H
#define MDL_COMPILERCORE_CC_CONF_H 1

#if defined(_MSC_VER) && (_MSC_VER >= 1700)
#include <sal.h>
#endif

/// Compiler specific stuff, mostly C++1X support, inspired by LLVM.

#ifndef __has_feature
# define __has_feature(x) 0
#endif

#ifndef __has_attribute
# define __has_attribute(x) 0
#endif

#ifndef __has_builtin
# define __has_builtin(x) 0
#endif

/// \macro __GNUC_PREREQ
/// Defines __GNUC_PREREQ if glibc's features.h isn't available.
#ifndef __GNUC_PREREQ
# if defined(__GNUC__) && defined(__GNUC_MINOR__)
#  define __GNUC_PREREQ(maj, min) ((__GNUC__ << 16) + __GNUC_MINOR__ >= ((maj) << 16) + (min))
# else
#  define __GNUC_PREREQ(maj, min) 0
# endif
#endif

/// Defined as true if the compiler supports rvalue references and <utility> provides the
/// one-argument std::move.
#if (__cplusplus >= 201103L) || __has_feature(cxx_rvalue_references) \
    || (defined(_MSC_VER) && _MSC_VER >= 1600)
#define MDL_RVALUE_REFERENCES 1
#define MDL_MOVE(e) std::move(e)
#else
#define MDL_RVALUE_REFERENCES 0
#define MDL_MOVE(e) e
#endif

/// MDL_DELETED_FUNCTION - Expands to = delete if the compiler supports it.
/// Use to mark functions as uncallable.
#if (__cplusplus >= 201103L) || __has_feature(cxx_deleted_functions) \
    || (defined(_MSC_VER) && _MSC_VER >= 1900)
#define MDL_DELETED_FUNCTION = delete
#else
#define MDL_DELETED_FUNCTION
#endif

/// MDL_FINAL - Expands to 'final' if the compiler supports it.
/// Use to mark classes or virtual methods as final.
#if (__cplusplus >= 201103L) || __has_feature(cxx_override_control) \
    || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define MDL_FINAL final
#else
#define MDL_FINAL
#endif

/// MDL_OVERRIDE - Expands to 'override' if the compiler supports it.
/// Use to mark virtual methods as overriding a base class method.
#if (__cplusplus >= 201103L) || __has_feature(cxx_override_control) \
    || (defined(_MSC_VER) && _MSC_VER >= 1700)
#define MDL_OVERRIDE override
#else
#define MDL_OVERRIDE
#endif

/// MDL_CONSTEXPR - Expands to 'constexpr' if the compiler supports it.
/// Use to mark functions computing constant expressions.
#if (__cplusplus >= 201103L) || __has_feature(cxx_constexpr) \
    || (defined(_MSC_VER) && _MSC_VER >= 1900)
# define MDL_CONSTEXPR constexpr
#else
# define MDL_CONSTEXPR
#endif

/// MDL_WARN_UNUSED_RESULT - Expands to '__attribute__((__warn_unused_result__))'
/// if the compiler supports it.
/// Use to mark functions whose result should not be ignored.
#if __has_attribute(warn_unused_result) || __GNUC_PREREQ(3, 4)
#define MDL_WARN_UNUSED_RESULT __attribute__((__warn_unused_result__))
#else
#define MDL_WARN_UNUSED_RESULT
#endif

/// MDL_CHECK_RESULT - Mark function whose return value should not be ignored.
/// expands to sal _Check_return_ on MSVC or MDL_WARN_UNUSED_RESULT otherwise.
/// Note MDL_CHECK_RESULT must be placed BEFORE the function declaration and
/// that a code analysis build is necessary (/analyze) on MSVC.
#if defined(_MSC_VER) && (_MSC_VER >= 1700)
#define MDL_CHECK_RESULT _Check_return_
#else
#define MDL_CHECK_RESULT MDL_WARN_UNUSED_RESULT
#endif

/// MDL_RETURNS_NONNULL - Mark a function that never returns a null pointer.
/// Place BEFORE the return type. On MSVC, /analyze is required for SAL checking.
#if defined(_MSC_VER) && (_MSC_VER >= 1700)
#define MDL_RETURNS_NONNULL _Ret_notnull_
#elif __has_attribute(returns_nonnull) || __GNUC_PREREQ(4, 9)
#define MDL_RETURNS_NONNULL __attribute__((returns_nonnull))
#else
#define MDL_RETURNS_NONNULL
#endif

/// MDL_NONNULL - Mark a pointer parameter that must not be null (MSVC SAL).
/// Place BEFORE the pointed-to type, e.g. \c MDL_NONNULL T *param.
/// On GCC/Clang, pair with MDL_NONNULL_FUNC() on the function declaration.
#if defined(_MSC_VER) && (_MSC_VER >= 1700)
#define MDL_NONNULL _Pre_notnull_
#else
#define MDL_NONNULL
#endif

/// MDL_NONNULL_FUNC - Mark non-null pointer parameters by 1-based index (GCC/Clang).
/// Place AFTER the function parameter list, e.g. \c void f(T *p) MDL_NONNULL_FUNC(1).
/// No-op on MSVC; use MDL_NONNULL on parameters there instead.
#if !defined(_MSC_VER) && (__has_attribute(nonnull) || __GNUC_PREREQ(3, 3))
#define MDL_NONNULL_FUNC(...) __attribute__((nonnull(__VA_ARGS__)))
#else
#define MDL_NONNULL_FUNC(...)
#endif

/// MDL_NOINLINE - On compilers where we have a directive to do so,
/// mark a method "not for inlining".
#if __has_attribute(noinline) || __GNUC_PREREQ(3, 4)
#define MDL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define MDL_NOINLINE __declspec(noinline)
#else
#define MDL_NOINLINE
#endif

/// MDL_ALWAYS_INLINE - On compilers where we have a directive to do
/// so, mark a method "always inline" because it is performance sensitive. GCC
/// 3.4 supported this but is buggy in various cases and produces unimplemented
/// errors, just use it in GCC 4.0 and later.
#if __has_attribute(always_inline) || __GNUC_PREREQ(4, 0)
#define MDL_ALWAYS_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define MDL_ALWAYS_INLINE __forceinline
#else
#define MDL_ALWAYS_INLINE
#endif

/// MDL_FALLTROUGH - mark that a case fall into the next one
#if __cplusplus >= 201703L
#define MDL_FALLTHROUGH  [[fallthrough]];
#elif __has_attribute(fallthrough)
#define MDL_FALLTHROUGH __attribute__((fallthrough));
#else
#define MDL_FALLTHROUGH
#endif

#if __cplusplus >= 201103L
#define MDL_STD_HAS_UNORDERED 1
#elif defined(_MSC_VER) && __cplusplus >= 199711L
// MS version is good enough
#define MDL_STD_HAS_UNORDERED 1
#else
#define MDL_STD_HAS_UNORDERED 0
#endif

#endif  // MDL_COMPILERCORE_CC_CONF_H
