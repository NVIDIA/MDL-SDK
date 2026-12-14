/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************
 * Module:      prod/test/base
 * Purpose:     regression test public/mi/base components
 *****************************************************************************/

// Note: this test is different from most other unit tests. It does not use
// the unit testing framework. It is a compile-time test, not a run-time test.

// Check that mi/base/config.h can be compiled with a C compiler,
// even if MI_BASE_STD_NAMESPACE is defined.

#ifdef __cplusplus
#error test needs to be compiled with a C compiler, not a C++ compiler
#endif

#define MI_BASE_STD_NAMESPACE
#include <mi/base/config.h>

void some_function_to_make_weird_compilers_happy(int x) { }
