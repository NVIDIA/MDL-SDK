/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

// Test floating point functions to identify special IEEE 754 values
// such as "not a number" (NaN), infinity, etc.

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>
#include <mi/math/function.h>
#include <limits> // for inf, NaN

using namespace MI;

// test function to abstract the floating point type
template <typename T>
void test_func()
{
    // check some "normal" float values
    T x = T(1.00123);
    for (int i = 0; i < 15; ++i, x *= x)
    {
        MI_CHECK(!mi::math::isnan(x));
        MI_CHECK(!mi::math::isinfinite(x));
        MI_CHECK(mi::math::isfinite(x));
        MI_CHECK(!mi::math::isnan(-x));
        MI_CHECK(!mi::math::isinfinite(-x));
        MI_CHECK(mi::math::isfinite(-x));
    }

    // check zero values
    MI_CHECK(!mi::math::isnan(T(0.)));
    MI_CHECK(!mi::math::isinfinite(T(0.)));
    MI_CHECK(mi::math::isfinite(T(0.)));
    MI_CHECK(!mi::math::isnan(T(-0.)));
    MI_CHECK(!mi::math::isinfinite(T(-0.)));
    MI_CHECK(mi::math::isfinite(T(-0.)));

    // check min / max values
    MI_CHECK(!mi::math::isnan(std::numeric_limits<T>::min()));
    MI_CHECK(!mi::math::isinfinite(std::numeric_limits<T>::min()));
    MI_CHECK(mi::math::isfinite(std::numeric_limits<T>::min()));
    MI_CHECK(!mi::math::isnan(std::numeric_limits<T>::max()));
    MI_CHECK(!mi::math::isinfinite(std::numeric_limits<T>::max()));
    MI_CHECK(mi::math::isfinite(std::numeric_limits<T>::max()));

    // check denormalized values
    MI_CHECK(!mi::math::isnan(std::numeric_limits<T>::denorm_min()));
    MI_CHECK(!mi::math::isinfinite(std::numeric_limits<T>::denorm_min()));
    MI_CHECK(mi::math::isfinite(std::numeric_limits<T>::denorm_min()));
    MI_CHECK(!mi::math::isnan(-std::numeric_limits<T>::denorm_min()));
    MI_CHECK(!mi::math::isinfinite(-std::numeric_limits<T>::denorm_min()));
    MI_CHECK(mi::math::isfinite(-std::numeric_limits<T>::denorm_min()));

    // check infinity
    MI_CHECK(std::numeric_limits<T>::has_infinity);
    MI_CHECK(!mi::math::isnan(std::numeric_limits<T>::infinity()));
    MI_CHECK(mi::math::isinfinite(std::numeric_limits<T>::infinity()));
    MI_CHECK(!mi::math::isfinite(std::numeric_limits<T>::infinity()));
    MI_CHECK(!mi::math::isnan(-std::numeric_limits<T>::infinity()));
    MI_CHECK(mi::math::isinfinite(-std::numeric_limits<T>::infinity()));
    MI_CHECK(!mi::math::isfinite(-std::numeric_limits<T>::infinity()));

    // check NaN
    MI_CHECK(std::numeric_limits<T>::has_quiet_NaN);
    MI_CHECK(mi::math::isnan(std::numeric_limits<T>::quiet_NaN()));
    MI_CHECK(!mi::math::isinfinite(std::numeric_limits<T>::quiet_NaN()));
    MI_CHECK(!mi::math::isfinite(std::numeric_limits<T>::quiet_NaN()));
}

MI_TEST_AUTO_FUNCTION( test_special_fp )
{
    // run tests for float and double
    test_func<float>();
    test_func<double>();
}

