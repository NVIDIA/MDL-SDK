/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include "i_test_auto_case.h"

#include <memory>
#include <sstream>

namespace {

struct Lifetime_probe
{
    explicit Lifetime_probe(bool &flag) : m_flag(flag) { m_flag = true; }
    ~Lifetime_probe() { m_flag = false; }

    bool &operator*() { return m_flag; }

    bool &m_flag;
};

} // anonymous namespace

MI_TEST_AUTO_FUNCTION( check_that_macro_parameters_are_sufficiently_parenthesized )
{
    MI_CHECK_EQUAL( 1u, 3u & 1u );
}

MI_TEST_AUTO_FUNCTION( check_temporary_operand_lifetime )
{
    bool left_alive = false;
    MI_CHECK_EQUAL(*Lifetime_probe(left_alive), true);
    MI_CHECK(!left_alive);

    bool right_alive = false;
    MI_CHECK_EQUAL(true, *Lifetime_probe(right_alive));
    MI_CHECK(!right_alive);

    MI_CHECK_EQUAL(*std::unique_ptr<int>(new int(7)), 7);
    MI_REQUIRE_EQUAL(*std::unique_ptr<int>(new int(7)), 7);
}

MI_TEST_AUTO_FUNCTION( check_operand_evaluation_order )
{
    int order = 0;
    int left_calls = 0;
    int right_calls = 0;
    auto left = [&]() { ++left_calls; order = 1; return 7; };
    auto right = [&]() { ++right_calls; if (order == 1) order = 2; return 7; };

    MI_CHECK_EQUAL(left(), right());
    MI_CHECK_EQUAL(left_calls, 1);
    MI_CHECK_EQUAL(right_calls, 1);
    MI_CHECK_EQUAL(order, 2);
}

MI_TEST_AUTO_FUNCTION( check_specialized_macros )
{
    MI_CHECK_EQUAL_CSTR("same", "same");
    MI_CHECK_NOT_EQUAL_CSTR("left", "right");
    MI_REQUIRE_EQUAL_CSTR("same", "same");
    MI_REQUIRE_NOT_EQUAL_CSTR("left", "right");
    MI_CHECK_ZERO(0);
    MI_REQUIRE_ZERO(0);
}

MI_TEST_AUTO_FUNCTION( check_float_epsilon_range_comparison )
{
    MI_CHECK_CLOSE( 0.0f, 0.0f, 0.00001f );
    MI_CHECK_CLOSE( 0.00001f, 0.00001f, 0.00001f );

    MI_CHECK_CLOSE( 0.0f, 0.0f, 0.00001f );
    MI_CHECK_CLOSE( 0.00001f, 0.00001f, 0.00001f );
    MI_CHECK_CLOSE( 0.000001f, 0.000002f, 0.00001f );
}

MI_TEST_AUTO_FUNCTION( check_integer_epsilon_range_comparison )
{
    MI_CHECK_CLOSE( 0, 0, 0.00001f );
    MI_CHECK_CLOSE( 237701, 237701, 0.0001 );

    MI_CHECK_CLOSE( 0, 1, 1.0001f );
    MI_CHECK_CLOSE( 237701, 237702, 1.0001f );
}
