/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure



#ifndef BASE_SYSTEM_TEST_CASE_H
#define BASE_SYSTEM_TEST_CASE_H

#include "i_test_pretty_print.h"
#include "i_test_environment.h"
#include "i_test_current_location.h"

#include <base/system/stlext/i_stlext_concepts.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace MI { namespace TEST {

struct Test_case : public STLEXT::Abstract_interface
{
    virtual const std::string& name() const = 0;
    virtual void run() = 0;
};

class Named_test_case : public Test_case
{
    std::string const _name;

public:
    explicit Named_test_case(const std::string& name) : _name(name) { }
    const std::string& name() const { return _name; }
};

class Function_test_case : public Named_test_case
{
    void (* const _f)();

public:
    Function_test_case(const std::string& name, void (*f)()) : Named_test_case(name), _f(f)
    {
        assert(f);
    }
    void run()
    {
        (*_f)();
    }
};

template <class T>
class Method_test_case : public Named_test_case
{
    T& _object;
    void (T::*_method)();

public:
    Method_test_case(const std::string& name, T& obj, void (T::*method)())
        : Named_test_case(name), _object(obj), _method(method)
    {
        assert(_method);
    }
    void run()
    {
        (_object.*_method)();
    }
};

template <class T>
inline Method_test_case<T>* new_method_test_case(const std::string& name, T& obj, void (T::*method)())
{
    return new Method_test_case<T>(name, obj, method);
}

class Runtime_error : public std::runtime_error
{
    std::string const _msg;

public:
    Runtime_error(const std::string& ctx) : std::runtime_error(""), _msg(ctx)
    {
        std::cerr << what() << std::endl;
    }
    ~Runtime_error() throw()
    {
    }
    const char* what() const throw()
    {
        return _msg.c_str();
    }
};

struct Test_case_failure : public Runtime_error
{
    Test_case_failure(
        const std::string& lit, const std::string& exp, const std::string& ctx)
      : Runtime_error(
            ctx + ": failed check \"" + lit + "\""
             + (exp.empty() ? std::string() : std::string(" [") + exp + "]"))
    {
    }
};

struct Test_suite_failure : public Runtime_error
{
    Test_suite_failure(
        const std::string& lit, const std::string& exp, const std::string& ctx)
      : Runtime_error(
            ctx + ": failed critical check \"" + lit + "\""
            + (exp.empty() ? std::string("") : std::string(" [") + exp + "]"))
    {
    }
};

struct Test_case_skipped : public Runtime_error
{
    Test_case_skipped(const std::string& msg = {})
      : Runtime_error(msg)
    {
    }
};

// The check for test failure itself intentionally happens outside this function call. Otherwise,
// the function call overhead becomes noticable if the test macros are used inside a tight loop.
template <class Result_type>
void test_fail(
    std::string literal,
    std::string expression,
    const Current_location& location,
    std::string msg)
{
    std::string s(show(location));
    if (!msg.empty())
        s += ":" + msg;

    Result_type r(literal, expression, s);
    throw r;
}

template <class Number_type>
inline Number_type abs_distance(const Number_type& lhs, const Number_type& rhs)
{
    return lhs > rhs ? lhs - rhs : rhs - lhs;
}

template <class Result_type, class Iter1, class Iter2>
inline void is_equal_collection(
    const std::string& literal,
    const Current_location& location,
    Iter1 lb,
    Iter1 le,
    Iter2 rb,
    Iter2 re)
{
    std::string errors;

    for (size_t i(0); lb != le && rb != re; ++i, ++lb, ++rb)
    {
        if (!( *lb == *rb ))
        {
            if (!errors.empty()) errors += "; ";
            errors += std::string("index ") + show(i) + ": " + show(*lb) + " != " + show(*rb);
        }
    }
    if (!errors.empty())
    {
        Result_type r(literal, errors, show(location));
        throw r;
    }
    else if (lb != le || rb != re)
    {
        Result_type r(literal, "collections differ in length", show(location));
        throw r;
    }
}

template <class Result_type, class Iter1, class Iter2, class Number_type>
inline void is_close_collection(
    const std::string& literal,
    const Current_location& location,
    Iter1 lb,
    Iter1 le,
    Iter2 rb,
    Iter2 re,
    Number_type eps)
{
    std::string errors;

    for (size_t i(0); lb != le && rb != re; ++i, ++lb, ++rb)
    {
        if (!( abs_distance( *lb, *rb) < eps))
        {
            if (!errors.empty()) errors += "; ";
            errors += std::string("index ") + show(i) + ": abs(" + show(*lb) + " - " + show(*rb) + ") >= " + show(eps);
        }
    }
    if (!errors.empty())
    {
        Result_type r(literal, errors, show(location));
        throw r;
    }
    else if (lb != le || rb != re)
    {
        Result_type r(literal, "collections differ in length", show(location));
        throw r;
    }
}

}} // MI::TEST

#define MI_TEST_FUNCTION(func) \
    new MI::TEST::Function_test_case(MI::TEST::pretty_function_name(#func), &(func))

#define MI_TEST_METHOD(object, method) \
    new MI::TEST::Method_test_case<object>( MI::TEST::pretty_function_name(#method) \
                                          , *this, &object::method \
                                          )

// Keep the macro layer for expression text and call-site location. Lambdas keep temporary
// operands alive through both the comparison and failure formatting.
#define MI_TEST_LOCATION \
    MI::TEST::Current_location(__FILE__, __LINE__, mi_test_calling_function_name)

#define MI_TEST_EXPRESSION_MSG(result_type,expr,msg,expr_text) do { \
    auto mi_test_calling_function_name = MI_CURRENT_FUNCTION; \
    [&](const typename std::remove_reference<decltype((expr))>::type& test_eval_expr) { \
        if( !test_eval_expr ) \
            MI::TEST::test_fail<result_type>(expr_text, "", MI_TEST_LOCATION, msg); \
    }((expr)); \
} while( false )

// Nest the calls to preserve left-to-right evaluation of the operands.
#define MI_TEST_COMPARISON_MSG(result_type,lhs,rhs,msg,op,failed_op,lhs_text,rhs_text) do { \
    auto mi_test_calling_function_name = MI_CURRENT_FUNCTION; \
    [&](const typename std::remove_reference<decltype((lhs))>::type& test_eval_lhs) { \
        [&](const typename std::remove_reference<decltype((rhs))>::type& test_eval_rhs) { \
            if( !(test_eval_lhs op test_eval_rhs) ) \
                MI::TEST::test_fail<result_type>( \
                    std::string(lhs_text) + " " #op " " + rhs_text, \
                    MI::TEST::show(test_eval_lhs) + " " #failed_op " " + \
                        MI::TEST::show(test_eval_rhs), \
                    MI_TEST_LOCATION, msg); \
        }((rhs)); \
    }((lhs)); \
} while( false )

#define MI_TEST_CSTR_MSG(result_type,lhs,rhs,msg,op,failed_op,lhs_text,rhs_text) do { \
    auto mi_test_calling_function_name = MI_CURRENT_FUNCTION; \
    [&](const typename std::remove_reference<decltype((lhs))>::type& test_eval_lhs) { \
        [&](const typename std::remove_reference<decltype((rhs))>::type& test_eval_rhs) { \
            if( !(std::strcmp(test_eval_lhs, test_eval_rhs) op 0) ) \
                MI::TEST::test_fail<result_type>( \
                    std::string(lhs_text) + " " #op " " + rhs_text, \
                    '"' + MI::TEST::show(test_eval_lhs) + "\" " #failed_op " \"" + \
                        MI::TEST::show(test_eval_rhs) + '"', \
                    MI_TEST_LOCATION, msg); \
        }((rhs)); \
    }((lhs)); \
} while( false )

#define MI_TEST_CLOSE_MSG(result_type,lhs,rhs,eps,msg,lhs_text,rhs_text,eps_text) do { \
    auto mi_test_calling_function_name = MI_CURRENT_FUNCTION; \
    [&](const typename std::remove_reference<decltype((lhs))>::type& test_eval_lhs) { \
        [&](const typename std::remove_reference<decltype((rhs))>::type& test_eval_rhs) { \
            [&](const typename std::remove_reference<decltype((eps))>::type& test_eval_eps) { \
                if( !(MI::TEST::abs_distance(test_eval_lhs, test_eval_rhs) < test_eval_eps) ) \
                    MI::TEST::test_fail<result_type>( \
                        std::string("abs(") + lhs_text + " - " + rhs_text + ") < " + eps_text, \
                        std::string("abs(") + MI::TEST::show(test_eval_lhs) + " - " + \
                            MI::TEST::show(test_eval_rhs) + ") >= " + \
                            MI::TEST::show(test_eval_eps), \
                        MI_TEST_LOCATION, msg); \
            }((eps)); \
        }((rhs)); \
    }((lhs)); \
} while( false )

//
// MI_CHECK Macros
//

#define MI_CHECK_MSG(expr,msg) \
    MI_TEST_EXPRESSION_MSG(MI::TEST::Test_case_failure,expr,msg,#expr)

#define MI_CHECK_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,==,!=,#lhs,#rhs)

#define MI_CHECK_NOT_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,!=,==,#lhs,#rhs)

#define MI_CHECK_LESS_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,<,>=,#lhs,#rhs)

#define MI_CHECK_LESS_OR_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,<=,>,#lhs,#rhs)

#define MI_CHECK_GREATER_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,>,<=,#lhs,#rhs)

#define MI_CHECK_GREATER_OR_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,>=,<,#lhs,#rhs)

#define MI_CHECK_CLOSE_MSG(lhs,rhs,eps,msg) \
    MI_TEST_CLOSE_MSG(MI::TEST::Test_case_failure,lhs,rhs,eps,msg,#lhs,#rhs,#eps)

#define MI_CHECK_EQUAL_COLLECTIONS(lb,le,rb,re) \
    MI::TEST::is_equal_collection<MI::TEST::Test_case_failure> \
            ( std::string("{ ") + #lb + ", " + #le + " } == { " + #rb + ", " + #re + " }" \
            , MI_CURRENT_LOCATION \
            , (lb), (le), (rb), (re) \
            )

#define MI_CHECK_CLOSE_COLLECTIONS(lb,le,rb,re,eps) \
    MI::TEST::is_close_collection<MI::TEST::Test_case_failure> \
            ( std::string("{ ") + #lb + ", " + #le + " } == { " + #rb + ", " + #re + " }" \
            , MI_CURRENT_LOCATION \
            , (lb), (le), (rb), (re), (eps) \
            )

#define MI_CHECK_EQUAL_CSTR_MSG(lhs,rhs,msg) \
    MI_TEST_CSTR_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,==,!=,#lhs,#rhs)

#define MI_CHECK_NOT_EQUAL_CSTR_MSG(lhs,rhs,msg) \
    MI_TEST_CSTR_MSG(MI::TEST::Test_case_failure,lhs,rhs,msg,!=,==,#lhs,#rhs)

#define MI_CHECK_ZERO_MSG(expr,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_case_failure,expr,0,msg,==,!=,#expr,"0")

#define MI_CHECK(expr)                          MI_CHECK_MSG(expr,"")
#define MI_CHECK_EQUAL(lhs,rhs)                 MI_CHECK_EQUAL_MSG(lhs,rhs,"")
#define MI_CHECK_NOT_EQUAL(lhs,rhs)             MI_CHECK_NOT_EQUAL_MSG(lhs,rhs,"")
#define MI_CHECK_LESS(lhs,rhs)                  MI_CHECK_LESS_MSG(lhs,rhs,"")
#define MI_CHECK_LESS_OR_EQUAL(lhs,rhs)         MI_CHECK_LESS_OR_EQUAL_MSG(lhs,rhs,"")
#define MI_CHECK_GREATER(lhs,rhs)               MI_CHECK_GREATER_MSG(lhs,rhs,"")
#define MI_CHECK_GREATER_OR_EQUAL(lhs,rhs)      MI_CHECK_GREATER_OR_EQUAL_MSG(lhs,rhs,"")
#define MI_CHECK_CLOSE(lhs,rhs,eps)             MI_CHECK_CLOSE_MSG(lhs,rhs,eps,"")
#define MI_CHECK_EQUAL_CSTR(lhs,rhs)            MI_CHECK_EQUAL_CSTR_MSG(lhs,rhs,"")
#define MI_CHECK_NOT_EQUAL_CSTR(lhs,rhs)        MI_CHECK_NOT_EQUAL_CSTR_MSG(lhs,rhs,"")
#define MI_CHECK_ZERO(expr)                     MI_CHECK_ZERO_MSG(expr,"")

//
// MI_REQUIRE Macros
//

#define MI_REQUIRE_MSG(expr,msg) \
    MI_TEST_EXPRESSION_MSG(MI::TEST::Test_suite_failure,expr,msg,#expr)

#define MI_REQUIRE_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,==,!=,#lhs,#rhs)

#define MI_REQUIRE_NOT_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,!=,==,#lhs,#rhs)

#define MI_REQUIRE_LESS_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,<,>=,#lhs,#rhs)

#define MI_REQUIRE_LESS_OR_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,<=,>,#lhs,#rhs)

#define MI_REQUIRE_GREATER_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,>,<=,#lhs,#rhs)

#define MI_REQUIRE_GREATER_OR_EQUAL_MSG(lhs,rhs,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,>=,<,#lhs,#rhs)

#define MI_REQUIRE_CLOSE_MSG(lhs,rhs,eps,msg) \
    MI_TEST_CLOSE_MSG(MI::TEST::Test_suite_failure,lhs,rhs,eps,msg,#lhs,#rhs,#eps)

#define MI_REQUIRE_EQUAL_COLLECTIONS(lb,le,rb,re) \
    MI::TEST::is_equal_collection<MI::TEST::Test_suite_failure> \
            ( std::string("{ ") + #lb + ", " + #le + " } == { " + #rb + ", " + #re + " }" \
            , MI_CURRENT_LOCATION \
            , (lb), (le), (rb), (re) \
            )

#define MI_REQUIRE_CLOSE_COLLECTIONS(lb,le,rb,re,eps) \
    MI::TEST::is_close_collection<MI::TEST::Test_suite_failure> \
            ( std::string("{ ") + #lb + ", " + #le + " } == { " + #rb + ", " + #re + " }" \
            , MI_CURRENT_LOCATION \
            , (lb), (le), (rb), (re), (eps) \
            )

#define MI_REQUIRE_EQUAL_CSTR_MSG(lhs,rhs,msg) \
    MI_TEST_CSTR_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,==,!=,#lhs,#rhs)

#define MI_REQUIRE_NOT_EQUAL_CSTR_MSG(lhs,rhs,msg) \
    MI_TEST_CSTR_MSG(MI::TEST::Test_suite_failure,lhs,rhs,msg,!=,==,#lhs,#rhs)

#define MI_REQUIRE_ZERO_MSG(expr,msg) \
    MI_TEST_COMPARISON_MSG(MI::TEST::Test_suite_failure,expr,0,msg,==,!=,#expr,"0")

#define MI_REQUIRE(expr)                        MI_REQUIRE_MSG(expr,"")
#define MI_REQUIRE_EQUAL(lhs,rhs)               MI_REQUIRE_EQUAL_MSG(lhs,rhs,"")
#define MI_REQUIRE_NOT_EQUAL(lhs,rhs)           MI_REQUIRE_NOT_EQUAL_MSG(lhs,rhs,"")
#define MI_REQUIRE_LESS(lhs,rhs)                MI_REQUIRE_LESS_MSG(lhs,rhs,"")
#define MI_REQUIRE_LESS_OR_EQUAL(lhs,rhs)       MI_REQUIRE_LESS_OR_EQUAL_MSG(lhs,rhs,"")
#define MI_REQUIRE_GREATER(lhs,rhs)             MI_REQUIRE_GREATER_MSG(lhs,rhs,"")
#define MI_REQUIRE_GREATER_OR_EQUAL(lhs,rhs)    MI_REQUIRE_GREATER_OR_EQUAL_MSG(lhs,rhs,"")
#define MI_REQUIRE_CLOSE(lhs,rhs,eps)           MI_REQUIRE_CLOSE_MSG(lhs,rhs,eps,"")
#define MI_REQUIRE_EQUAL_CSTR(lhs,rhs)          MI_REQUIRE_EQUAL_CSTR_MSG(lhs,rhs,"")
#define MI_REQUIRE_NOT_EQUAL_CSTR(lhs,rhs)      MI_REQUIRE_NOT_EQUAL_CSTR_MSG(lhs,rhs,"")
#define MI_REQUIRE_ZERO(expr)                   MI_REQUIRE_ZERO_MSG(expr,"")

#endif // BASE_SYSTEM_TEST_CASE_H

