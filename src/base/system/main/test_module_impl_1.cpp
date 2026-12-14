/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief  module system test suite

#include "pch.h"
#include "test_module_api.h"
#include "module_registration.h"
#include "module_registration_entry.h"
#include <base/system/test/i_test_current_location.h>
#include <iostream>

#ifdef DEBUG
#  define MI_TRACE(msg) std::cout << MI_CURRENT_FUNCTION_PRETTY << msg << std::endl
#else
#  define MI_TRACE(msg) ((void)0)
#endif

struct Test_module_impl_1 : public Test_module
{
    Test_module_impl_1()        { MI_TRACE(""); }
    ~Test_module_impl_1()       { MI_TRACE(""); }
    void run()                  { MI_TRACE(""); ++n_impl1_runs; }

    bool init()                 { MI_TRACE(""); return true; }
    void exit()                 { MI_TRACE(""); }

    static const char* get_name() { return "Test_module_impl_1"; }
};

static MI::SYSTEM::Module_registration<Test_module_impl_1> const
    register_test_module_1(MI::SYSTEM::M_MAIN, "MAIN");


// Allow link time detection.
MI::SYSTEM::Module_registration_entry* Test_module::get_instance()
{
    return register_test_module_1.init_module(register_test_module_1.get_name());
}

