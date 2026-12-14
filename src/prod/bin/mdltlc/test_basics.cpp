/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Basic Test Suite prod/bin/mdltlc"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>
#include <mi/mdl/mdl_mdl.h>

#include <mdl/compiler/compilercore/compilercore_mdl.h>

#include <filesystem>
#include <fstream>

#include "mdltlc_compiler_options.h"
#include "mdltlc_compiler.h"
#include "mdltlc.h"

namespace fs = std::filesystem;

MI_TEST_AUTO_FUNCTION( test_cli_unknown_option_fails )
{
    char program[] = "mdltlc";
    char option[] = "--definitely-unknown";
    char *argv[] = { program, option };

    Mdltlc app(program);
    MI_CHECK_EQUAL(app.run(2, argv), EXIT_FAILURE);
}

MI_TEST_AUTO_FUNCTION( test_generated_header_guard_sanitizes_file_stem )
{
    std::string output_dir("test_output_header_guard");
    fs::remove_all(output_dir);
    fs::create_directory(output_dir);

    std::string input_file(output_dir + "/header-guard.mdltl");
    {
        std::ofstream f(input_file, std::ofstream::out);
        f << "\n";
    }

    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::IAllocator *allocator = imdl->get_mdl_allocator();

    mi::mdl::Allocator_builder builder(allocator);
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));

    Compiler_options &comp_options = compiler->get_compiler_options();
    comp_options.add_filename(input_file.c_str());
    comp_options.set_generate(true);
    comp_options.set_output_dir(output_dir.c_str());
    comp_options.set_silent(true);

    unsigned err_count = 0;
    compiler->run(err_count);
    MI_CHECK_EQUAL(err_count, 0);

    std::ifstream h_file(output_dir + "/header-guard.h", std::ifstream::in);
    MI_CHECK(h_file.good());

    bool saw_ifndef = false;
    bool saw_define = false;
    std::string line;
    while (std::getline(h_file, line)) {
        if (line == "#ifndef MDL_DISTILLER_DIST_HEADER_GUARD_H") {
            saw_ifndef = true;
        }
        if (line == "#define MDL_DISTILLER_DIST_HEADER_GUARD_H") {
            saw_define = true;
        }
    }

    MI_CHECK(saw_ifndef);
    MI_CHECK(saw_define);
}

// Test the Compiler_options class.
MI_TEST_AUTO_FUNCTION( test_compiler_options )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::IAllocator *allocator = imdl->get_mdl_allocator();
    mi::mdl::Memory_arena arena(allocator);

    Compiler_options opts(&arena);

    opts.set_generate(true);
    opts.set_all_errors(true);
    opts.set_debug_builtin_loading(true);
    opts.set_debug_dump_builtins(true);
    opts.set_verbosity(9);
    opts.add_filename("tests/testname1.mdltl");
    opts.add_filename("tests/testname2.mdltl");

    MI_CHECK_EQUAL(opts.get_generate(), true);
    MI_CHECK_EQUAL(opts.get_all_errors(), true);
    MI_CHECK_EQUAL(opts.get_debug_builtin_loading(), true);
    MI_CHECK_EQUAL(opts.get_debug_dump_builtins(), true);
    MI_CHECK_EQUAL(opts.get_verbosity(), 9);
    MI_CHECK_EQUAL(opts.get_filename_count(), 2);
    MI_CHECK_EQUAL(std::string(opts.get_filename(0)), "tests/testname1.mdltl");
    MI_CHECK_EQUAL(std::string(opts.get_filename(1)), "tests/testname2.mdltl");

    opts.set_generate(false);
    opts.set_all_errors(false);
    opts.set_debug_builtin_loading(false);
    opts.set_debug_dump_builtins(false);
    opts.set_verbosity(1);
    opts.add_filename("tests/testname3.mdltl");

    MI_CHECK_EQUAL(opts.get_generate(), false);
    MI_CHECK_EQUAL(opts.get_all_errors(), false);
    MI_CHECK_EQUAL(opts.get_debug_builtin_loading(), false);
    MI_CHECK_EQUAL(opts.get_debug_dump_builtins(), false);
    MI_CHECK_EQUAL(opts.get_verbosity(), 1);
    MI_CHECK_EQUAL(opts.get_filename_count(), 3);
    MI_CHECK_EQUAL(std::string(opts.get_filename(0)), "tests/testname1.mdltl");
    MI_CHECK_EQUAL(std::string(opts.get_filename(1)), "tests/testname2.mdltl");
    MI_CHECK_EQUAL(std::string(opts.get_filename(2)), "tests/testname3.mdltl");
}

// Create a compiler and run it in check-only mode on an empty mdltl
// corpus file as a basic smoke test.
MI_TEST_AUTO_FUNCTION( test_compiler_creation )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::IAllocator *allocator = imdl->get_mdl_allocator();

    mi::mdl::Allocator_builder builder(allocator);

    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));

    std::string test_dir(MI::TEST::mi_src_path("prod/bin/mdltlc") + "/tests/");
    std::string filename(test_dir + "corpus/type_checking/valid/empty_input.mdltl");

    Compiler_options &comp_options = compiler->get_compiler_options();
    comp_options.add_filename(filename.c_str());

    unsigned err_count = 0;

    compiler->run(err_count);

    MI_CHECK_EQUAL(err_count, 0);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
