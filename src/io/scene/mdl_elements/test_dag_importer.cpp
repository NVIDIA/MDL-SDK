/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

// Tests for MDL::Dag_importer, in particular for the handling of DAG debug info.
//
// A DAG_DbgInfo only stores a file *ID*, which is an index into the file name table of the
// DAG_unit that owns the node. Two different DAG_units have in general different file tables.
// Hence, importing a DAG node from one DAG_unit into another one must translate the file IDs of
// the debug infos. These tests check that the *file name* that a debug info refers to is the same
// before and after the import.

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/scene/mdl_elements"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <string>
#include <vector>

#include "i_mdl_elements_utilities.h"
#include "test_shared.h"

#include <mi/base/handle.h>
#include <mi/mdl/mdl_code_generators.h>
#include <mi/mdl/mdl_generated_dag.h>
#include <mi/mdl/mdl_mdl.h>

#include <base/system/main/access_module.h>
#include <mdl/codegenerators/generator_dag/generator_dag_unit.h>
#include <mdl/integration/mdlnr/i_mdlnr.h>

using namespace MI;

namespace {

/// The file name a debug info refers to in the given unit, or a marker if it does not resolve.
std::string resolve_file_name( const mi::mdl::DAG_unit& unit, mi::mdl::DAG_DbgInfo dbg_info)
{
    const char* file_name = unit.get_fname( dbg_info);
    if( !file_name) {
        return "<unresolvable file id>";
    }
    return file_name;
}

/// Registers the given file names, in order, in the file table of the unit (IDs start at 1).
void register_file_names( mi::mdl::DAG_unit& unit, const std::vector<const char*>& file_names)
{
    for( const char* file_name : file_names) {
        unit.register_file_name( file_name);
    }
}

/// Creates a lambda function (used as DAG builder) with the given file names in its file table.
mi::mdl::ILambda_function* create_builder(
    mi::mdl::IMDL* mdl, const std::vector<const char*>& file_names)
{
    mi::mdl::ILambda_function* builder
        = mdl->create_lambda_function( mi::mdl::ILambda_function::LEC_CORE);
    register_file_names( builder->get_dag_unit(), file_names);
    return builder;
}

/// Creates an int constant with the given debug info in the given builder.
const mi::mdl::DAG_node* create_int_constant(
    mi::mdl::ILambda_function* builder, int value, mi::mdl::DAG_DbgInfo dbg_info)
{
    mi::mdl::IValue_factory* value_factory = builder->get_value_factory();
    return builder->create_constant( value_factory->create_int( value), dbg_info);
}

/// Imports a constant with debug info from a source unit into a destination unit.
/// \p source_file_names and \p destination_file_names are the file tables of the two units.
///
/// The imported constant must still refer to the file that the original constant referred to.
void check_constant_import(
    mi::mdl::IMDL* mdl,
    const std::vector<const char*>& source_file_names,
    const std::vector<const char*>& destination_file_names,
    unsigned source_file_id,
    const char* expected_file_name)
{
    mi::base::Handle<mi::mdl::ILambda_function> source( create_builder( mdl, source_file_names));
    mi::base::Handle<mi::mdl::ILambda_function> destination(
        create_builder( mdl, destination_file_names));

    const unsigned line = 17;
    const unsigned column = 5;
    mi::mdl::DAG_DbgInfo source_dbg_info( source_file_id, line, column);

    const mi::mdl::DAG_node* source_node
        = create_int_constant( source.get(), 42, source_dbg_info);
    MI_REQUIRE( source_node);

    // Sanity check of the test setup: the original node refers to the expected file.
    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( source->get_dag_unit(), source_node->get_dbg_info()).c_str(),
        expected_file_name);

    MDL::Dag_importer importer( destination.get(), &source->get_dag_unit());
    const mi::mdl::DAG_node* imported_node = importer.import( source_node);
    MI_REQUIRE( imported_node);

    // Line and column are not affected by file tables.
    mi::mdl::DAG_DbgInfo imported_dbg_info = imported_node->get_dbg_info();
    MI_CHECK_EQUAL( imported_dbg_info.get_line(), line);
    MI_CHECK_EQUAL( imported_dbg_info.get_column(), column);

    // The imported node must refer to the same file as the original node, but looked up in the
    // file table of the *destination* unit.
    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( destination->get_dag_unit(), imported_dbg_info).c_str(),
        expected_file_name);
}

/// Same file ID, but the file ID refers to different files in the two units.
void test_same_file_id_different_files( mi::mdl::IMDL* mdl)
{
    check_constant_import(
        mdl,
        /*source_file_names=*/ { "src_only.mdl"},
        /*destination_file_names=*/ { "dest_only.mdl"},
        /*source_file_id=*/ 1,
        /*expected_file_name=*/ "src_only.mdl");
}

/// The file ID of the source unit does not exist at all in the destination unit.
void test_file_id_out_of_range_in_destination( mi::mdl::IMDL* mdl)
{
    check_constant_import(
        mdl,
        /*source_file_names=*/ { "src_a.mdl", "src_b.mdl"},
        /*destination_file_names=*/ { },
        /*source_file_id=*/ 2,
        /*expected_file_name=*/ "src_b.mdl");
}

/// Both units know the same files, but registered in a different order. This is the most
/// realistic case, e.g., two units that were compiled from the same modules.
void test_same_files_different_order( mi::mdl::IMDL* mdl)
{
    check_constant_import(
        mdl,
        /*source_file_names=*/ { "a.mdl", "b.mdl"},
        /*destination_file_names=*/ { "b.mdl", "a.mdl"},
        /*source_file_id=*/ 1,
        /*expected_file_name=*/ "a.mdl");
}

/// File names that are already known to the destination unit are reused, only unknown file names
/// are added to its file table.
void test_file_table_extended_without_duplicates( mi::mdl::IMDL* mdl)
{
    mi::base::Handle<mi::mdl::ILambda_function> source(
        create_builder( mdl, { "a.mdl", "b.mdl"}));
    mi::base::Handle<mi::mdl::ILambda_function> destination( create_builder( mdl, { "b.mdl"}));
    const mi::mdl::DAG_unit& destination_unit = destination->get_dag_unit();

    const mi::mdl::DAG_node* node_in_a = create_int_constant(
        source.get(), 1, mi::mdl::DAG_DbgInfo( /*file_id=*/ 1, /*line=*/ 1, /*column=*/ 1));
    const mi::mdl::DAG_node* node_in_b = create_int_constant(
        source.get(), 2, mi::mdl::DAG_DbgInfo( /*file_id=*/ 2, /*line=*/ 2, /*column=*/ 2));
    MI_REQUIRE( node_in_a);
    MI_REQUIRE( node_in_b);

    MDL::Dag_importer importer( destination.get(), &source->get_dag_unit());

    // Only "a.mdl" is new for the destination unit.
    MI_CHECK_EQUAL( destination_unit.get_file_name_count(), 2);

    const mi::mdl::DAG_node* imported_node_in_a = importer.import( node_in_a);
    const mi::mdl::DAG_node* imported_node_in_b = importer.import( node_in_b);
    MI_REQUIRE( imported_node_in_a);
    MI_REQUIRE( imported_node_in_b);

    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( destination_unit, imported_node_in_a->get_dbg_info()).c_str(),
        "a.mdl");
    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( destination_unit, imported_node_in_b->get_dbg_info()).c_str(),
        "b.mdl");

    // The existing file ID of "b.mdl" is reused, importing did not add further file names.
    MI_CHECK_EQUAL( imported_node_in_b->get_dbg_info().get_file_id(), 1);
    MI_CHECK_EQUAL( destination_unit.get_file_name_count(), 2);
}

/// The special debug infos do not refer to a file name table and must not be changed.
void test_special_debug_infos( mi::mdl::IMDL* mdl)
{
    mi::base::Handle<mi::mdl::ILambda_function> source( create_builder( mdl, { "a.mdl"}));
    mi::base::Handle<mi::mdl::ILambda_function> destination( create_builder( mdl, { "b.mdl"}));

    MDL::Dag_importer importer( destination.get(), &source->get_dag_unit());

    MI_CHECK( importer.import( mi::mdl::DAG_DbgInfo::generated) == mi::mdl::DAG_DbgInfo::generated);
    MI_CHECK( importer.import( mi::mdl::DAG_DbgInfo::builtin) == mi::mdl::DAG_DbgInfo::builtin);
    MI_CHECK( importer.import( mi::mdl::DAG_DbgInfo()).empty());
}

/// Without a source unit there is no file table to translate from. The debug infos of imported
/// nodes are empty instead of referring to arbitrary files.
void test_without_source_unit( mi::mdl::IMDL* mdl)
{
    mi::base::Handle<mi::mdl::ILambda_function> destination( create_builder( mdl, { "b.mdl"}));

    MDL::Dag_importer importer( destination.get(), /*source_unit=*/ nullptr);

    MI_CHECK( importer.import(
        mi::mdl::DAG_DbgInfo( /*file_id=*/ 1, /*line=*/ 2, /*column=*/ 3)).empty());
}

/// Imports a call whose argument has debug info of a different file than the call itself.
/// All nodes of the imported DAG must refer to the original files.
void test_call_with_arguments( mi::mdl::IMDL* mdl)
{
    mi::base::Handle<mi::mdl::ILambda_function> source(
        create_builder( mdl, { "call_site.mdl", "argument_site.mdl"}));
    // Note: Neither file ID 1 nor file ID 2 may accidentally resolve to the right file here.
    mi::base::Handle<mi::mdl::ILambda_function> destination(
        create_builder( mdl, { "argument_site.mdl", "unrelated.mdl"}));

    const mi::mdl::DAG_node* argument = create_int_constant(
        source.get(), 42, mi::mdl::DAG_DbgInfo( /*file_id=*/ 2, /*line=*/ 20, /*column=*/ 3));
    MI_REQUIRE( argument);

    mi::mdl::DAG_call::Call_argument call_arguments[1] = {
        mi::mdl::DAG_call::Call_argument( argument, "x") };
    const mi::mdl::DAG_node* source_node = source->create_call(
        "test::identity(int)",
        mi::mdl::IDefinition::DS_UNKNOWN,
        call_arguments,
        /*num_call_args=*/ 1,
        source->get_type_factory()->create_int(),
        mi::mdl::DAG_DbgInfo( /*file_id=*/ 1, /*line=*/ 10, /*column=*/ 1));
    MI_REQUIRE( source_node);
    MI_REQUIRE( mi::mdl::as<mi::mdl::DAG_call>( source_node));

    MDL::Dag_importer importer( destination.get(), &source->get_dag_unit());
    const mi::mdl::DAG_node* imported_node = importer.import( source_node);
    MI_REQUIRE( imported_node);
    const mi::mdl::DAG_call* imported_call = mi::mdl::as<mi::mdl::DAG_call>( imported_node);
    MI_REQUIRE( imported_call);

    const mi::mdl::DAG_unit& destination_unit = destination->get_dag_unit();

    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( destination_unit, imported_call->get_dbg_info()).c_str(),
        "call_site.mdl");
    MI_CHECK_EQUAL_CSTR(
        resolve_file_name( destination_unit, imported_call->get_argument( 0)->get_dbg_info())
            .c_str(),
        "argument_site.mdl");
}

/// The file name table of the unit as a comma-separated list, e.g., "a.mdl,b.mdl".
std::string dump_file_names( const mi::mdl::DAG_unit& unit)
{
    std::string result;
    for( size_t index = 0; index < unit.get_file_name_count(); ++index) {
        if( index > 0) {
            result += ",";
        }
        result += unit.get_fname( index);
    }
    return result;
}

/// Copies the file name table of a source unit into a destination unit with
/// DAG_unit::copy_fname_table() and checks the result.
///
/// The return value signals whether the file IDs of the source unit are identical to the file IDs
/// of the destination unit afterwards, i.e., whether DAG_DbgInfo can be copied without
/// translation (callers rely on this). File names unknown to the destination unit are appended.
///
/// \param scenario                  Description of the scenario, used in failure messages.
/// \param source_file_names         The file table of the source unit.
/// \param destination_file_names    The file table of the destination unit before the copy.
/// \param expect_identical_ids      The expected return value.
/// \param expected_file_names       The expected file table of the destination unit afterwards,
///                                  as comma-separated list.
void check_copy_fname_table(
    mi::mdl::IMDL* mdl,
    const char* scenario,
    const std::vector<const char*>& source_file_names,
    const std::vector<const char*>& destination_file_names,
    bool expect_identical_ids,
    const char* expected_file_names)
{
    mi::base::Handle<mi::mdl::ILambda_function> source( create_builder( mdl, source_file_names));
    mi::base::Handle<mi::mdl::ILambda_function> destination(
        create_builder( mdl, destination_file_names));

    bool identical_ids = destination->get_dag_unit().copy_fname_table( source->get_dag_unit());

    MI_CHECK_EQUAL_MSG( identical_ids, expect_identical_ids, scenario);
    MI_CHECK_EQUAL_CSTR_MSG(
        dump_file_names( destination->get_dag_unit()).c_str(), expected_file_names, scenario);
}

void test_copy_fname_table( mi::mdl::IMDL* mdl)
{
    // The file IDs are identical: by construction for an empty destination, otherwise because the
    // destination has the same file names at the same positions (and possibly more).
    check_copy_fname_table( mdl, "empty destination",
        /*source=*/ { "a.mdl", "b.mdl", "c.mdl"}, /*destination=*/ { },
        /*expect_identical_ids=*/ true, /*expected_file_names=*/ "a.mdl,b.mdl,c.mdl");
    check_copy_fname_table( mdl, "identical tables",
        /*source=*/ { "a.mdl", "b.mdl"}, /*destination=*/ { "a.mdl", "b.mdl"},
        /*expect_identical_ids=*/ true, /*expected_file_names=*/ "a.mdl,b.mdl");
    check_copy_fname_table( mdl, "destination has the same prefix, source has more",
        /*source=*/ { "a.mdl", "b.mdl", "c.mdl"}, /*destination=*/ { "a.mdl", "b.mdl"},
        /*expect_identical_ids=*/ true, /*expected_file_names=*/ "a.mdl,b.mdl,c.mdl");
    check_copy_fname_table( mdl, "source has the same prefix, destination has more",
        /*source=*/ { "a.mdl", "b.mdl"}, /*destination=*/ { "a.mdl", "b.mdl", "c.mdl"},
        /*expect_identical_ids=*/ true, /*expected_file_names=*/ "a.mdl,b.mdl,c.mdl");

    // The file IDs differ: no duplicates are added, new file names are appended.
    check_copy_fname_table( mdl, "same file names in a different order",
        /*source=*/ { "a.mdl", "b.mdl"}, /*destination=*/ { "b.mdl", "a.mdl"},
        /*expect_identical_ids=*/ false, /*expected_file_names=*/ "b.mdl,a.mdl");
    check_copy_fname_table( mdl, "no overlap, new file names are shifted",
        /*source=*/ { "a.mdl"}, /*destination=*/ { "x.mdl"},
        /*expect_identical_ids=*/ false, /*expected_file_names=*/ "x.mdl,a.mdl");
    check_copy_fname_table( mdl, "same start, then a different file name",
        /*source=*/ { "a.mdl", "b.mdl"}, /*destination=*/ { "a.mdl", "x.mdl"},
        /*expect_identical_ids=*/ false, /*expected_file_names=*/ "a.mdl,x.mdl,b.mdl");
    check_copy_fname_table( mdl, "partial overlap and a duplicate in the source",
        /*source=*/ { "a.mdl", "b.mdl", "a.mdl"}, /*destination=*/ { "b.mdl", "x.mdl"},
        /*expect_identical_ids=*/ false, /*expected_file_names=*/ "b.mdl,x.mdl,a.mdl");
}

/// Runs a scenario with the database and the MDL compiler set up.
void run_scenario( void (*scenario)( mi::mdl::IMDL*))
{
    Unified_database_access db_access;
    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    MI_REQUIRE( mdl);
    scenario( mdl.get());
}

} // anonymous namespace

// A failing check aborts the enclosing test function. Hence, each scenario is a separate test
// function such that all scenarios are reported independently.

MI_TEST_AUTO_FUNCTION( test_same_file_id_different_files_scenario)
{
    run_scenario( test_same_file_id_different_files);
}

MI_TEST_AUTO_FUNCTION( test_file_id_out_of_range_in_destination_scenario)
{
    run_scenario( test_file_id_out_of_range_in_destination);
}

MI_TEST_AUTO_FUNCTION( test_same_files_different_order_scenario)
{
    run_scenario( test_same_files_different_order);
}

MI_TEST_AUTO_FUNCTION( test_file_table_extended_without_duplicates_scenario)
{
    run_scenario( test_file_table_extended_without_duplicates);
}

MI_TEST_AUTO_FUNCTION( test_special_debug_infos_scenario)
{
    run_scenario( test_special_debug_infos);
}

MI_TEST_AUTO_FUNCTION( test_without_source_unit_scenario)
{
    run_scenario( test_without_source_unit);
}

MI_TEST_AUTO_FUNCTION( test_call_with_arguments_scenario)
{
    run_scenario( test_call_with_arguments);
}

MI_TEST_AUTO_FUNCTION( test_copy_fname_table_scenario)
{
    run_scenario( test_copy_fname_table);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
