/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

// Note: most tests for this module are in prod/lib/neuray/test_imdl_module.cpp.
// This directory contains additional tests, sometimes for internal functionality that is not
// directly (or easily) accessible via the API.

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/scene/mdl_elements"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <chrono>
#include <filesystem>
#include <thread>
#include <tuple>

#include "i_mdl_elements_compiled_material.h"
#include "i_mdl_elements_function_call.h"
#include "i_mdl_elements_function_definition.h"
#include "i_mdl_elements_module.h"
#include "i_mdl_elements_resource_callback.h"
#include "i_mdl_elements_utilities.h"
#include "mdl_elements_detail.h"
#include "mdl_elements_utilities.h"
#include "test_shared.h"

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/iexport_result.h>
#include <mi/mdl/mdl_mdl.h>
#include <mi/mdl/mdl_modules.h>

#include <base/hal/disk/disk_file_reader_writer_impl.h>
#include <base/hal/disk/disk_utils.h>
#include <base/hal/thread/i_thread_thread.h>
#include <base/hal/thread/i_thread_condition.h>
#include <base/lib/config/config.h>
#include <base/lib/log/i_log_logger.h>
#include <base/lib/log/i_log_module.h>
#include <base/lib/path/i_path.h>
#include <base/lib/plug/i_plug.h>
#include <base/data/db/i_db_access.h>
#include <base/data/db/i_db_database.h>
#include <base/data/db/i_db_scope.h>
#include <base/data/db/i_db_transaction.h>
#include <base/data/serial/i_serial_buffer_serializer.h>
#include <mdl/compiler/compilercore/compilercore_comparator.h>
#include <io/image/image/i_image.h>
#include <io/scene/bsdf_measurement/i_bsdf_measurement.h>
#include <io/scene/dbimage/i_dbimage.h>
#include <io/scene/lightprofile/i_lightprofile.h>
#include <io/scene/texture/i_texture.h>
#include <prod/lib/neuray/test_shared.h> // for plugin_path_openimageio

namespace fs = std::filesystem;

using namespace MI;

#undef MI_CHECK_CTX
#undef MI_CHECK_CTX_RESULT

// Checks that there are no error messages (and dumps them otherwise).
#define MI_CHECK_CTX( context) \
    log_messages( context, 0); \
    MI_CHECK_EQUAL( (context)->get_error_messages_count(), 0);

// Checks that the context result matches the given result.
#define MI_CHECK_CTX_RESULT( context, result) \
    MI_CHECK_EQUAL( (context)->get_result(), result);

// Check the default compiled material
void test_get_default_compiled_material( DB::Transaction* transaction)
{
    std::unique_ptr<MDL::Mdl_compiled_material> cm(
        MDL::get_default_compiled_material( transaction));
    MI_CHECK( cm);
}

void test_jitted_environment_function( DB::Transaction* transaction)
{
    DB::Tag fc_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::fc_color");
    DB::Access<MDL::Mdl_function_call> fc( fc_tag, transaction);

    mi::Sint32 errors;
    mi::base::Handle<mi::mdl::IGenerated_code_lambda_function> lf( fc->create_jitted_function(
        transaction, /*environment_context*/ true, /*mdl_meters_per_scene_unit*/ 1.0f,
        /*mdl_wavelength_min*/ 380.0f, /*mdl_wavelength_max*/ 780.0f, &errors));
    MI_CHECK_EQUAL( 0, errors);
    MI_CHECK( lf);

    lf->init( transaction, nullptr, nullptr);
    mi::mdl::RGB_color result;
    mi::mdl::Shading_state_environment state;
    state.direction.x = 0.1f;
    state.direction.y = 0.2f;
    state.direction.z = 0.3f;
    lf->run_environment( 0, &result, &state);
    lf->term();
    MI_CHECK( result.r == 0.1f && result.g == 0.2f && result.b == 0.3f);
}

// *************************************************************************************************

void check_texture(
    DB::Transaction* transaction,
    const MDL::IExpression_list* expressions,
    const char* expr_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    mi::base::Handle<const MDL::IExpression> expr( expressions->get_expression( expr_name));
    MI_CHECK( expr);
    mi::base::Handle<const MDL::IExpression_constant> constant(
        expr->get_interface<MDL::IExpression_constant>());
    mi::base::Handle<const MDL::IValue_resource> resource(
        constant->get_value<MDL::IValue_resource>());
    DB::Tag resource_tag = resource->get_value();

    bool tag_available = mode != MDL::NOT_RESOLVED;
    MI_CHECK_EQUAL( !resource_tag, !tag_available || !success);

    if( !file_path)
        MI_CHECK( resource->get_file_path( transaction).empty());
    else
        MI_CHECK_EQUAL( resource->get_file_path( transaction), file_path);

    if( !resource_tag)
        return;

    DB::Access<TEXTURE::Texture> texture( resource_tag, transaction);
    DB::Tag image_tag = texture->get_image();
    MI_CHECK( image_tag);
    DB::Access<DBIMAGE::Image> image( image_tag, transaction);
    MI_CHECK( image->get_original_filename().empty());
    MI_CHECK_EQUAL( image->is_loaded(), mode == MDL::DEFAULT);
}

void check_texture_def(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fd->get_defaults());
    check_texture( transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_texture_def(
    DB::Transaction* transaction,
    const char* db_element_name,
    const std::vector<mi::Size> body_arg_index_sequence,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    MI_CHECK( !body_arg_index_sequence.empty());

    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IExpression> expr( fd->get_body( transaction));
    mi::base::Handle<const MDL::IExpression_direct_call> body_call(
        expr->get_interface<MDL::IExpression_direct_call>());
    mi::base::Handle<const MDL::IExpression_list> arguments( body_call->get_arguments());

    for( mi::Size i = 0, n = body_arg_index_sequence.size(); i+1 < n; ++i) {
        expr = arguments->get_expression( body_arg_index_sequence[i]);
        body_call = expr->get_interface<MDL::IExpression_direct_call>();
        arguments = body_call->get_arguments();
    }
    const char* arg_name = arguments->get_name(
        body_arg_index_sequence[body_arg_index_sequence.size()-1]);
    check_texture( transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_texture_call(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_call> fc( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fc->get_arguments());
    check_texture( transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_texture_array_def(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    const std::vector<const char*>& file_paths)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fd->get_defaults());
    mi::base::Handle<const MDL::IExpression> expr( arguments->get_expression( arg_name));
    MI_CHECK( expr);
    mi::base::Handle<const MDL::IExpression_constant> constant(
        expr->get_interface<MDL::IExpression_constant>());
    MI_CHECK( constant);
    mi::base::Handle<const MDL::IValue_array> array(
        constant->get_value<MDL::IValue_array>());
    MI_CHECK( array);
    MI_CHECK_EQUAL( array->get_size(), file_paths.size());

    for( mi::Size i = 0, n = array->get_size(); i < n; ++i) {
        mi::base::Handle<const MDL::IValue_texture> texture(
            array->get_value<MDL::IValue_texture>( i));
        MI_CHECK( texture);
        MI_CHECK( texture->get_value().is_valid());
        MI_CHECK_EQUAL( texture->get_file_path( transaction), file_paths[i]);
    }
}

void check_light_profile(
    DB::Transaction* transaction,
    const MDL::IExpression_list* expressions,
    const char* expr_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    mi::base::Handle<const MDL::IExpression> expr( expressions->get_expression( expr_name));
    MI_CHECK( expr);
    mi::base::Handle<const MDL::IExpression_constant> constant(
        expr->get_interface<MDL::IExpression_constant>());
    mi::base::Handle<const MDL::IValue_resource> resource(
        constant->get_value<MDL::IValue_resource>());
    DB::Tag resource_tag = resource->get_value();

    bool tag_available = mode != MDL::NOT_RESOLVED;
    MI_CHECK_EQUAL( !resource_tag, !tag_available || !success);

    if( !file_path)
        MI_CHECK( resource->get_file_path( transaction).empty());
    else
        MI_CHECK_EQUAL( resource->get_file_path( transaction), file_path);

    if( !resource_tag)
        return;

    DB::Access<LIGHTPROFILE::Lightprofile> lightprofile( resource_tag, transaction);
    MI_CHECK( lightprofile->get_original_filename().empty());
    MI_CHECK_EQUAL( lightprofile->is_loaded(), mode == MDL::DEFAULT);
}

void check_light_profile_def(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fd->get_defaults());
    check_light_profile(
       transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_light_profile_call(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_call> fc( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fc->get_arguments());
    check_light_profile(
       transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_bsdf_measurement(
    DB::Transaction* transaction,
    const MDL::IExpression_list* expressions,
    const char* expr_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    mi::base::Handle<const MDL::IExpression> expr( expressions->get_expression( expr_name));
    MI_CHECK( expr);
    mi::base::Handle<const MDL::IExpression_constant> constant(
        expr->get_interface<MDL::IExpression_constant>());
    mi::base::Handle<const MDL::IValue_resource> resource(
        constant->get_value<MDL::IValue_resource>());
    DB::Tag resource_tag = resource->get_value();

    bool tag_available = mode != MDL::NOT_RESOLVED;
    MI_CHECK_EQUAL( !resource_tag, !tag_available || !success);

    if( !file_path)
        MI_CHECK( resource->get_file_path( transaction).empty());
    else
        MI_CHECK_EQUAL( resource->get_file_path( transaction), file_path);

    if( !resource_tag)
        return;

    DB::Access<BSDFM::Bsdf_measurement> bsdf_measurement( resource_tag, transaction);
    MI_CHECK( bsdf_measurement->get_original_filename().empty());
    MI_CHECK_EQUAL( bsdf_measurement->is_loaded(), mode == MDL::DEFAULT);
}

void check_bsdf_measurement_def(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fd->get_defaults());
    check_bsdf_measurement(
       transaction, arguments.get(), arg_name, success, mode, file_path);
}

void check_bsdf_measurement_call(
    DB::Transaction* transaction,
    const char* db_element_name,
    const char* arg_name,
    bool success,
    MDL::Resource_mode mode,
    const char* file_path)
{
    DB::Tag tag = transaction->name_to_tag( db_element_name);
    DB::Access<MDL::Mdl_function_call> fc( tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> arguments( fc->get_arguments());
    check_bsdf_measurement(
       transaction, arguments.get(), arg_name, success, mode, file_path);
}

void test_resources( DB::Transaction* transaction)
{
    // invalid resources
    check_texture_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_texture_invalid(texture_2d)",
        "t", false, MDL::DEFAULT, nullptr);
    check_light_profile_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_light_profile_invalid(light_profile)",
        "l", false, MDL::DEFAULT, nullptr);
    check_bsdf_measurement_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_bsdf_measurement_invalid(bsdf_measurement)",
        "b", false, MDL::DEFAULT, nullptr);

    // resolver failures
    check_texture_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_texture_failure(texture_2d)",
        "t", false, MDL::DEFAULT, nullptr);
    check_light_profile_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_light_profile_failure(light_profile)",
        "l", false, MDL::DEFAULT, nullptr);
    check_bsdf_measurement_def( transaction,
        "mdl::mdl_elements::test_resolver_failures::fd_bsdf_measurement_failure(bsdf_measurement)",
        "b", false, MDL::DEFAULT, nullptr);

    // resolver succeeds
    check_texture_def( transaction, // weak-relative file path
        "mdl::mdl_elements::test_resolver_success::fd_texture(texture_2d)",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test.png");
    check_texture_call( transaction,
        "mdl::mdl_elements::test_resolver_success::fc_texture",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test.png");

    check_texture_def( transaction, // weak-relative file path, udim image sequence
        "mdl::mdl_elements::test_resolver_success::fd_texture_udim(texture_2d)",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test<UDIM>.png");
    check_texture_call( transaction,
        "mdl::mdl_elements::test_resolver_success::fc_texture_udim",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test<UDIM>.png");

    check_texture_def( transaction, // strict-relative file path, gamma_srgb
        "mdl::mdl_elements::test_resolver_success::fd_texture_gamma_srgb(texture_2d)",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test.png");

    check_texture_def( transaction, // strict-relative file path, gamma_linear
        "mdl::mdl_elements::test_resolver_success::fd_texture_gamma_linear(texture_2d)",
        "t", true, MDL::DEFAULT, "/mdl_elements/resources/test.png");

    check_texture_def( transaction, // strict-relative file path, body
        "mdl::mdl_elements::test_resolver_success::fd_texture_body()",
        {0, 0}, true, MDL::DEFAULT, "/mdl_elements/resources/test.png");

    check_light_profile_def( transaction, // strict-relative file path
        "mdl::mdl_elements::test_resolver_success::fd_light_profile(light_profile)",
        "l", true, MDL::DEFAULT, "/mdl_elements/resources/test.ies");
    check_light_profile_call( transaction,
        "mdl::mdl_elements::test_resolver_success::fc_light_profile",
        "l", true, MDL::DEFAULT, "/mdl_elements/resources/test.ies");

    check_bsdf_measurement_def( transaction, // absolute path
        "mdl::mdl_elements::test_resolver_success::fd_bsdf_measurement(bsdf_measurement)",
        "b", true, MDL::DEFAULT, "/mdl_elements/resources/test.mbsdf");
    check_bsdf_measurement_call( transaction,
        "mdl::mdl_elements::test_resolver_success::fc_bsdf_measurement",
        "b", true, MDL::DEFAULT, "/mdl_elements/resources/test.mbsdf");

    check_texture_array_def( transaction,
        "mdl::mdl_elements::test_misc::fd_texture_array(texture_2d[2])",
        "t",
        {"/mdl_elements/resources/test.png", "/mdl_elements/resources/test1001.png"});
}

// *************************************************************************************************

void test_value_factory_color_space( DB::Transaction* transaction)
{
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());

    MI_CHECK( !vf->create_color_space( nullptr, nullptr));
    MI_CHECK( !vf->create_color_space( transaction, nullptr));
    MI_CHECK( !vf->create_color_space( transaction, ""));
    MI_CHECK( !vf->create_color_space( transaction, ":"));
    MI_CHECK( !vf->create_color_space( transaction, "::"));
    MI_CHECK( !vf->create_color_space( transaction, "color_space::cs_g22_rec709"));
    MI_CHECK( !vf->create_color_space( transaction, "::not_loaded::cs_test"));
    MI_CHECK( !vf->create_color_space( transaction, "::color_space::not_a_constant"));

    mi::base::Handle<MDL::IValue_struct> named(
        vf->create_color_space( transaction, "::color_space::cs_g22_rec709"));
    MI_CHECK( named);
    mi::base::Handle<const MDL::IType_struct> type( named->get_type());
    MI_CHECK_EQUAL( type->get_predefined_id(), MDL::IType_struct::SID_COLOR_SPACE);
    MI_CHECK_EQUAL_CSTR( named->get_origin_identifier(), "::color_space::cs_g22_rec709");
    TEXTURE::Color_space named_pod = MDL::convert_color_space( named.get()).value();

    mi::base::Handle<MDL::IValue_struct> anonymous( vf->create_color_space(
        /*transaction*/ nullptr,
        { 0.11f, 0.12f },
        { 0.21f, 0.22f },
        { 0.31f, 0.32f },
        { 0.41f, 0.42f },
        1.9f,
        0.01f,
        { 0.41f, 0.42f }));
    MI_CHECK( anonymous);
    MI_CHECK( !anonymous->get_origin_identifier());
    TEXTURE::Color_space anonymous_pod = MDL::convert_color_space( anonymous.get()).value();
    MI_CHECK_EQUAL( anonymous_pod.red_primary.y, 0.12f);
    MI_CHECK_EQUAL( anonymous_pod.green_primary.x, 0.21f);
    MI_CHECK_EQUAL( anonymous_pod.blue_primary.y, 0.32f);
    MI_CHECK_EQUAL( anonymous_pod.white_point.x, 0.41f);
    MI_CHECK_EQUAL( anonymous_pod.gamma, 1.9f);
    MI_CHECK_EQUAL( anonymous_pod.linear_bias, 0.01f);
    MI_CHECK_EQUAL( anonymous_pod.adaptation_white_point.x, 0.41f);
    MI_CHECK_EQUAL( anonymous_pod.adaptation_white_point.y, 0.42f);

    mi::base::Handle<MDL::IValue_vector> supplied_white(
        anonymous->get_field<MDL::IValue_vector>( "adaptation_white_point"));
    MI_CHECK( supplied_white);
    mi::base::Handle<MDL::IValue_float> supplied_x(
        supplied_white->get_value<MDL::IValue_float>( 0));
    MI_CHECK_EQUAL( supplied_x->get_value(), 0.41f);

    const mi::Float32_2_struct normalization = IMAGE::COLOR_SPACE_WHITE_POINT_E;
    const mi::Float32_2_struct adaptation = IMAGE::COLOR_SPACE_WHITE_POINT_D65;
    mi::base::Handle<MDL::IValue_struct> xyz( vf->create_color_space(
        transaction,
        IMAGE::COLOR_SPACE_RED_PRIMARY_CIEXYZ,
        IMAGE::COLOR_SPACE_GREEN_PRIMARY_CIEXYZ,
        IMAGE::COLOR_SPACE_BLUE_PRIMARY_CIEXYZ,
        normalization, 1.0f, 0.0f, adaptation,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65));
    MI_CHECK( xyz);
    mi::base::Handle<mi::neuraylib::IColor_space> xyz_interface(
        vf->convert_color_space( xyz.get()));
    MI_CHECK( xyz_interface);
    MI_CHECK_EQUAL( xyz_interface->get_white_point().x, normalization.x);
    MI_CHECK_EQUAL( xyz_interface->get_adaptation_white_point().x, adaptation.x);
    MI_CHECK_EQUAL( xyz_interface->get_adaptation_white_point().y, adaptation.y);
    mi::base::Handle<MDL::IValue_struct> xyz_roundtrip(
        vf->convert_color_space( transaction, xyz_interface.get()));
    MI_CHECK( xyz_roundtrip);
    MI_CHECK_EQUAL( vf->compare( xyz.get(), xyz_roundtrip.get()), 0);
    MI_CHECK( !vf->create_color_space(
        transaction,
        IMAGE::COLOR_SPACE_RED_PRIMARY_CIEXYZ,
        IMAGE::COLOR_SPACE_GREEN_PRIMARY_CIEXYZ,
        IMAGE::COLOR_SPACE_BLUE_PRIMARY_CIEXYZ,
        normalization, 1.0f, 0.0f, normalization,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65));

    MI_CHECK( !vf->create_color_space(
        transaction,
        { 0.11f, 0.12f },
        { 0.21f, 0.22f },
        { 0.31f, 0.32f },
        { 0.41f, 0.42f },
        1.9f,
        0.01f,
        { 0.41f, 0.42f },
        ""));

    mi::base::Handle<MDL::IValue_struct> matching( vf->create_color_space(
        transaction,
        named_pod.red_primary,
        named_pod.green_primary,
        named_pod.blue_primary,
        named_pod.white_point,
        named_pod.gamma,
        named_pod.linear_bias,
        named_pod.adaptation_white_point,
        named_pod.origin_identifier.c_str()));
    MI_CHECK( matching);
    MI_CHECK_EQUAL( vf->compare( named.get(), matching.get()), 0);
    MI_CHECK_EQUAL_CSTR( matching->get_origin_identifier(), "::color_space::cs_g22_rec709");

    MI_CHECK( !vf->create_color_space(
        transaction,
        named_pod.red_primary,
        named_pod.green_primary,
        named_pod.blue_primary,
        named_pod.white_point,
        named_pod.gamma + 0.1f,
        named_pod.linear_bias,
        named_pod.adaptation_white_point,
        named_pod.origin_identifier.c_str()));
}

void test_color_space_constant_origins( DB::Transaction* transaction)
{
    DB::Tag module_tag = transaction->name_to_tag( "mdl::color_space");
    DB::Access<MDL::Mdl_module> module( module_tag, transaction);
    MI_CHECK( module);

    mi::base::Handle<const MDL::IValue_list> constants( module->get_constants());
    MI_CHECK( constants);
    MI_CHECK( constants->get_size() >= 17);

    for( mi::Size i = 0, n = constants->get_size(); i < n; ++i) {
        mi::base::Handle<const MDL::IValue_struct> color_space(
            constants->get_value<MDL::IValue_struct>( i));
        MI_CHECK( color_space);
        MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), constants->get_name( i));

        // Check that the MDL constants are in sync with the definitions in the IMAGE module.
        std::optional<TEXTURE::Color_space> pod = MDL::convert_color_space( color_space.get());
        MI_CHECK( pod.has_value());

        mi::base::Handle<mi::neuraylib::IColor_space> expected(
            IMAGE::create_color_space( constants->get_name( i)));
        MI_CHECK( expected);

        MI_CHECK_EQUAL( pod->red_primary.x,   expected->get_red_primary().x);
        MI_CHECK_EQUAL( pod->red_primary.y,   expected->get_red_primary().y);
        MI_CHECK_EQUAL( pod->green_primary.x, expected->get_green_primary().x);
        MI_CHECK_EQUAL( pod->green_primary.y, expected->get_green_primary().y);
        MI_CHECK_EQUAL( pod->blue_primary.x,  expected->get_blue_primary().x);
        MI_CHECK_EQUAL( pod->blue_primary.y,  expected->get_blue_primary().y);
        MI_CHECK_EQUAL( pod->white_point.x,   expected->get_white_point().x);
        MI_CHECK_EQUAL( pod->white_point.y,   expected->get_white_point().y);
        MI_CHECK_EQUAL( pod->gamma,            expected->get_gamma());
        MI_CHECK_EQUAL( pod->linear_bias,      expected->get_linear_bias());
        MI_CHECK_EQUAL( pod->adaptation_white_point.x, expected->get_adaptation_white_point().x);
        MI_CHECK_EQUAL( pod->adaptation_white_point.y, expected->get_adaptation_white_point().y);
        MI_CHECK_EQUAL_CSTR( pod->origin_identifier.c_str(), expected->get_origin_identifier());
    }
}

void test_symbol_importer_origin_identifier()
{
    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<mi::mdl::IModule> module(
        mdl->create_module( nullptr, "::origin_import_test", mi::mdl::IMDL::MDL_VERSION_1_12));
    MI_CHECK( module);

    mi::mdl::IType_factory* tf = module->get_type_factory();
    mi::mdl::IValue_factory* vf = module->get_value_factory();
    const mi::mdl::ISymbol* type_symbol =
        tf->get_symbol_table()->create_symbol( "::type_module::Struct");
    const mi::mdl::IType_struct* struct_type = tf->create_struct(
        /*is_declarative*/ false,
        type_symbol,
        /*category*/ nullptr,
        /*fields*/ nullptr,
        /*n_fields*/ 0);
    const mi::mdl::IValue_struct* value = vf->create_struct(
        struct_type,
        /*values*/ nullptr,
        /*size*/ 0,
        "::mdl_elements::test_misc::some_constant");

    const auto* array_type = mi::mdl::as<mi::mdl::IType_array>( tf->create_array( struct_type, 1));
    const mi::mdl::IValue* elements[] = { value };
    const mi::mdl::IValue_array* array = vf->create_array( array_type, elements, 1);
    mi::mdl::IExpression_literal* literal
        = module->get_expression_factory()->create_literal( array);

    MDL::Symbol_importer importer( module.get());
    importer.collect_imports( literal);
    importer.add_imports();

    bool found_origin_import = false;
    for( mi::Size i = 0, n = module->get_declaration_count(); i < n; ++i) {
        const auto* import = mi::mdl::as<mi::mdl::IDeclaration_import>(
            module->get_declaration( i));
        if( !import)
            continue;
        for( int j = 0, m = import->get_name_count(); j < m; ++j) {
            const mi::mdl::IQualified_name* name = import->get_name( j);
            if( !name || !name->is_absolute() || name->get_component_count() != 3)
                continue;
            if( strcmp( name->get_component( 0)->get_symbol()->get_name(), "mdl_elements") != 0)
                continue;
            if( strcmp( name->get_component( 1)->get_symbol()->get_name(), "test_misc") != 0)
                continue;
            if( strcmp( name->get_component( 2)->get_symbol()->get_name(), "some_constant") != 0)
                continue;
            found_origin_import = true;
        }
    }
    MI_CHECK( found_origin_import);
}

const mi::mdl::IValue_struct* get_core_color_space(
    const mi::mdl::IModule* module, const char* name)
{
    for( mi::Size i = 0, n = module->get_exported_definition_count(); i < n; ++i) {
        const mi::mdl::IDefinition* definition = module->get_exported_definition( i);
        if( !definition || definition->get_kind() != mi::mdl::IDefinition::DK_CONSTANT)
            continue;
        const mi::mdl::ISymbol* symbol = definition->get_symbol();
        if( symbol && strcmp( symbol->get_name(), name) == 0)
            return mi::mdl::as<mi::mdl::IValue_struct>( definition->get_constant_value());
    }
    return nullptr;
}

class Test_color_space final
  : public mi::base::Interface_implement<mi::neuraylib::IColor_space>
{
public:
    mi::Float32_2_struct get_red_primary() const final { return m_red; }
    void set_red_primary( const mi::Float32_2_struct& value) final { m_red = value; }
    mi::Float32_2_struct get_green_primary() const final { return m_green; }
    void set_green_primary( const mi::Float32_2_struct& value) final { m_green = value; }
    mi::Float32_2_struct get_blue_primary() const final { return m_blue; }
    void set_blue_primary( const mi::Float32_2_struct& value) final { m_blue = value; }
    mi::Float32_2_struct get_white_point() const final { return m_white; }
    void set_white_point( const mi::Float32_2_struct& value) final { m_white = value; }
    mi::Float32 get_gamma() const final { return m_gamma; }
    void set_gamma( mi::Float32 value) final { m_gamma = value; }
    mi::Float32 get_linear_bias() const final { return m_linear_bias; }
    void set_linear_bias( mi::Float32 value) final { m_linear_bias = value; }
    mi::Float32_2_struct get_adaptation_white_point() const final
    { return m_adaptation_white; }
    void set_adaptation_white_point( const mi::Float32_2_struct& value) final
    { m_adaptation_white = value; }
    const char* get_origin_identifier() const final
    { return m_has_origin ? m_origin.c_str() : nullptr; }
    void set_origin_identifier( const char* value) final
    {
        m_has_origin = value != nullptr;
        m_origin = value ? value : "";
    }

private:
    mi::Float32_2_struct m_red{ 0.1f, 0.2f };
    mi::Float32_2_struct m_green{ 0.3f, 0.4f };
    mi::Float32_2_struct m_blue{ 0.5f, 0.6f };
    mi::Float32_2_struct m_white{ 0.7f, 0.8f };
    mi::Float32_2_struct m_adaptation_white{ 0.7f, 0.8f };
    mi::Float32 m_gamma = 1.8f;
    mi::Float32 m_linear_bias = 0.09f;
    bool m_has_origin = true;
    std::string m_origin = "::color_space::test";
};

mi::base::Handle<MDL::IValue_texture> convert_core_texture(
    DB::Transaction* transaction,
    MDL::IExpression_factory* expression_factory,
    const mi::mdl::IValue_texture* texture,
    MDL::Resource_mode mode)
{
    MDL::Mdl_dag_converter converter(
        expression_factory,
        transaction,
        /*tagger*/ nullptr,
        /*code_dag*/ nullptr,
        /*immutable_callees*/ true,
        /*create_direct_calls*/ false,
        /*module_mdl_name*/ nullptr,
        /*prototype_tag*/ {},
        mode,
        /*user_modules_seen*/ nullptr);
    mi::base::Handle<MDL::IValue> value(
        converter.core_value_to_int_value( /*type_int*/ nullptr, texture));
    return mi::base::Handle<MDL::IValue_texture>(
        value ? value->get_interface<MDL::IValue_texture>() : nullptr);
}

void check_color_space_origin(
    const MDL::IValue_texture* texture, const char* expected_origin_identifier)
{
    mi::base::Handle<const MDL::IValue_struct> color_space( texture->get_color_space());
    MI_CHECK( color_space);
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), expected_origin_identifier);
}

void check_color_space_origin(
    const mi::mdl::IValue_texture* texture, const char* expected_origin_identifier)
{
    const mi::mdl::IValue_struct* color_space = texture->get_color_space();
    MI_CHECK( color_space);
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), expected_origin_identifier);
}

void test_color_space_interface_conversion( DB::Transaction* transaction)
{
    mi::base::Handle<MDL::IValue_factory> value_factory( MDL::get_value_factory());
    MI_CHECK( !value_factory->convert_color_space(
        nullptr, static_cast<const mi::neuraylib::IColor_space*>( nullptr)));
    MI_CHECK( !value_factory->convert_color_space(
        static_cast<const MDL::IValue_struct*>( nullptr)));

    MI_CHECK( !TEXTURE::Color_space::create_from_interface( nullptr));
    MI_CHECK( !MDL::convert_color_space(
        static_cast<const MDL::IValue_struct*>( nullptr)));
    MI_CHECK( MDL::convert_color_space(
        mi::mdl::Resource_texture_color_space{}).is_data());

    mi::base::Handle<mi::neuraylib::IColor_space> external( new Test_color_space);
    MI_CHECK( !value_factory->convert_color_space( transaction, external.get()));
    external->set_origin_identifier( "");
    MI_CHECK( !value_factory->convert_color_space( transaction, external.get()));
    external->set_origin_identifier( nullptr);
    external->set_adaptation_white_point( { 0.3457f, 0.3585f });
    mi::base::Handle<MDL::IValue_struct> internal_value(
        value_factory->convert_color_space( /*transaction*/ nullptr, external.get()));
    MI_CHECK( internal_value);
    mi::base::Handle<mi::neuraylib::IColor_space> external_roundtrip(
        value_factory->convert_color_space( internal_value.get()));
    MI_CHECK( external_roundtrip);
    MI_CHECK_EQUAL( external_roundtrip->get_red_primary().x, 0.1f);
    MI_CHECK_EQUAL( external_roundtrip->get_green_primary().y, 0.4f);
    MI_CHECK_EQUAL( external_roundtrip->get_blue_primary().x, 0.5f);
    MI_CHECK_EQUAL( external_roundtrip->get_white_point().y, 0.8f);
    MI_CHECK_EQUAL( external_roundtrip->get_gamma(), 1.8f);
    MI_CHECK_EQUAL( external_roundtrip->get_linear_bias(), 0.09f);
    MI_CHECK_EQUAL( external_roundtrip->get_adaptation_white_point().x, 0.3457f);
    MI_CHECK_EQUAL( external_roundtrip->get_adaptation_white_point().y, 0.3585f);
    TEXTURE::Color_space pod = MDL::convert_color_space( internal_value.get()).value();
    auto snapshot = MDL::convert_color_space_for_lookup(
        mi::mdl::Resource_tag_tuple::RK_TEXTURE, pod);
    MI_CHECK( MDL::convert_color_space( snapshot) == pod);
    MI_CHECK( !external_roundtrip->get_origin_identifier());
    external->set_origin_identifier( "::color_space::test");

    mi::base::Handle<MDL::IType_factory> type_factory( value_factory->get_type_factory());
    mi::base::Handle<const MDL::IType_struct> material_type(
        type_factory->get_predefined_struct( MDL::IType_struct::SID_MATERIAL));
    MI_CHECK( material_type);
    mi::base::Handle<MDL::IValue_struct> material(
        value_factory->create_struct( material_type.get()));
    MI_CHECK( material);
    MI_CHECK( !MDL::convert_color_space( material.get()));
    MI_CHECK( !value_factory->convert_color_space( material.get()));
    MI_CHECK_EQUAL( value_factory->project_to_gamma( material.get()), 0.0f);

    TEXTURE::Color_space internal
        = TEXTURE::Color_space::create_from_interface( external.get()).value();
    MI_CHECK_EQUAL_CSTR(
        internal.origin_identifier.c_str(), "::color_space::test");

    mi::base::Handle<mi::neuraylib::IColor_space> external2( internal.create_interface());
    MI_CHECK( external2);
    MI_CHECK( TEXTURE::Color_space::create_from_interface( external2.get()).value() == internal);
    MI_CHECK_EQUAL_CSTR(
        external2->get_origin_identifier(), "::color_space::test");

    mi::base::Handle<MDL::IValue_struct> named_value(
        value_factory->create_color_space( transaction, "::color_space::cs_srgb_rec709"));
    MI_CHECK( named_value);
    mi::base::Handle<mi::neuraylib::IColor_space> named_interface(
        value_factory->convert_color_space( named_value.get()));
    MI_CHECK( named_interface);
    mi::base::Handle<MDL::IValue_struct> named_roundtrip(
        value_factory->convert_color_space( transaction, named_interface.get()));
    MI_CHECK_EQUAL( value_factory->compare( named_value.get(), named_roundtrip.get()), 0);
    named_interface->set_gamma( 1.9f);
    MI_CHECK( !value_factory->convert_color_space( transaction, named_interface.get()));
}

void test_texture_color_space_conversion(
    DB::Transaction* transaction, MDL::IExpression_factory* expression_factory)
{

    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<const mi::mdl::IModule> color_space_module(
        mdl->load_module( nullptr, "::color_space", nullptr));
    MI_CHECK( color_space_module);

    mi::mdl::IValue_factory* core_vf = color_space_module->get_value_factory();
    mi::mdl::IType_factory* core_tf = core_vf->get_type_factory();
    const mi::mdl::IType_texture* core_texture_type(
        core_tf->create_texture( mi::mdl::IType_texture::TS_2D));
    const mi::mdl::IValue_struct* named_color_space(
        get_core_color_space( color_space_module.get(), "cs_srgb_rec709"));
    MI_CHECK( named_color_space);

    // for resource modes DEFAULT and NOT_LOADED the information on the texture has priority
    auto* db_texture = new TEXTURE::Texture;
    db_texture->set_color_space( TEXTURE::Color_space::create_g22_rec709());
    DB::Tag texture_tag = transaction->store(
        db_texture, "texture_color_space_conversion");
    const mi::mdl::IValue_texture* tagged_core_texture = core_vf->create_texture(
        core_texture_type,
        "/test.png",
        named_color_space,
        /*selector*/ "",
        texture_tag.get_uint(),
        /*tag_version*/ 0);

    for( MDL::Resource_mode mode: { MDL::DEFAULT, MDL::NOT_LOADED }) {
        mi::base::Handle<MDL::IValue_texture> texture(
            convert_core_texture( transaction, expression_factory, tagged_core_texture, mode));
        MI_CHECK( texture);
        check_color_space_origin(
            texture.get(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);
        MI_CHECK_EQUAL( get_min_required_mdl_version(
            transaction, static_cast<const MDL::IValue*>( texture.get())),
            mi::neuraylib::MDL_VERSION_1_12);
    }

    // for resource mode NOT_RESOLVED the information on the value has priority
    const mi::mdl::IValue_texture* unresolved_core_texture = core_vf->create_texture(
        core_texture_type,
        "/test.png",
        named_color_space,
        /*selector*/ "",
        /*tag_value*/ 0,
        /*tag_version*/ 0);
    mi::base::Handle<MDL::IValue_texture> unresolved_texture(
        convert_core_texture(
            transaction, expression_factory, unresolved_core_texture, MDL::NOT_RESOLVED));
    MI_CHECK( unresolved_texture);
    check_color_space_origin( unresolved_texture.get(), "::color_space::cs_srgb_rec709");

    // check conversion to Core IValue_texture
    const auto* roundtrip = mi::mdl::as<mi::mdl::IValue_texture>(
        MDL::int_value_to_core_value(
            transaction, core_vf, core_texture_type, unresolved_texture.get()));
    MI_CHECK( roundtrip);
    check_color_space_origin( roundtrip, "::color_space::cs_srgb_rec709");

    // sRGB can still be represented by gamma_srgb before MDL 1.12.
    db_texture->set_color_space( TEXTURE::Color_space::create_srgb_rec709());
    for( MDL::Resource_mode mode: { MDL::DEFAULT, MDL::NOT_LOADED }) {
        mi::base::Handle<MDL::IValue_texture> texture(
            convert_core_texture( transaction, expression_factory, tagged_core_texture, mode));
        MI_CHECK( texture);
        check_color_space_origin(
            texture.get(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709);
        MI_CHECK_EQUAL( get_min_required_mdl_version(
            transaction, static_cast<const MDL::IValue*>( texture.get())),
            mi::neuraylib::MDL_VERSION_1_0);
    }

    // check that TS_BSDF_DATA textures preserve their Core color space
    const mi::mdl::IValue_texture* core_bsdf_data = core_vf->create_bsdf_data_texture(
        mi::mdl::IValue_texture::BDK_GGX_SMITH_MULTISCATTER,
        /*tag_value*/ 0,
        /*tag_version*/ 0);
    mi::base::Handle<MDL::IValue_texture> bsdf_data(
        convert_core_texture( transaction, expression_factory, core_bsdf_data, MDL::NOT_RESOLVED));
    MI_CHECK( bsdf_data);
    check_color_space_origin(
        bsdf_data.get(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
}

struct Color_space_test_values
{
    mi::mdl::IValue_factory* value_factory;
    mi::mdl::IType_factory* type_factory;
    const mi::mdl::IValue_struct* g18;
    const mi::mdl::IValue_struct* g22;
    const mi::mdl::IValue_struct* srgb_rec709;
    const mi::mdl::IValue_struct* g18_other_origin;
    const mi::mdl::IValue_struct* g18_without_origin;
    TEXTURE::Color_space g18_pod;
    TEXTURE::Color_space g22_pod;
    TEXTURE::Color_space srgb_rec709_pod;
    TEXTURE::Color_space g18_other_origin_pod;
    TEXTURE::Color_space g18_without_origin_pod;
};

Color_space_test_values create_color_space_test_values( const mi::mdl::IModule* color_space_module)
{
    Color_space_test_values result;
    result.value_factory = color_space_module->get_value_factory();
    result.type_factory = result.value_factory->get_type_factory();

    result.g18 = get_core_color_space( color_space_module, "cs_g18_rec709");
    result.g22 = get_core_color_space( color_space_module, "cs_g22_rec709");
    result.srgb_rec709 = get_core_color_space( color_space_module, "cs_srgb_rec709");
    MI_CHECK( result.g18);
    MI_CHECK( result.g22);
    MI_CHECK( result.srgb_rec709);

    mi::Size n = result.g18->get_component_count();
    std::vector<const mi::mdl::IValue*> components( n);
    for( mi::Size i = 0; i < n; ++i)
        components[i] = result.g18->get_value( static_cast<mi::Uint32>( i));
    result.g18_other_origin = result.value_factory->create_struct(
        result.g18->get_type(), components.data(), n, "::color_space::cs_other");
    result.g18_without_origin = result.value_factory->create_struct(
        result.g18->get_type(), components.data(), n, nullptr);

    result.g18_pod = MDL::convert_color_space( result.g18).value();
    result.g22_pod = MDL::convert_color_space( result.g22).value();
    result.srgb_rec709_pod = MDL::convert_color_space( result.srgb_rec709).value();
    result.g18_other_origin_pod = MDL::convert_color_space( result.g18_other_origin).value();
    result.g18_without_origin_pod = MDL::convert_color_space(
        result.g18_without_origin).value();
    return result;
}

mi::base::Handle<const mi::mdl::IModule> load_core_color_space_module()
{
    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    return mi::base::Handle<const mi::mdl::IModule>(
        mdl->load_module( nullptr, "::color_space", nullptr));
}

void test_color_space_hash_identity()
{
    mi::base::Handle<const mi::mdl::IModule> color_space_module( load_core_color_space_module());
    MI_CHECK( color_space_module);
    Color_space_test_values values = create_color_space_test_values( color_space_module.get());

    MI_CHECK( values.g18_pod.hash() != values.g22_pod.hash());
    MI_CHECK(
        MDL::get_hash( "/test.png", values.g18_pod, {}, {})
        != MDL::get_hash( "/test.png", values.g22_pod, {}, {}));
    MI_CHECK(
        MDL::get_hash( nullptr, values.g18_pod, {}, {})
        != MDL::get_hash( nullptr, values.g22_pod, {}, {}));

    MI_CHECK( values.g18_pod == values.g18_other_origin_pod);
    MI_CHECK_EQUAL( values.g18_pod.hash(), values.g18_other_origin_pod.hash());
    MI_CHECK( values.g18 == values.g18_other_origin);
    MI_CHECK( values.g18 == values.g18_without_origin);
    MI_CHECK_EQUAL_CSTR(
        values.g18_pod.origin_identifier.c_str(), "::color_space::cs_g18_rec709");
    MI_CHECK_EQUAL_CSTR(
        values.g18_without_origin_pod.origin_identifier.c_str(),
        "::color_space::cs_g18_rec709");

    MI_CHECK_EQUAL(
        values.g18_pod.get_db_name_component(), std::to_string( values.g18_pod.hash()));
    MI_CHECK_EQUAL(
        values.g22_pod.get_db_name_component(), values.g22_pod.origin_identifier);
    MI_CHECK_EQUAL(
        values.srgb_rec709_pod.get_db_name_component(),
        values.srgb_rec709_pod.origin_identifier);
}

void test_texture_color_space_db_identity( DB::Transaction* transaction)
{
    mi::base::Handle<const mi::mdl::IModule> color_space_module( load_core_color_space_module());
    MI_CHECK( color_space_module);
    Color_space_test_values values = create_color_space_test_values( color_space_module.get());

    const mi::mdl::IType_texture* texture_type(
        values.type_factory->create_texture( mi::mdl::IType_texture::TS_2D));
    const char* path = "/mdl_elements/resources/test.png";
    const mi::mdl::IValue_texture* texture_g18 = values.value_factory->create_texture(
        texture_type, path, values.g18, "", /*tag_value*/ 0, /*tag_version*/ 0);
    const mi::mdl::IValue_texture* texture_g22 = values.value_factory->create_texture(
        texture_type, path, values.g22, "", /*tag_value*/ 0, /*tag_version*/ 0);
    const mi::mdl::IValue_texture* texture_srgb_rec709 = values.value_factory->create_texture(
        texture_type, path, values.srgb_rec709, "", /*tag_value*/ 0, /*tag_version*/ 0);
    const mi::mdl::IValue_texture* texture_g18_other_origin = values.value_factory->create_texture(
        texture_type, path, values.g18_other_origin, "", /*tag_value*/ 0, /*tag_version*/ 0);
    const mi::mdl::IValue_texture* texture_g18_without_origin
        = values.value_factory->create_texture(
            texture_type, path, values.g18_without_origin, "", /*tag_value*/ 0, /*tag_version*/ 0);

    // create corresponding TEXTURE::Texture DB elements
    MDL::Execution_context context;
    DB::Tag tag_g18 = MDL::DETAIL::core_texture_to_tag(
        transaction, texture_g18, nullptr, nullptr, false, &context);
    MI_CHECK_CTX( &context);
    MI_CHECK( tag_g18);
    context.clear_messages();

    DB::Tag tag_g22 = MDL::DETAIL::core_texture_to_tag(
        transaction, texture_g22, nullptr, nullptr, false, &context);
    MI_CHECK_CTX( &context);
    MI_CHECK( tag_g22);
    context.clear_messages();

    DB::Tag tag_srgb_rec709 = MDL::DETAIL::core_texture_to_tag(
        transaction, texture_srgb_rec709, nullptr, nullptr, false, &context);
    MI_CHECK_CTX( &context);
    MI_CHECK( tag_srgb_rec709);
    context.clear_messages();

    DB::Tag tag_g18_other_origin = MDL::DETAIL::core_texture_to_tag(
        transaction, texture_g18_other_origin, nullptr, nullptr, false, &context);
    MI_CHECK_CTX( &context);
    MI_CHECK( tag_g18_other_origin);
    context.clear_messages();

    DB::Tag tag_g18_without_origin = MDL::DETAIL::core_texture_to_tag(
        transaction, texture_g18_without_origin, nullptr, nullptr, false, &context);
    MI_CHECK_CTX( &context);
    MI_CHECK( tag_g18_without_origin);

    // access the textures
    DB::Access<TEXTURE::Texture> db_texture_g18( tag_g18, transaction);
    DB::Access<TEXTURE::Texture> db_texture_g22( tag_g22, transaction);
    DB::Access<TEXTURE::Texture> db_texture_srgb_rec709( tag_srgb_rec709, transaction);
    DB::Access<TEXTURE::Texture> db_texture_g18_other_origin(
        tag_g18_other_origin, transaction);
    DB::Access<TEXTURE::Texture> db_texture_g18_without_origin(
        tag_g18_without_origin, transaction);

    // check image tags for identity
    MI_CHECK_EQUAL( db_texture_g18->get_image(), db_texture_g22->get_image());
    MI_CHECK_EQUAL( db_texture_g18->get_image(), db_texture_srgb_rec709->get_image());
    MI_CHECK_EQUAL( db_texture_g18->get_image(), db_texture_g18_other_origin->get_image());
    MI_CHECK_EQUAL( db_texture_g18->get_image(), db_texture_g18_without_origin->get_image());

    // check color spaces
    MI_CHECK( db_texture_g18->get_color_space() == values.g18_pod);
    MI_CHECK( db_texture_g22->get_color_space() == values.g22_pod);
    MI_CHECK( db_texture_srgb_rec709->get_color_space() == values.srgb_rec709_pod);
    MI_CHECK( db_texture_g18_other_origin->get_color_space() == values.g18_other_origin_pod);
    MI_CHECK( db_texture_g18_without_origin->get_color_space() == values.g18_without_origin_pod);
    MI_CHECK_EQUAL_CSTR(
        db_texture_g18->get_color_space().origin_identifier.c_str(),
        "::color_space::cs_g18_rec709");
    MI_CHECK_EQUAL_CSTR(
        db_texture_g22->get_color_space().origin_identifier.c_str(),
        "::color_space::cs_g22_rec709");
    MI_CHECK_EQUAL_CSTR(
        db_texture_g18_other_origin->get_color_space().origin_identifier.c_str(),
        "::color_space::cs_g18_rec709");
    MI_CHECK_EQUAL_CSTR(
        db_texture_g18_without_origin->get_color_space().origin_identifier.c_str(),
        "::color_space::cs_g18_rec709");

}

// *************************************************************************************************

// Compute hash for compiled material of material instance mi_tag in instance and class compilation
// mode.
void get_hash_values(
    DB::Transaction* transaction, DB::Tag mi_tag, mi::base::Uuid& hash_ic, mi::base::Uuid& hash_cc,
    MDL::Execution_context* context)
{
    DB::Access<MDL::Mdl_function_call> mi( mi_tag, transaction);
    std::unique_ptr<MDL::Mdl_compiled_material> cm_ic( mi->create_compiled_material(
        transaction, /*class_compilation*/ false, /*target_type*/ nullptr, context));
    std::unique_ptr<MDL::Mdl_compiled_material> cm_cc( mi->create_compiled_material(
        transaction, /*class_compilation*/ true, /*target_type*/ nullptr, context));
    MI_CHECK( cm_ic);
    MI_CHECK( cm_cc);
    MI_CHECK_EQUAL( 0, cm_ic->get_parameter_count());
    MI_CHECK_EQUAL( 1, cm_cc->get_parameter_count());
    hash_ic = cm_ic->get_hash();
    hash_cc = cm_cc->get_hash();
}

// Check that gamma changes of texture are taken into account for hashes (MDL file path still
// valid).
void test_resources_and_hashes_edit_gamma(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    DB::Tag mi_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::mi_textured");

    // get original hash values
    mi::base::Uuid hash_ic, hash_cc;
    get_hash_values( transaction, mi_tag, hash_ic, hash_cc, context);

    // edit texture to modify gamma
    {
        DB::Access<MDL::Mdl_function_call> mi( mi_tag, transaction);
        mi::base::Handle<const MDL::IExpression_list> arguments( mi->get_arguments());
        mi::base::Handle<const MDL::IExpression> argument( arguments->get_expression( "t"));
        mi::base::Handle<const MDL::IExpression_constant> argument_constant(
            argument->get_interface<MDL::IExpression_constant>());
        mi::base::Handle<const MDL::IValue_texture> value(
            argument_constant->get_value<MDL::IValue_texture>());
        MI_CHECK( !value->get_file_path( transaction).empty());
        DB::Tag texture_tag = value->get_value();
        MI_CHECK( texture_tag.is_valid());
        DB::Edit<TEXTURE::Texture> texture( texture_tag, transaction);
        texture->set_color_space( TEXTURE::Color_space::create_lin_rec709());
    }

    // compare hash value
    mi::base::Uuid hash_ic2, hash_cc2;
    get_hash_values( transaction, mi_tag, hash_ic2, hash_cc2, context);
    MI_CHECK( hash_ic != hash_ic2);
    MI_CHECK( hash_cc == hash_cc2);
}

// Check that clearing the MDL file path is taken into account for hashes.
void test_resources_and_hashes_clear_mdl_file_path(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    DB::Tag mi_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::mi_textured");

    // get original hash values
    mi::base::Uuid hash_ic, hash_cc;
    get_hash_values( transaction, mi_tag, hash_ic, hash_cc, context);

    // edit image to clear MDL file path
    {
        DB::Access<MDL::Mdl_function_call> mi( mi_tag, transaction);
        mi::base::Handle<const MDL::IExpression_list> arguments( mi->get_arguments());
        mi::base::Handle<const MDL::IExpression> argument( arguments->get_expression( "t"));
        mi::base::Handle<const MDL::IExpression_constant> argument_constant(
            argument->get_interface<MDL::IExpression_constant>());
        mi::base::Handle<const MDL::IValue_texture> value(
            argument_constant->get_value<MDL::IValue_texture>());
        MI_CHECK( !value->get_file_path( transaction).empty());
        DB::Tag texture_tag = value->get_value();
        MI_CHECK( texture_tag.is_valid());
        DB::Access<TEXTURE::Texture> texture( texture_tag, transaction);
        DB::Tag image_tag = texture->get_image();
        {
            DB::Edit<DBIMAGE::Image> image( image_tag, transaction);
        }
        MI_CHECK( value->get_file_path( transaction).empty());
    }

    // compare hash value
    mi::base::Uuid hash_ic2, hash_cc2;
    get_hash_values( transaction, mi_tag, hash_ic2, hash_cc2, context);
    MI_CHECK( hash_ic != hash_ic2);
    MI_CHECK( hash_cc == hash_cc2);
}

// Check that tag version changes of textures are taken into account for hashes (MDL file path not
// valid).
void test_resources_and_hashes_modify_texture(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    DB::Tag mi_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::mi_textured");

    // get original hash values
    mi::base::Uuid hash_ic, hash_cc;
    get_hash_values( transaction, mi_tag, hash_ic, hash_cc, context);

    // edit texture to change tag version
    {
        DB::Access<MDL::Mdl_function_call> mi( mi_tag, transaction);
        mi::base::Handle<const MDL::IExpression_list> arguments( mi->get_arguments());
        mi::base::Handle<const MDL::IExpression> argument( arguments->get_expression( "t"));
        mi::base::Handle<const MDL::IExpression_constant> argument_constant(
            argument->get_interface<MDL::IExpression_constant>());
        mi::base::Handle<const MDL::IValue_texture> value(
            argument_constant->get_value<MDL::IValue_texture>());
        MI_CHECK( value->get_file_path( transaction).empty());
        DB::Tag texture_tag = value->get_value();
        MI_CHECK( texture_tag.is_valid());
        DB::Edit<TEXTURE::Texture> texture( texture_tag, transaction);
    }

    // compare hash value
    mi::base::Uuid hash_ic2, hash_cc2;
    get_hash_values( transaction, mi_tag, hash_ic2, hash_cc2, context);
    MI_CHECK( hash_ic != hash_ic2);
    MI_CHECK( hash_cc == hash_cc2);
}

// Check that tag version changes of images are taken into account for hashes (MDL file path not
// valid).
void test_resources_and_hashes_modify_image(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    DB::Tag mi_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::mi_textured");

    // get original hash values
    mi::base::Uuid hash_ic, hash_cc;
    get_hash_values( transaction, mi_tag, hash_ic, hash_cc, context);

    // edit image to change tag version
    {
        DB::Access<MDL::Mdl_function_call> mi( mi_tag, transaction);
        mi::base::Handle<const MDL::IExpression_list> arguments( mi->get_arguments());
        mi::base::Handle<const MDL::IExpression> argument( arguments->get_expression( "t"));
        mi::base::Handle<const MDL::IExpression_constant> argument_constant(
            argument->get_interface<MDL::IExpression_constant>());
        mi::base::Handle<const MDL::IValue_texture> value(
            argument_constant->get_value<MDL::IValue_texture>());
        MI_CHECK( value->get_file_path( transaction).empty());
        DB::Tag texture_tag = value->get_value();
        MI_CHECK( texture_tag.is_valid());
        DB::Access<TEXTURE::Texture> texture( texture_tag, transaction);
        DB::Tag image_tag = texture->get_image();
        DB::Edit<DBIMAGE::Image> image( image_tag, transaction);
    }

    // compare hash value
    mi::base::Uuid hash_ic2, hash_cc2;
    get_hash_values( transaction, mi_tag, hash_ic2, hash_cc2, context);
    MI_CHECK( hash_ic != hash_ic2);
    MI_CHECK( hash_cc == hash_cc2);
}

// *************************************************************************************************

void test_module_names( DB::Transaction* transaction, MDL::Execution_context* context)
{
    // check forbidden module names
    mi::Sint32 result = 0;
    result = MDL::Mdl_module::create_module( transaction, "::b:ool", context);
    MI_CHECK_EQUAL( -1, result);
    result = MDL::Mdl_module::create_module( transaction, "::my::b\\sdf", context);
    MI_CHECK_EQUAL( -1, result);
}

void test_body_and_temporaries(
    DB::Transaction* transaction, MDL::IExpression_factory* ef)
{
    {
        DB::Tag md_tag = transaction->name_to_tag( "mdl::mdl_elements::test_misc::md_body(color)");
        DB::Access<MDL::Mdl_function_definition> md( md_tag, transaction);

        mi::base::Handle<const MDL::IExpression> body( md->get_body( transaction));
        MI_CHECK( body);

        mi::Size temporary_count = md->get_temporary_count( transaction);
        MI_CHECK_EQUAL( 1, temporary_count);

        mi::base::Handle<const MDL::IExpression> temporary0( md->get_temporary( transaction, 0));
        MI_CHECK( temporary0);

        mi::base::Handle<const MDL::IExpression> temporary1( md->get_temporary( transaction, 1));
        MI_CHECK( !temporary1);
    }

    {
        DB::Tag fd_tag = transaction->name_to_tag(
            "mdl::mdl_elements::test_misc::fd_body_without_control_flow_direct_call(color)");
        DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

        mi::base::Handle<const MDL::IExpression> body( fd->get_body( transaction));
        MI_CHECK( body);

        mi::base::Handle<const MDL::IExpression_direct_call> body_direct_call(
            body->get_interface<MDL::IExpression_direct_call>());
        MI_CHECK( body_direct_call);

        mi::Size temporary_count = fd->get_temporary_count( transaction);
        MI_CHECK_EQUAL( 1, temporary_count);

        mi::base::Handle<const MDL::IExpression> temporary0( fd->get_temporary( transaction, 0));
        MI_CHECK( temporary0);

        mi::base::Handle<const MDL::IExpression> temporary1( fd->get_temporary( transaction, 1));
        MI_CHECK( !temporary1);
    }

    {
        DB::Tag fd_tag = transaction->name_to_tag(
            "mdl::mdl_elements::test_misc::fd_body_without_control_flow_parameter(color)");
        DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

        mi::base::Handle<const MDL::IExpression> body( fd->get_body( transaction));
        MI_CHECK( body);

        mi::base::Handle<const MDL::IExpression_parameter> body_parameter(
           body->get_interface<MDL::IExpression_parameter>());
        MI_CHECK( body_parameter);

        mi::Size temporary_count = fd->get_temporary_count( transaction);
        MI_CHECK_EQUAL( 0, temporary_count);

        mi::base::Handle<const MDL::IExpression> temporary0( fd->get_temporary( transaction, 0));
        MI_CHECK( !temporary0);
    }

    {
        DB::Tag fd_tag = transaction->name_to_tag(
            "mdl::mdl_elements::test_misc::fd_body_without_control_flow_constant()");
        DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

        mi::base::Handle<const MDL::IExpression> body( fd->get_body( transaction));
        MI_CHECK( body);

        mi::base::Handle<const MDL::IExpression_constant> body_constant(
            body->get_interface<MDL::IExpression_constant>());
        MI_CHECK( body_constant);

        mi::Size temporary_count = fd->get_temporary_count( transaction);
        MI_CHECK_EQUAL( 0, temporary_count);

        mi::base::Handle<const MDL::IExpression> temporary0( fd->get_temporary( transaction, 0));
        MI_CHECK( !temporary0);
    }

    {
        DB::Tag fd_tag = transaction->name_to_tag(
            "mdl::mdl_elements::test_misc::fd_body_with_control_flow(color,int)");
        DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

        mi::base::Handle<const MDL::IExpression> body( fd->get_body( transaction));
        MI_CHECK( !body);

        mi::Size temporary_count = fd->get_temporary_count( transaction);
        MI_CHECK_EQUAL( 0, temporary_count);

        mi::base::Handle<const MDL::IExpression> temporary0( fd->get_temporary( transaction, 0));
        MI_CHECK( !temporary0);
    }
}

void test_resource_sharing( DB::Transaction* transaction, MDL::Execution_context* context)
{
    std::string mdle_path1
        = TEST::mi_src_path( "io/scene/mdl_elements/test_resource_sharing1.mdle");
    std::string mdle_path2
        = TEST::mi_src_path( "io/scene/mdl_elements/test_resource_sharing2.mdle");

    std::string module_name1
       = MDL::get_db_name( MDL::get_mdl_name_from_load_module_arg( mdle_path1, true));
    std::string module_name2
        = MDL::get_db_name( MDL::get_mdl_name_from_load_module_arg( mdle_path2, true));

    std::string material_name1 = module_name1 + "::main(texture_2d,light_profile,bsdf_measurement)";
    std::string material_name2 = module_name2 + "::main(texture_2d,light_profile,bsdf_measurement)";

    mi::base::Uuid invalid_hash{0,0,0,0};

     // load the MDL "mdl_elements::test_resource_sharing_texture1/2" modules
    mi::Sint32 result;
    result = MDL::Mdl_module::create_module( transaction, mdle_path1.c_str(), context);
    MI_CHECK_CTX( context);
    MI_CHECK_EQUAL( 0, result);
    context->clear_messages();
    result = MDL::Mdl_module::create_module( transaction, mdle_path2.c_str(), context);
    MI_CHECK_CTX( context);
    MI_CHECK_EQUAL( 0, result);
    context->clear_messages();

    // load defaults of material_name1/2
    DB::Tag md1_tag = transaction->name_to_tag( material_name1.c_str());
    DB::Access<MDL::Mdl_function_definition> md1( md1_tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> defaults1( md1->get_defaults());
    DB::Tag md2_tag = transaction->name_to_tag( material_name2.c_str());
    DB::Access<MDL::Mdl_function_definition> md2( md2_tag, transaction);
    mi::base::Handle<const MDL::IExpression_list> defaults2( md2->get_defaults());

    {
        // check default "t" (texture)
       mi::base::Handle<const MDL::IExpression_constant> defaults1_param0(
           defaults1->get_expression<MDL::IExpression_constant>( "t"));
       mi::base::Handle<const MDL::IValue_texture> value1(
           defaults1_param0->get_value<MDL::IValue_texture>());
       DB::Tag texture1_tag = value1->get_value();
       DB::Access<TEXTURE::Texture> texture1( texture1_tag, transaction);
       DB::Tag image1_tag = texture1->get_image();
       DB::Access<DBIMAGE::Image> image1( image1_tag, transaction);
       mi::base::Uuid impl_hash1 = image1->get_impl_hash();
       DB::Tag impl_tag1 = image1->get_impl_tag();

       mi::base::Handle<const MDL::IExpression_constant> defaults2_param0(
           defaults2->get_expression<MDL::IExpression_constant>( "t"));
       mi::base::Handle<const MDL::IValue_texture> value2(
           defaults2_param0->get_value<MDL::IValue_texture>());
       DB::Tag texture2_tag = value2->get_value();
       DB::Access<TEXTURE::Texture> texture2( texture2_tag, transaction);
       DB::Tag image2_tag = texture2->get_image();
       DB::Access<DBIMAGE::Image> image2( image2_tag, transaction);
       mi::base::Uuid impl_hash2 = image2->get_impl_hash();
       DB::Tag impl_tag2 = image2->get_impl_tag();

       MI_CHECK( impl_hash1 != invalid_hash);
       MI_CHECK( impl_hash2 != invalid_hash);
       MI_CHECK( impl_hash1 == impl_hash2);
       MI_CHECK( impl_tag1 != DB::Tag());
       MI_CHECK( impl_tag2 != DB::Tag());
       MI_CHECK( impl_tag1 == impl_tag2);
    }

    {
        // check default "l" (light profile)
       mi::base::Handle<const MDL::IExpression_constant> defaults1_param0(
           defaults1->get_expression<MDL::IExpression_constant>( "l"));
       mi::base::Handle<const MDL::IValue_light_profile> value1(
           defaults1_param0->get_value<MDL::IValue_light_profile>());
       DB::Tag light_profile1_tag = value1->get_value();
       DB::Access<LIGHTPROFILE::Lightprofile> light_profile1( light_profile1_tag, transaction);
       mi::base::Uuid impl_hash1 = light_profile1->get_impl_hash();
       DB::Tag impl_tag1 = light_profile1->get_impl_tag();

       mi::base::Handle<const MDL::IExpression_constant> defaults2_param0(
           defaults2->get_expression<MDL::IExpression_constant>( "l"));
       mi::base::Handle<const MDL::IValue_light_profile> value2(
           defaults2_param0->get_value<MDL::IValue_light_profile>());
       DB::Tag light_profile2_tag = value2->get_value();
       DB::Access<LIGHTPROFILE::Lightprofile> light_profile2( light_profile2_tag, transaction);
       mi::base::Uuid impl_hash2 = light_profile2->get_impl_hash();
       DB::Tag impl_tag2 = light_profile2->get_impl_tag();

       MI_CHECK( impl_hash1 != invalid_hash);
       MI_CHECK( impl_hash2 != invalid_hash);
       MI_CHECK( impl_hash1 == impl_hash2);
       MI_CHECK( impl_tag1 != DB::Tag());
       MI_CHECK( impl_tag2 != DB::Tag());
       MI_CHECK( impl_tag1 == impl_tag2);
    }

    {
        // check default "b" (BSDF measurement)
       mi::base::Handle<const MDL::IExpression_constant> defaults1_param0(
           defaults1->get_expression<MDL::IExpression_constant>( "b"));
       mi::base::Handle<const MDL::IValue_bsdf_measurement> value1(
           defaults1_param0->get_value<MDL::IValue_bsdf_measurement>());
       DB::Tag bsdf_measurement1_tag = value1->get_value();
       DB::Access<BSDFM::Bsdf_measurement> bsdf_measurement1( bsdf_measurement1_tag, transaction);
       mi::base::Uuid impl_hash1 = bsdf_measurement1->get_impl_hash();
       DB::Tag impl_tag1 = bsdf_measurement1->get_impl_tag();

       mi::base::Handle<const MDL::IExpression_constant> defaults2_param0(
           defaults2->get_expression<MDL::IExpression_constant>( "b"));
       mi::base::Handle<const MDL::IValue_bsdf_measurement> value2(
           defaults2_param0->get_value<MDL::IValue_bsdf_measurement>());
       DB::Tag bsdf_measurement2_tag = value2->get_value();
       DB::Access<BSDFM::Bsdf_measurement> bsdf_measurement2( bsdf_measurement2_tag, transaction);
       mi::base::Uuid impl_hash2 = bsdf_measurement2->get_impl_hash();
       DB::Tag impl_tag2 = bsdf_measurement2->get_impl_tag();

       MI_CHECK( impl_hash1 != invalid_hash);
       MI_CHECK( impl_hash2 != invalid_hash);
       MI_CHECK( impl_hash1 == impl_hash2);
       MI_CHECK( impl_tag1 != DB::Tag());
       MI_CHECK( impl_tag2 != DB::Tag());
       MI_CHECK( impl_tag1 == impl_tag2);
    }
}

void test_parsing( MDL::Execution_context* context)
{
    {
        std::vector<std::pair<std::string, bool>> valid_simple_package_or_module_name = {
            { "a",           true  },
            { "0",           true  },
            { "int",         true  },
            { "€",           true  },
            { reinterpret_cast<const char*>( u8"\u20ac"), true  }, // Euro sign
            { "",            false },
            { "/",           false },
            { "\\",          false },
            { ":",           false },
            { "\x01",        false },
            { "\x1f",        false },
            { "\x7f",        false },
            { ",",           true  },
            { "(",           true  },
            { ")",           true  },
            { "[",           true  },
            { "]",           true  }
        };

        for( const auto& s: valid_simple_package_or_module_name)
            MI_CHECK_EQUAL( MDL::is_valid_simple_package_or_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> valid_module_name = {
            { "",           false },
            { ":",          false },
            { "::",         false },
            { ":::",        false },
            { "::::",       false },
            { "::a",        true  },
            { "a",          false },
            { "::a::",      false },
            { "::a::b",     true  }
        };

        for( const auto& s: valid_module_name)
            MI_CHECK_EQUAL( MDL::is_valid_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> absolute = {
            { "",                               false },
            { ":",                              false },
            { "::",                             false },
            { "::mod",                          true  },
            { "/path/mod.mdle",                 true  },
            { "/path/mod.mdle::fd(int)",        true  },
            { "foo.mdle.bar",                   false },
            { "mdl::df",                        false },
            { "mdle::/path/mod.mdle",           true  },
            { "mdle::/path/mod.mdle::fd(int)",  true  },
            { "mdl::foo.mdle.bar",              false }
        };

        for( const auto& s: absolute)
            MI_CHECK_EQUAL( MDL::is_absolute( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> scope = {
            { "",              false },
            { ":",             false },
            { "::",            true  },
            { ":::",           true  },
            { "::p1::p2::mod", true  },
        };

        for( const auto& s: scope)
            MI_CHECK_EQUAL( MDL::starts_with_scope( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> slash = {
            { "",                      false },
            { "/",                     true  },
            { "//",                    true  },
            { "/path/to/file",         true  },
            { "relative/path/to/file", false }
        };

        for( const auto& s: slash)
            MI_CHECK_EQUAL( MDL::starts_with_slash( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> mdle = {
            { "::df",                           false },
            { "/path/mod.mdle",                 true  },
            { "/path/mod.mdle::fd(int)",        true  },
            { "foo.mdle.bar",                   false },
            { "mdl::df",                        false },
            { "mdle::/path/mod.mdle",           true  },
            { "mdle::/path/mod.mdle::fd(int)",  true  },
            { "mdl::foo.mdle.bar",              false }
        };

        for( const auto& s: mdle)
            MI_CHECK_EQUAL( MDL::is_mdle( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> deprecated = {
            { "::p1::p2::mod::fd$1.3", true  },
            { "::p1::p2::mod::fd",     false },
            { "::p1::p2::m$d::fd$1.3", true  },
            { "::p1::p2::m$d::fd",     false },
            { "fd$1.3",                true  },
            { "fd",                    false }
        };

        for( const auto& s: deprecated)
            MI_CHECK_EQUAL( MDL::is_deprecated( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> absolute_file_path = {
            { "/dir1/dir2/file.mdl",      true  },
            { "file.mdl",                 false },
            { "::mod",                    false },
            { R"(C:\dir1\dir2\file.mdl)", false }, // This is not an MDL file path!
        };

        for( const auto& s: absolute_file_path)
            MI_CHECK_EQUAL( MDL::is_absolute_mdl_file_path( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> strip_resource_owner_prefix = {
            { "::p1::p2::mod::/foo.png", "/foo.png" },
            { "::p1::p2::mod::foo.png",  "foo.png"  },
            { "::/foo.png",              "/foo.png" },
            { "::foo.png",               "foo.png"  },
            { "::p1::p2::mod::",         ""         },
            { "/foo.png",                "/foo.png" },
            { "foo.png",                 "foo.png"  },
            { "",                        ""         }
        };

        for( const auto& s: strip_resource_owner_prefix)
            MI_CHECK_EQUAL( MDL::strip_resource_owner_prefix( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> get_resource_owner_prefix = {
            { "::p1::p2::mod::/foo.png", "::p1::p2::mod" },
            { "::p1::p2::mod::foo.png",  "::p1::p2::mod" },
            { "::/foo.png",              ""              },
            { "::foo.png",               ""              },
            { "::p1::p2::mod::",         "::p1::p2::mod" },
            { "/foo.png",                ""              },
            { "foo.png",                 ""              },
            { "",                        ""              }
        };

        for( const auto& s: get_resource_owner_prefix)
            MI_CHECK_EQUAL( MDL::get_resource_owner_prefix( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> deprecated_suffix = {
            { "::p1::p2::mod::fd",      "::p1::p2::mod::fd"      },
            { "::p1::p2::mod::fd$1",    "::p1::p2::mod::fd$1"    },
            { "::p1::p2::mod::fd$1.",   "::p1::p2::mod::fd$1."   },
            { "::p1::p2::mod::fd$1.3",  "::p1::p2::mod::fd"      },
            { "::p1::p2::mod::fd$1.39", "::p1::p2::mod::fd$1.39" },
            { "::p1::p2::mod::fd$1.99", "::p1::p2::mod::fd$1.99" },
            { "::p1::p2::m$d::fd",      "::p1::p2::m$d::fd"      },
            { "::p1::p2::m$d::fd$1",    "::p1::p2::m$d::fd$1"    },
            { "::p1::p2::m$d::fd$1.",   "::p1::p2::m$d::fd$1."   },
            { "::p1::p2::m$d::fd$1.3",  "::p1::p2::m$d::fd"      },
            { "::p1::p2::m$d::fd$1.39", "::p1::p2::m$d::fd$1.39" },
            { "::p1::p2::m$d::fd$1.99", "::p1::p2::m$d::fd$1.99" },
            { "fd",                     "fd"                     },
            { "fd$1",                   "fd$1"                   },
            { "fd$1.",                  "fd$1."                  },
            { "fd$1.3",                 "fd"                     },
            { "fd$1.39",                "fd$1.39"                },
            { "fd$1.99",                "fd$1.99"                },
        };

        for( const auto& s: deprecated_suffix)
            MI_CHECK_EQUAL( MDL::strip_deprecated_suffix( s.first), s.second);
    }
    {
        using triple = std::tuple<std::string, std::string, bool>;

        std::string builtins = MDL::get_builtins_module_mdl_name();

        std::vector<triple> in_module = {
            { "::p1::p2::mod::md",                  "::p1::p2::mod", true  },
            { "::p1::p2::mod::sub::md",             "::p1::p2::mod", false },
            { "::p1::p2::mod::sub::fd(int)",        "::p1::p2::mod", false },
            { "::p1::p2::mod::fd(::p1::some_type)", "::p1::p2::mod", true  },
            { "::p1::p2::modulo(int,int)",          "::p1::p2::mod", false },
            { "::material",                         builtins,        true  },
            { "material",                           builtins,        true  },
            { "::sub::material",                    builtins,        false },
            { "sub::material",                      builtins,        false },
            { "::sub::function(int)",               builtins,        false },
            { "sub::function(int)",                 builtins,        false },
            { "::function(::p1::some_type)",        builtins,        true  },
            { "function(::p1::some_type)",          builtins,        true  },
        };

        for( const auto& s: in_module)
            MI_CHECK_EQUAL( MDL::is_in_module( std::get<0>( s), std::get<1>( s)), std::get<2>( s));
    }
    {
        using triple = std::tuple<std::string, std::string, std::string>;

        std::string builtins = MDL::get_builtins_module_mdl_name();

        std::vector<triple> remove_qualifiers = {
            { "::p1::p2::mod::md",                  "::p1::p2::mod", "md"                          },
            { "::p1::p2::mod::sub::md",             "::p1::p2::mod", "::p1::p2::mod::sub::md"      },
            { "::p1::p2::mod::sub::fd(int)",        "::p1::p2::mod", "::p1::p2::mod::sub::fd(int)" },
            { "::p1::p2::mod::fd(::p1::some_type)", "::p1::p2::mod", "fd(::p1::some_type)"         },
            { "::p1::p2::modulo(int,int)",          "::p1::p2::mod", "::p1::p2::modulo(int,int)"   },
            { "::material",                         builtins,        "material"                    },
            { "material",                           builtins,        "material"                    },
            { "::sub::material",                    builtins,        "::sub::material"             },
            { "sub::material",                      builtins,        "sub::material"               },
            { "::sub::function(int)",               builtins,        "::sub::function(int)"        },
            { "sub::function(int)",                 builtins,        "sub::function(int)"          },
            { "::function(::p1::some_type)",        builtins,        "function(::p1::some_type)"   },
            { "function(::p1::some_type)",          builtins,        "function(::p1::some_type)"   },
        };

        for( const auto& s: remove_qualifiers)
            MI_CHECK_EQUAL( MDL::remove_qualifiers_if_from_module(
                std::get<0>( s), std::get<1>( s)), std::get<2>( s));
    }
    {
        std::vector<std::pair<std::string, std::string>> db_name = {
            { "::foo",          "mdl::foo"           },
            { "foo",            "mdl::foo"           }, // deprecated
            { "::/foo.mdle",    "mdle::/foo.mdle"    },
            { "::/C:/foo.mdle", "mdle::/C:/foo.mdle" },
        };

        for( const auto& s: db_name)
            MI_CHECK_EQUAL( MDL::get_db_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> simple_module_name = {
            { "::p1::p2::mod", "mod" },
            { "::mod",         "mod" }
        };

        for( const auto& s: simple_module_name)
            MI_CHECK_EQUAL( MDL::get_mdl_simple_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::vector<std::string>>> package_component_names = {
            { "::p1::p2::mod", { "p1", "p2"} },
            { "::mod",         { } }
        };

        for( const auto& s: package_component_names)
            MI_CHECK( MDL::get_mdl_package_component_names( s.first) == s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> simple_definition_name = {
            { "::p1::p2::mod::fd",  "fd"             },
            { "::mod::fd",          "fd"             },
            { "/path/mod.mdle::fd", "fd"             },
            { "operator+",          "operator+"      },
            { "::intensity_mode",   "intensity_mode" }
        };

        for( const auto& s: simple_definition_name)
            MI_CHECK_EQUAL( MDL::get_mdl_simple_definition_name( s.first), s.second);
    }
    {
        std::string builtins = MDL::get_builtins_module_mdl_name();

        std::vector<std::pair<std::string, std::string>> module_name = {
            { "::p1::p2::mod::fd",  "::p1::p2::mod"  },
            { "::mod::fd",          "::mod"          },
            { "/path/mod.mdle::fd", "/path/mod.mdle" },
            { "operator+",          builtins         },
            { "::intensity_mode",   builtins         }
        };

        for( const auto& s: module_name)
            MI_CHECK_EQUAL( MDL::get_mdl_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> field_name = {
            { "::p1::p2::mod::struct.field",   "field" },
            { "::mod::struct.field",           "field" },
            { "/path/mod.mdle::struct.field",  "field" },
            { "::p1::p2::m.od::struct.field",  "field" },
            { "::m.od::struct.field",          "field" },
            { "/path/m.od.mdle::struct.field", "field" },
            { "struct.field",                  "field" },
        };

        for( const auto& s: field_name)
            MI_CHECK_EQUAL( MDL::get_mdl_field_name( s.first), s.second);
    }
    {
        using triple = std::tuple<std::string, std::string, std::string>;

        std::vector<triple> dot_or_bracket = {
            { "foo",        "foo", ""        },
            { "foo.bar",    "foo", "bar"     },
            { "foo[0]",     "foo", "[0]"     },
            { "foo[0].bar", "foo", "[0].bar" },
            { "[0]",        "0",   ""        },
            { "[0].bar",    "0",   "bar"     }
        };

        for( const auto& s: dot_or_bracket) {
            std::string head, tail;
            MDL::split_next_dot_or_bracket( std::get<0>( s).c_str(), head, tail);
            MI_CHECK_EQUAL( head, std::get<1>( s));
            MI_CHECK_EQUAL( tail, std::get<2>( s));
        }
    }
    {
        using triple = std::tuple<std::string, bool, std::string>;

        std::vector<triple> load_module_arg = {
            { "::p1::p2::mod",       false, "::p1::p2::mod" },
#ifndef MI_PLATFORM_WINDOWS
            { "/mod.mdle",           true,  "::/mod.mdle" },
            { "/./mod.mdle",         true,  "::/mod.mdle" },
            { "/a/../mod.mdle",      true,  "::/mod.mdle" },
#else
            { "C:\\mod.mdle",        true,  "::/C%3A/mod.mdle" },
            { "C:\\.\\mod.mdle",     true,  "::/C%3A/mod.mdle" },
            { "C:\\a\\..\\mod.mdle", true,  "::/C%3A/mod.mdle" },
#endif
        };

        for( const auto& s: load_module_arg)
            MI_CHECK_EQUAL( MDL::get_mdl_name_from_load_module_arg(
                std::get<0>( s), std::get<1>( s)), std::get<2>( s));
    }
    {
        std::vector<std::pair<std::string, bool>> mdl_or_mdle = {
            { "",        false  },
            { "x",       false  },
            { "mdl",     false  },
            { "mdl::",   true   },
            { "mdlfoo",  false  },
            { "mdle",    false  },
            { "mdle::",  true   },
            { "mdlefoo", false  },
        };

        for( const auto& s: mdl_or_mdle)
            MI_CHECK_EQUAL( MDL::starts_with_mdl_or_mdle( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> strip_mdl_or_mdle_prefix = {
            { "",                                         ""                                    },
            { "x",                                        "x"                                   },
            { "mdl",                                      "mdl"                                 },
            { "mdl::",                                    "::"                                  },
            { "mdl::mod",                                 "::mod"                               },
            { "mdl::mod::fd(::some_type)",                "::mod::fd(::some_type)"              },
            { "mdlfoo",                                   "mdlfoo"                              },
            { "mdle",                                     "mdle"                                },
            { "mdle::",                                   "::"                                  },
            { "mdle::/path/mod.mdle",                     "::/path/mod.mdle"                    },
            { "mdle::/path/mod.mdle::fd(::some_type)",    "::/path/mod.mdle::fd(::some_type)"   },
            { "mdle::C:/path/mod.mdle",                   "::C:/path/mod.mdle"                  },
            { "mdle::C:/path/mod.mdle::fd(::some_type)",  "::C:/path/mod.mdle::fd(::some_type)" },
            { "mdlefoo",                                  "mdlefoo"                             },
        };

        for( const auto& s: strip_mdl_or_mdle_prefix)
            MI_CHECK_EQUAL( MDL::strip_mdl_or_mdle_prefix( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> absolute = {
            { "",                        false },
            { "mod",                     false },
            { "mod::fd(int)",            false },
            { ":",                       false },
            { ":mod",                    false },
            { ":mod::fd(int)",           false },
            { "::",                      false },
            { "::mod",                   true  },
            { "::mod::fd(int)",          true  },
            { "/path",                   false },
            { "/path/mod.mdle",          true  },
            { "/path/mod.mdle::fd(int)", true  }
        };

        for( const auto& s: absolute)
            MI_CHECK_EQUAL( MDL::is_absolute( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> dot_mdl_suffix = {
            { "/p1/p2/mod.mdl",           "/p1/p2/mod"           },
            { "/p1/p2/mod.mdle:main.mdl", "/p1/p2/mod.mdle:main" },
            { "/p1/p2/mod.mdr:main.mdl",  "/p1/p2/mod.mdr:main"  }
        };

        for( const auto& s: dot_mdl_suffix)
            MI_CHECK_EQUAL( MDL::strip_dot_mdl_suffix( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> archive_file_path = {
            { "/p1/p2/mod.mdr",     true   },
            { "/p1/p2/mod.mdr.mdl", false  },
            { "foo",                false  }
        };

        for( const auto& s: archive_file_path)
            MI_CHECK_EQUAL( MDL::is_archive_filename( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> mdle_file_path = {
            { "/p1/p2/mod.mdle",     true   },
            { "/p1/p2/mod.mdle.mdl", false  },
            { "foo",                 false  }
        };

        for( const auto& s: mdle_file_path)
            MI_CHECK_EQUAL( MDL::is_mdle_filename( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, bool>> container_member = {
            { "/p1/p2/mod.mdr:main.mdl",       true  },
            { "/p1/p2/mod.mdle:main.mdl",      true  },
            { "/p1/p2/mod.mdl",                false },
            { R"(C:\p1\p2\mod.mdr:main.mdl)",  true  },
            { R"(C:\p1\p2\mod.mdle:main.mdl)", true  },
            { R"(C:\p1\p2\mod.mdl)",           false }
        };

        for( const auto& s: container_member)
            MI_CHECK_EQUAL( MDL::is_container_member( s.first.c_str()), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> container_filename = {
            { "/p1/p2/mod.mdr:main.mdl",       "/p1/p2/mod.mdr"       },
            { "/p1/p2/mod.mdle:main.mdl",      "/p1/p2/mod.mdle"      },
            { "/p1/p2/mod.mdl",                ""     ,               },
            { R"(C:\p1\p2\mod.mdr:main.mdl)",  R"(C:\p1\p2\mod.mdr)"  },
            { R"(C:\p1\p2\mod.mdle:main.mdl)", R"(C:\p1\p2\mod.mdle)" },
            { R"(C:\p1\p2\mod.mdl)",           ""                     }
        };

        for( const auto& s: container_filename)
            MI_CHECK_EQUAL( MDL::get_container_filename( s.first.c_str()), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> container_membername = {
            { "/p1/p2/mod.mdr:main.mdl",       "main.mdl" },
            { "/p1/p2/mod.mdle:main.mdl",      "main.mdl" },
            { "/p1/p2/mod.mdl",                ""         },
            { R"(C:\p1\p2\mod.mdr:main.mdl)",  "main.mdl" },
            { R"(C:\p1\p2\mod.mdle:main.mdl)", "main.mdl" },
            { R"(C:\p1\p2\mod.mdl)",           ""         }
        };

        for( const auto& s: container_membername)
            MI_CHECK_EQUAL( MDL::get_container_membername( s.first.c_str()), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> enc = {
            { "(",  "%28" },
            { ")",  "%29" },
            { "<",  "%3C" },
            { ">",  "%3E" },
            { ",",  "%2C" },
            { ":",  "%3A" },
            { "$",  "%24" },
            { "#",  "%23" },
            { "?",  "%3F" },
            { "@",  "%40" },
            { "%",  "%25" },
        };

        for( const auto& s: enc)
            MI_CHECK_EQUAL( MDL::encode( s.first.c_str()), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> dec1 = {
            { "%28", "("  },
            { "%29", ")"  },
            { "%3C", "<"  },
            { "%3E", ">"  },
            { "%2C", ","  },
            { "%3A", ":"  },
            { "%24", "$"  },
            { "%23", "#"  },
            { "%3F", "?"  },
            { "%40", "@"  },
            { "%25", "%"  },
            { "%",   ""   },
            { "%2",  ""   },
            { "%3c", ""   },
            { "%GG", ""   },
            { "%41", ""   },
            { ",",   ""   }
        };

        for( const auto& s: dec1)
            MI_CHECK_EQUAL( MDL::decode( s.first, /*strict*/ true, context), s.second);

        std::vector<std::pair<std::string, std::string>> dec2 = {
            { "%28", "("   },
            { "%29", ")"   },
            { "%3C", "<"   },
            { "%3E", ">"   },
            { "%2C", ","   },
            { "%3A", ":"   },
            { "%24", "$"   },
            { "%23", "#"   },
            { "%3F", "?"   },
            { "%40", "@"   },
            { "%25", "%"   }, // up to here identical to test above
            { "%",   "%"   }, // from here different from test above
            { "%2",  "%2"  },
            { "%5c", "%5c" },
            { "%GG", "%GG" },
            { "%41", "A"   },
            { ",",   ","   }
        };

        for( const auto& s: dec2)
            MI_CHECK_EQUAL( MDL::decode( s.first, /*strict*/ false, context), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> enc_module_name = {
            { "foo",            "foo"               },
            { "foo::bar",       "foo::bar"          },
            { "::foo",          "::foo"             },
            { "::foo::bar",     "::foo::bar"        },
            { "::C:/mod.mdle",  "::C%3A/mod.mdle" },
            { "::<builtins>",   "::%3Cbuiltins%3E"  },
            { "::<neuray>",     "::%3Cneuray%3E"    },
            { "::foo::bar$1.6", "::foo::bar%241.6"  } // '$' is part of the module name
        };

        for( const auto& s: enc_module_name)
            MI_CHECK_EQUAL( MDL::encode_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> dec_module_name = {
            { "foo",              "foo"            },
            { "foo::bar",         "foo::bar"       },
            { "::foo",            "::foo"          },
            { "::foo::bar",       "::foo::bar"     },
            { "::C%3A/mod.mdle",  "::C:/mod.mdle"  },
            { "::%3Cbuiltins%3E", "::<builtins>"   },
            { "::%3Cneuray%3E",   "::<neuray>"     },
            { "::<builtins>",     ""               }  // a decoded name is not valid as input
        };

        for( const auto& s: dec_module_name)
            MI_CHECK_EQUAL( MDL::decode_module_name( s.first), s.second);
    }
    {
        std::vector<std::pair<std::string, std::string>> enc_name_wo_signature = {
            { "foo",           "foo"          },
            { "foo::bar",      "foo::bar"     },
            { "::foo",         "::foo"        },
            { "::foo::bar",    "::foo::bar"   },
            { "foo$::bar$1.6", "foo%24::bar$1.6" },  // 2nd '$' indicates the start of the version suffix
        };

        for( const auto& s: enc_name_wo_signature)
            MI_CHECK_EQUAL( MDL::encode_name_without_signature( s.first), s.second);
    }
    {
        using Parameter_types = std::vector<std::string>;
        using Input           = std::pair<std::string,Parameter_types>;

        std::vector<std::pair<Input, std::string>> enc_name_plus_signature = {
            { { "::foo",     { "int" } }, "::foo(int)"                },
            { { "::foo$1.6", { "int" } }, "::foo$1.6(int)"            },
            { { "::foo(),",  { "()," } }, "::foo%28%29%2C(%28%29%2C)" }, // parameter type not really valid
        };

        for( const auto& s: enc_name_plus_signature) {
            const auto& name            = s.first.first;
            const auto& parameter_types = s.first.second;
            MI_CHECK_EQUAL( MDL::encode_name_plus_signature( name, parameter_types), s.second);
        }
    }
    {
        struct Input { std::string s; mi::Size f; mi::Sint32 u; mi::Sint32 v; };

        std::vector<std::pair<Input, std::string>> marker_to_string = {
            { { "test_<UDIM>.png",         0,  0,  0 }, "test_1001.png"     },
            { { "test_<UDIM>.png",         0, -1,  3 }, ""                  },
            { { "test_<UDIM>.png",         0,  1, 10 }, "test_1102.png"     },
            { { "test_<UVTILE0>.png",      0,  0,  0 }, "test__u0_v0.png"   },
            { { "test_<UVTILE0>.png",      0, -1,  3 }, "test__u-1_v3.png"  },
            { { "test_<UVTILE1>.png",      0,  0,  0 }, "test__u1_v1.png"   },
            { { "test_<UVTILE1>.png",      0, -1,  3 }, "test__u0_v4.png"   },
            { { "test_<>.png",             0,  0,  0 }, ""                  },
            { { "test_<#>.png",            1,  0,  0 }, "test_1.png"        },
            { { "test_<#>.png",           42,  0,  0 }, "test_42.png"       },
            { { "test_<##>.png",          42,  0,  0 }, "test_42.png"       },
            { { "test_<UDIM>_<#>.png",     1,  0,  0 }, "test_1001_1.png"   },
            { { "test_<#>_<UVTILE0>.png",  2,  3,  4 }, "test_2__u3_v4.png" },
            { { "test_<#>_<UVTILE1>.png",  5,  6,  7 }, "test_5__u7_v8.png" },
        };

        for( const auto& s: marker_to_string) {
            const Input& i = s.first;
            MI_CHECK_EQUAL( MDL::frame_uvtile_marker_to_string( i.s, i.f, i.u, i.v), s.second);
        }
    }
}

void test_module_comparator( DB::Transaction* transaction, MDL::Execution_context* context)
{
    // Check that a reasonably complex module like ::nvidia::core_definitions can be compared
    // against itself.
    context->clear_messages();
    context->set_result( 0);
    mi::Sint32 result
        = MDL::Mdl_module::create_module( transaction, "::nvidia::core_definitions", context);
    MI_CHECK_EQUAL( 0, result);

    DB::Tag tag = transaction->name_to_tag( "mdl::nvidia::core_definitions");
    DB::Access<MDL::Mdl_module> module( tag, transaction);
    mi::base::Handle<const mi::mdl::IModule> core_module( module->get_core_module());

    MI_CHECK( mi::mdl::equal( core_module.get(), core_module.get()));
}

void test_create_value_with_range_annotation(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    DB::Tag anno_tag = transaction->name_to_tag( "mdl::anno");
    MI_CHECK( anno_tag);
    DB::Access<MDL::Mdl_module> anno_mod( anno_tag, transaction);
    mi::base::Handle<const MDL::IAnnotation_definition> soft_range_int(
        anno_mod->get_annotation_definition( "::anno::soft_range(int,int)"));
    MI_CHECK( soft_range_int);
    mi::base::Handle<const MDL::IAnnotation_definition> hard_range_color(
        anno_mod->get_annotation_definition( "::anno::hard_range(color,color)"));
    MI_CHECK( hard_range_color);
    mi::base::Handle<const MDL::IAnnotation_definition> hard_range_double2(
        anno_mod->get_annotation_definition( "::anno::hard_range(double2,double2)"));
    MI_CHECK( hard_range_double2);
    mi::base::Handle<const MDL::IAnnotation_definition> hidden(
        anno_mod->get_annotation_definition( "::anno::hidden()"));
    MI_CHECK( hidden);

    // prepare hidden annotation
    mi::base::Handle<const MDL::IAnnotation> hidden_anno( hidden->create_annotation( nullptr));
    MI_CHECK( hidden_anno);

    // prepare soft_range annotation on int
    mi::base::Handle<MDL::IValue> min_int( vf->create_int( 2));
    mi::base::Handle<MDL::IValue> max_int( vf->create_int( 5));
    mi::base::Handle<MDL::IExpression_constant> min_int_expr( ef->create_constant( min_int.get()));
    mi::base::Handle<MDL::IExpression_constant> max_int_expr( ef->create_constant( max_int.get()));
    mi::base::Handle<MDL::IExpression_list> args( ef->create_expression_list( 2));
    args->add_expression( "min", min_int_expr.get());
    args->add_expression( "max", max_int_expr.get());
    mi::base::Handle<const MDL::IAnnotation> soft_anno(
         soft_range_int->create_annotation( args.get()));
    MI_CHECK( soft_anno);

    // test null pointers / wrong annotations
    mi::base::Handle<const MDL::IValue> result;
    result = vf->create( static_cast<const MDL::IAnnotation*>( nullptr));
    MI_CHECK( !result);
    result = vf->create( hidden_anno.get());
    MI_CHECK( !result);

    // test soft_range annotation on int
    result = vf->create( soft_anno.get());
    MI_CHECK( result);
    mi::base::Handle<const MDL::IValue_int> result_int( result->get_interface<MDL::IValue_int>());
    MI_CHECK_EQUAL( result_int->get_value(), 3);

    // prepare hard_range annotation on color
    mi::base::Handle<MDL::IValue> min_color( vf->create_color( 0.1f, 0.1f, 0.7f));
    mi::base::Handle<MDL::IValue> max_color( vf->create_color( 0.3f, 0.5f, 0.1f));
    mi::base::Handle<MDL::IExpression_constant> min_color_expr(
        ef->create_constant( min_color.get()));
    mi::base::Handle<MDL::IExpression_constant> max_color_expr(
        ef->create_constant( max_color.get()));
    args->set_expression( "min", min_color_expr.get());
    args->set_expression( "max", max_color_expr.get());
    mi::base::Handle<const MDL::IAnnotation> hard_anno(
        hard_range_color->create_annotation( args.get()));
    MI_CHECK( hard_anno);

    // test hard_range annotation on color
    result = vf->create( hard_anno.get());
    MI_CHECK( result);
    mi::base::Handle<const MDL::IValue_color> result_color(
        result->get_interface<MDL::IValue_color>());
    mi::base::Handle<const MDL::IValue_float> r( result_color->get_value( 0));
    MI_CHECK_EQUAL( r->get_value(), 0.2f);
    mi::base::Handle<const MDL::IValue_float> g( result_color->get_value( 1));
    MI_CHECK_EQUAL( g->get_value(), 0.3f);
    mi::base::Handle<const MDL::IValue_float> b( result_color->get_value( 2));
    MI_CHECK_EQUAL( b->get_value(), 0.4f);

    // prepare hard_range annotation on double2
    mi::base::Handle<const MDL::IType_double> type_double( tf->create_double());
    mi::base::Handle<const MDL::IType_vector> type_double2(
        tf->create_vector( type_double.get(), 2));
    mi::base::Handle<MDL::IValue_vector> min_double2( vf->create_vector( type_double2.get()));
    mi::base::Handle<MDL::IValue_vector> max_double2( vf->create_vector( type_double2.get()));
    mi::base::Handle<MDL::IValue_double> min_double2_0(
        min_double2->get_value<MDL::IValue_double>( 0));
    mi::base::Handle<MDL::IValue_double> min_double2_1(
        min_double2->get_value<MDL::IValue_double>( 1));
    mi::base::Handle<MDL::IValue_double> max_double2_0(
        max_double2->get_value<MDL::IValue_double>( 0));
    mi::base::Handle<MDL::IValue_double> max_double2_1(
        max_double2->get_value<MDL::IValue_double>( 1));
    min_double2_0->set_value( 0.0);
    min_double2_1->set_value( 42.0);
    max_double2_0->set_value( 1.0);
    max_double2_1->set_value( 43.0);
    mi::base::Handle<MDL::IExpression_constant> min_double2_expr(
        ef->create_constant( min_double2.get()));
    mi::base::Handle<MDL::IExpression_constant> max_double2_expr(
        ef->create_constant( max_double2.get()));
    args->set_expression( "min", min_double2_expr.get());
    args->set_expression( "max", max_double2_expr.get());
    mi::base::Handle<const MDL::IAnnotation> hard2_anno(
        hard_range_double2->create_annotation( args.get()));
    MI_CHECK( hard2_anno);

    // test hard_range annotation on double2
    result = vf->create( hard2_anno.get());
    MI_CHECK( result);
    mi::base::Handle<const MDL::IValue_vector> result_double2(
        result->get_interface<MDL::IValue_vector>());
    mi::base::Handle<const MDL::IValue_double> result_0(
        result_double2->get_value<MDL::IValue_double>( 0));
    mi::base::Handle<const MDL::IValue_double> result_1(
        result_double2->get_value<MDL::IValue_double>( 1));
    MI_CHECK_EQUAL( result_0->get_value(), 0.5);
    MI_CHECK_EQUAL( result_1->get_value(), 42.5);

    mi::base::Handle<const MDL::IValue_double> result_double;

    // prepare annotation blocks
    mi::base::Handle<MDL::IAnnotation_block> empty( ef->create_annotation_block( 0));
    mi::base::Handle<MDL::IAnnotation_block> none( ef->create_annotation_block( 1));
    mi::base::Handle<MDL::IAnnotation_block> soft( ef->create_annotation_block( 1));
    mi::base::Handle<MDL::IAnnotation_block> hard( ef->create_annotation_block( 1));
    mi::base::Handle<MDL::IAnnotation_block> both( ef->create_annotation_block( 2));
    mi::base::Handle<MDL::IAnnotation_block> both2( ef->create_annotation_block( 2));
    none->add_annotation( hidden_anno.get());
    soft->add_annotation( soft_anno.get());
    hard->add_annotation( hard_anno.get());
    both->add_annotation( soft_anno.get());
    both->add_annotation( hard_anno.get());
    both2->add_annotation( hard_anno.get());
    both2->add_annotation( soft_anno.get());

    // test null pointer for annotations
    result = vf->create( nullptr, nullptr);
    MI_CHECK( !result);
    result = vf->create( type_double.get(), nullptr);
    MI_CHECK( result);
    result_double = result->get_interface<MDL::IValue_double>();
    MI_CHECK( result_double);

    // test empty annotation block
    result = vf->create( nullptr, empty.get());
    MI_CHECK( !result);
    result = vf->create( type_double.get(), empty.get());
    MI_CHECK( result);
    result_double = result->get_interface<MDL::IValue_double>();
    MI_CHECK( result_double);

    // test annotation block without range annotation
    result = vf->create( nullptr, none.get());
    MI_CHECK( !result);
    result = vf->create( type_double.get(), none.get());
    MI_CHECK( result);
    result_double = result->get_interface<MDL::IValue_double>();
    MI_CHECK( result_double);

    // test annotation block with soft_range annotation
    result = vf->create( nullptr, soft.get());
    MI_CHECK( result);
    result = vf->create( type_double.get(), soft.get());
    MI_CHECK( result);
    result_int = result->get_interface<MDL::IValue_int>();
    MI_CHECK( result_int);
    MI_CHECK_EQUAL( result_int->get_value(), 3);

    // test annotation block with hard_range annotation
    result = vf->create( nullptr, hard.get());
    MI_CHECK( result);
    result = vf->create( type_double.get(), hard.get());
    MI_CHECK( result);
    result_color = result->get_interface<MDL::IValue_color>();
    MI_CHECK( result_color);
    r = result_color->get_value( 0);
    MI_CHECK_EQUAL( r->get_value(), 0.2f);
    g =result_color->get_value( 1);
    MI_CHECK_EQUAL( g->get_value(), 0.3f);
    b =result_color->get_value( 2);
    MI_CHECK_EQUAL( b->get_value(), 0.4f);

    // test annotation block with soft_range and hard_range annotation
    result = vf->create( nullptr, both.get());
    MI_CHECK( result);
    result = vf->create( type_double.get(), both.get());
    MI_CHECK( result);
    result_int = result->get_interface<MDL::IValue_int>();
    MI_CHECK( result_int);
    MI_CHECK_EQUAL( result_int->get_value(), 3);

    // test annotation block with soft_range and hard_range annotation (reverse order)
    result = vf->create( nullptr, both2.get());
    MI_CHECK( result);
    result = vf->create( type_double.get(), both2.get());
    MI_CHECK( result);
    result_int = result->get_interface<MDL::IValue_int>();
    MI_CHECK( result_int);
    MI_CHECK_EQUAL( result_int->get_value(), 3);
}

void test_factory_compare_deep_call_comparisons(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    // create expression lists with "int value = 42", "int value = 43", "bool value = true"
    mi::base::Handle<const MDL::IValue> int42( vf->create_int( 42));
    mi::base::Handle<const MDL::IValue> int43( vf->create_int( 43));
    mi::base::Handle<const MDL::IValue> booltrue( vf->create_bool( true));
    mi::base::Handle<const MDL::IExpression> expr42( ef->create_constant( int42.get()));
    mi::base::Handle<const MDL::IExpression> expr43( ef->create_constant( int43.get()));
    mi::base::Handle<const MDL::IExpression> exprtrue( ef->create_constant( booltrue.get()));
    mi::base::Handle<MDL::IExpression_list> list42( ef->create_expression_list( 1));
    mi::base::Handle<MDL::IExpression_list> list43( ef->create_expression_list( 1));
    mi::base::Handle<MDL::IExpression_list> listtrue( ef->create_expression_list( 1));
    list42->add_expression( "value", expr42.get());
    list43->add_expression( "value", expr43.get());
    listtrue->add_expression( "value", exprtrue.get());

    DB::Tag tag = transaction->name_to_tag( "mdl::int(int)");
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IType> type( fd->get_return_type());
    DB::Tag tag2 = transaction->name_to_tag( "mdl::int(bool)");
    DB::Access<MDL::Mdl_function_definition> fd2( tag2, transaction);
    mi::base::Handle<const MDL::IType> type2( fd2->get_return_type());
    MDL::Mdl_function_call* fc;

    // create calls (note that the DB elements do \em not share the arguments -- cloned on creation)
    // call1: int(int), argument 42
    // call2: int(int), argument 42
    // call3: int(int), argument 43
    // call4: int(bool), argument true
    fc = fd->create_function_call( transaction, list42.get());
    MI_CHECK( fc);
    DB::Tag tag_call1 = transaction->store( fc, "call1", 255);
    fc = fd->create_function_call( transaction, list42.get());
    MI_CHECK( fc);
    DB::Tag tag_call2 = transaction->store( fc, "call2", 255);
    fc = fd->create_function_call( transaction, list43.get());
    MI_CHECK( fc);
    DB::Tag tag_call3 = transaction->store( fc, "call3", 255);
    fc = fd2->create_function_call( transaction, listtrue.get());
    MI_CHECK( fc);
    DB::Tag tag_call4 = transaction->store( fc, "call4", 255);

    // create corresponding call expressions
    mi::base::Handle<MDL::IExpression_call> expr_call1, expr_call2, expr_call3, expr_call4;
    expr_call1 = ef->create_call( type.get(), tag_call1);
    expr_call2 = ef->create_call( type.get(), tag_call2);
    expr_call3 = ef->create_call( type.get(), tag_call3);
    expr_call4 = ef->create_call( type2.get(), tag_call4);

    // shallow comparison: all three call expressions are different (not identical)
    // order determined by tag creation above
    MI_CHECK_EQUAL( ef->compare( expr_call1.get(), expr_call2.get()), -1);
    MI_CHECK_EQUAL( ef->compare( expr_call2.get(), expr_call3.get()), -1);
    MI_CHECK_EQUAL( ef->compare( expr_call3.get(), expr_call4.get()), -1);
    MI_CHECK_EQUAL( ef->compare( expr_call4.get(), expr_call1.get()), +1);

#define DEEP mi::neuraylib::IExpression_factory::DEEP_CALL_COMPARISONS, 0.0, transaction

    // deep comparison:
    // - expr_call1 and expr_call2 are equal
    // - expr_call3 is different (different arguments)
    // - expr_call4 is different (different definition), order depends on creation order of
    //   int(int) and  int(bool)
    MI_CHECK_EQUAL( ef->compare( expr_call1.get(), expr_call2.get(), DEEP),  0);
    MI_CHECK_EQUAL( ef->compare( expr_call2.get(), expr_call3.get(), DEEP), -1);
    MI_CHECK_EQUAL( ef->compare( expr_call3.get(), expr_call1.get(), DEEP), +1);
    MI_CHECK_NOT_EQUAL( ef->compare( expr_call1.get(), expr_call4.get(), DEEP), 0);
    MI_CHECK_NOT_EQUAL( ef->compare( expr_call3.get(), expr_call4.get(), DEEP), 0);

#undef DEEP
}

void test_factory_compare_skip_type_aliases(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    // create expression lists with "int value = 42"
    mi::base::Handle<const MDL::IValue> int42( vf->create_int( 42));
    mi::base::Handle<const MDL::IExpression> expr42( ef->create_constant( int42.get()));
    mi::base::Handle<MDL::IExpression_list> list42( ef->create_expression_list( 1));
    list42->add_expression( "value", expr42.get());

    DB::Tag tag = transaction->name_to_tag( "mdl::int(int)");
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    mi::base::Handle<const MDL::IType> type( fd->get_return_type());
    mi::base::Handle<const MDL::IType> varying( tf->create_alias(
        type.get(), MDL::IType::MK_VARYING, nullptr));
    mi::base::Handle<const MDL::IType> uniform( tf->create_alias(
        type.get(), MDL::IType::MK_UNIFORM, nullptr));

    MDL::Mdl_function_call* fc;

    // create call
    fc = fd->create_function_call( transaction, list42.get());
    MI_CHECK( fc);
    DB::Tag tag_call = transaction->store( fc, "call", 255);

    // create corresponding call expressions
    // expr_call1: (auto) int
    // expr_call2: varying int
    // expr_call3: uniform int
    mi::base::Handle<MDL::IExpression_call> expr_call1, expr_call2, expr_call3;
    expr_call1 = ef->create_call( type.get(),    tag_call);
    expr_call2 = ef->create_call( varying.get(), tag_call);
    expr_call3 = ef->create_call( uniform.get(), tag_call);

    // shallow comparison: all three call expressions are different (not identical)
    // order determined by type comparison
    MI_CHECK_NOT_EQUAL( ef->compare( expr_call1.get(), expr_call2.get()), 0);
    MI_CHECK_NOT_EQUAL( ef->compare( expr_call2.get(), expr_call3.get()), 0);
    MI_CHECK_NOT_EQUAL( ef->compare( expr_call3.get(), expr_call1.get()), 0);

#define SKIP mi::neuraylib::IExpression_factory::SKIP_TYPE_ALIASES, 0.0, transaction

    // deep comparison:
    MI_CHECK_EQUAL( ef->compare( expr_call1.get(), expr_call2.get(), SKIP), 0);
    MI_CHECK_EQUAL( ef->compare( expr_call2.get(), expr_call3.get(), SKIP), 0);
    MI_CHECK_EQUAL( ef->compare( expr_call3.get(), expr_call1.get(), SKIP), 0);

#undef SKIP
}

void test_get_mdl_module_name( MDL::IType_factory* tf)
{
    std::string builtins = MDL::get_builtins_module_mdl_name();

    {
        // check builtin atomic type
        mi::base::Handle<const MDL::IType_bool> t( tf->create_bool());
        std::string module = MDL::get_mdl_module_name( t.get());
        MI_CHECK_EQUAL( module, builtins);
    }
    {
        // check array type
        mi::base::Handle<const MDL::IType_bool> t1( tf->create_bool());
        mi::base::Handle<const MDL::IType_array> t2(
            tf->create_immediate_sized_array( t1.get(), 42));
        std::string module = MDL::get_mdl_module_name( t2.get());
        MI_CHECK_EQUAL( module, builtins);
    }
    {
        // check alias type without name
        mi::base::Handle<const MDL::IType_bool> t1( tf->create_bool());
        mi::base::Handle<const MDL::IType_alias> t2(
            tf->create_alias( t1.get(), MDL::IType::MK_UNIFORM, nullptr));
        std::string module = MDL::get_mdl_module_name( t2.get());
        MI_CHECK_EQUAL( module, builtins);
    }
    {
        // check alias type with name
        mi::base::Handle<const MDL::IType_bool> t1( tf->create_bool());
        mi::base::Handle<const MDL::IType_alias> t2(
            tf->create_alias( t1.get(), MDL::IType::MK_NONE, "::my_mod::my_reexported_bool"));
        std::string module = MDL::get_mdl_module_name( t2.get());
        MI_CHECK_EQUAL( module, "::my_mod");
    }
    {
        // check enum type from builtins module
        mi::base::Handle<const MDL::IType_enum> t(
            tf->create_enum( "::intensity_mode"));
        std::string module = MDL::get_mdl_module_name( t.get());
        MI_CHECK_EQUAL( module, builtins);
    }
    {
        // check enum type from non-builtins module
        mi::base::Handle<const MDL::IType_enum> t(
            tf->create_enum( "::tex::gamma_mode"));
        std::string module = MDL::get_mdl_module_name( t.get());
        MI_CHECK_EQUAL( module, "::tex");
    }
    {
        // check struct type from builtins module
        mi::base::Handle<const MDL::IType_struct> t(
            tf->create_struct( "::material"));
        std::string module = MDL::get_mdl_module_name( t.get());
        MI_CHECK_EQUAL( module, builtins);
    }
    {
        // check struct type from non-builtins module
        mi::base::Handle<const MDL::IType_struct> t(
            tf->create_struct( "::df::bsdf_component"));
        std::string module = MDL::get_mdl_module_name( t.get());
        MI_CHECK_EQUAL( module, "::df");
    }
}

void test_direct_call_creation(
    DB::Transaction* transaction, MDL::Execution_context* context)
{
    // Test creation of a direct call using parameter references as a default.
    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    DB::Tag tag = transaction->name_to_tag(
        "mdl::df::simple_glossy_bsdf(float,float,color,color,float3,::df::scatter_mode,"
        "::df::backscatter_modifier,string)");
    MI_CHECK( tag);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);

    mi::base::Handle<const MDL::IType> type0( tf->create_float());
    mi::base::Handle<MDL::IExpression> arg0( ef->create_parameter( type0.get(), 0));
    mi::base::Handle<MDL::IExpression_list> args( ef->create_expression_list(
        /*initial_capacity*/ 1));
    MI_CHECK_EQUAL( 0, args->add_expression( "roughness_u", arg0.get()));
    // Use default for roughness_v.

    mi::base::Handle<MDL::IExpression_direct_call> call(
        fd->create_direct_call( transaction, args.get()));
    MI_CHECK( call);

    mi::base::Handle<const MDL::IExpression_list> c_args( call->get_arguments());
    mi::base::Handle<const MDL::IExpression> c_arg0( c_args->get_expression( 1));
    MI_CHECK_EQUAL( c_arg0->get_kind(), MDL::IExpression::EK_PARAMETER);
}

void test_constant_annotations( DB::Transaction* transaction, MDL::Execution_context* context)
{
    const char* module_source =
        "mdl 1.0;\n"
        "using ::anno import *;\n"
        "export const int annotated = 42 [[ description(\"constant annotation\") ]];\n"
        "export const int plain = 17;\n";

    mi::base::Handle<mi::neuraylib::IReader> reader( MDL::create_reader( module_source));
    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::constant_annotations", reader.get(), context);
    MI_CHECK_EQUAL( 0, result);
    MI_CHECK_CTX( context);
    context->clear_messages();

    DB::Tag module_tag = transaction->name_to_tag( "mdl::constant_annotations");
    DB::Access<MDL::Mdl_module> module( module_tag, transaction);
    MI_CHECK( module);

    const char* annotated_name = "::constant_annotations::annotated";
    const char* plain_name = "::constant_annotations::plain";

    mi::base::Handle<const MDL::IValue_list> constants( module->get_constants());
    MI_CHECK_EQUAL( 2, constants->get_size());

    mi::base::Handle<const MDL::IValue_int> annotated(
        constants->get_value<MDL::IValue_int>( annotated_name));
    MI_CHECK( annotated);
    MI_CHECK_EQUAL( 42, annotated->get_value());

    mi::base::Handle<const MDL::IValue_int> plain(
        constants->get_value<MDL::IValue_int>( plain_name));
    MI_CHECK( plain);
    MI_CHECK_EQUAL( 17, plain->get_value());

    mi::base::Handle<const MDL::IAnnotation_list> annotations(
        module->get_constant_annotations());
    MI_CHECK( annotations);
    MI_CHECK_EQUAL( 1, annotations->get_size());
    MI_CHECK_EQUAL_CSTR( annotated_name, annotations->get_name( 0));
    MI_CHECK_EQUAL( mi::Size( 0), annotations->get_index( annotated_name));
    MI_CHECK_EQUAL( mi::Size( -1), annotations->get_index( plain_name));
    MI_CHECK( !annotations->get_annotation_block( plain_name));

    mi::base::Handle<const MDL::IAnnotation_block> block(
        annotations->get_annotation_block( annotated_name));
    MI_CHECK( block);
    MI_CHECK_EQUAL( 1, block->get_size());

    mi::base::Handle<const MDL::IAnnotation> annotation( block->get_annotation( 0));
    MI_CHECK( annotation);
    MI_CHECK_EQUAL_CSTR( "::anno::description(string)", annotation->get_name());

    mi::base::Handle<const MDL::IExpression_list> args( annotation->get_arguments());
    MI_CHECK_EQUAL( 1, args->get_size());

    mi::base::Handle<const MDL::IExpression_constant> arg(
        args->get_expression<MDL::IExpression_constant>( "description"));
    MI_CHECK( arg);

    mi::base::Handle<const MDL::IValue_string> value(
        arg->get_value<MDL::IValue_string>());
    MI_CHECK( value);
    MI_CHECK_EQUAL_CSTR( "constant annotation", value->get_value());
}

void create_function_call(
    DB::Transaction* transaction, const char* definition_name, const char* call_name)
{
    DB::Tag tag = transaction->name_to_tag( definition_name);
    DB::Access<MDL::Mdl_function_definition> fd( tag, transaction);
    MDL::Mdl_function_call* fc = fd->create_function_call( transaction, nullptr);
    MI_CHECK( fc);
    transaction->store( fc, call_name, 255);
}

void test_builtin_module_name_collision( DB::Scope* scope)
{
    DB::Transaction* transaction = scope->start_transaction();
    {
        // A non-module at a built-in module's DB name must not be treated as a cached module.
        DB::Tag image_tag = transaction->store( new DBIMAGE::Image, "mdl::math");
        MI_CHECK( image_tag);

        MDL::Mdl_module_wait_queue queue;
        MDL::Module_cache cache( transaction, &queue, {});
        mi::base::Handle<const mi::mdl::IModule> cached_module( cache.lookup_db( image_tag));
        MI_CHECK( !cached_module);
        cached_module = cache.lookup_db( "::math");
        MI_CHECK( !cached_module);

        MDL::Execution_context context;
        mi::base::Handle<mi::neuraylib::IReader> reader( MDL::create_reader(
            "mdl 1.0; import ::math::*; export float f(float x) { return math::abs(x); }"));
        MI_CHECK_EQUAL( -3, MDL::Mdl_module::create_module(
            transaction, "::test_builtin_module_name_collision", reader.get(), &context));
        MI_CHECK( context.get_error_messages_count() > 0);
        DB::Access<DBIMAGE::Image> stored_image( "mdl::math", transaction);
        MI_CHECK( stored_image);
        MI_CHECK( !transaction->name_to_tag( "mdl::test_builtin_module_name_collision"));
    }
    transaction->abort();
}

void test_main( DB::Scope* scope)
{
    MDL::Execution_context context;
    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    // load the MDL "mdl_elements::test_misc" and "mdl_elements::test_resolver_failures" modules
    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_misc", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resolver_success", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resolver_failures", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    result = MDL::Mdl_module::create_module( transaction, "::color_space", &context);
    MI_CHECK( result == 0 || result == 1);
    context.clear_messages();

    // instantiate some definitions
    const char* definitions[] = {
        "mdl::mdl_elements::test_resolver_success::fd_texture(texture_2d)",
            "mdl::mdl_elements::test_resolver_success::fc_texture",
        "mdl::mdl_elements::test_resolver_success::fd_texture_udim(texture_2d)",
            "mdl::mdl_elements::test_resolver_success::fc_texture_udim",
        "mdl::mdl_elements::test_resolver_success::fd_light_profile(light_profile)",
            "mdl::mdl_elements::test_resolver_success::fc_light_profile",
        "mdl::mdl_elements::test_resolver_success::fd_bsdf_measurement(bsdf_measurement)",
            "mdl::mdl_elements::test_resolver_success::fc_bsdf_measurement",
        "mdl::mdl_elements::test_misc::fd_int(int)",
            "mdl::mdl_elements::test_misc::fc_int",
        "mdl::mdl_elements::test_misc::fd_float(float)",
            "mdl::mdl_elements::test_misc::fc_float",
        "mdl::mdl_elements::test_misc::fd_color()",
            "mdl::mdl_elements::test_misc::fc_color",
        "mdl::mdl_elements::test_misc::fd_body_without_control_flow_direct_call(color)",
            "mdl::mdl_elements::test_misc::fc_body_without_control_flow_direct_call",
        "mdl::mdl_elements::test_misc::fd_body_without_control_flow_parameter(color)",
            "mdl::mdl_elements::test_misc::fc_body_without_control_flow_parameter",
        "mdl::mdl_elements::test_misc::fd_body_without_control_flow_constant()",
            "mdl::mdl_elements::test_misc::fc_body_without_control_flow_constant",
        "mdl::mdl_elements::test_misc::fd_body_with_control_flow(color,int)",
            "mdl::mdl_elements::test_misc::fc_body_with_control_flow",
        "mdl::mdl_elements::test_misc::md_array_literal()",
            "mdl::mdl_elements::test_misc::mi_array_literal",
        "mdl::mdl_elements::test_misc::md_textured(texture_2d)",
            "mdl::mdl_elements::test_misc::mi_textured",
        "mdl::mdl_elements::test_misc::md_body(color)",
            "mdl::mdl_elements::test_misc::mi_body"
    };

    for( mi::Size i = 0; i < sizeof( definitions) / sizeof( const char*); i += 2)
        create_function_call( transaction, definitions[i], definitions[i+1]);

    test_get_default_compiled_material( transaction);
    test_jitted_environment_function( transaction);

    test_resources( transaction);

    // Color-space integration tests: start with the shared constants, then build through values,
    // Core/internal texture conversion, hashing, and DB identity.
    test_color_space_constant_origins( transaction);
    test_value_factory_color_space( transaction);
    test_color_space_interface_conversion( transaction);
    test_texture_color_space_conversion( transaction, ef.get());
    test_color_space_hash_identity();
    test_texture_color_space_db_identity( transaction);

    // Origin identifiers are only an incidental detail of symbol import here.
    test_symbol_importer_origin_identifier();

    // the tests for resource hashes depend on each other and need to be run in this order (3rd and
    // 4th test are independent)
    test_resources_and_hashes_edit_gamma( transaction, &context);
    test_resources_and_hashes_clear_mdl_file_path( transaction, &context);
    test_resources_and_hashes_modify_texture( transaction, &context);
    test_resources_and_hashes_modify_image( transaction, &context);

    test_module_names( transaction, &context);

    SYSTEM::Access_module<PATH::Path_module> path_module( false);
    std::string path = TEST::mi_src_path( "io/scene/mdl_elements");
    MI_CHECK_EQUAL( 0, path_module->add_path( PATH::MDL, path));

    // load the MDL "test_archives" module from test_archives.mdr
    context.set_result( 0);
    result = MDL::Mdl_module::create_module( transaction, "::test_archives", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    test_body_and_temporaries( transaction, ef.get());

    test_resource_sharing( transaction, &context);

    test_parsing( &context);

    test_module_comparator( transaction, &context);

    test_create_value_with_range_annotation( transaction, &context);

    test_factory_compare_deep_call_comparisons( transaction, &context);
    test_factory_compare_skip_type_aliases( transaction, &context);

    test_get_mdl_module_name( tf.get());

    test_direct_call_creation( transaction, &context);
    test_constant_annotations( transaction, &context);

    transaction->commit();

    test_builtin_module_name_collision( scope);
}

// *************************************************************************************************

void check_resource_tag_tuple(
    mi::mdl::Resource_tag_tuple::Kind core_kind,
    MDL::IType::Kind kind,
    MDL::IType_texture::Shape core_shape,
    MDL::IType_texture::Shape expected_shape)
{
    mi::mdl::Resource_tag_tuple core_tuple(
        core_kind,
        "/resource",
        "selector",
        42,
        mi::mdl::Resource_texture_color_space(),
        MDL::DETAIL::int_shape_to_core_shape( core_shape));
    MDL::Resource_tag_tuple tuple( core_tuple);

    MI_CHECK_EQUAL( tuple.m_kind, kind);
    MI_CHECK_EQUAL( tuple.m_core_kind, core_kind);
    MI_CHECK_EQUAL( tuple.m_mdl_file_path, "/resource");
    MI_CHECK_EQUAL( tuple.m_tex_shape, expected_shape);
    MI_CHECK_EQUAL( tuple.m_tex_selector, "selector");
    MI_CHECK_EQUAL( tuple.m_tag, DB::Tag( 42));
    MI_CHECK( tuple.m_tex_color_space.is_data());

    mi::mdl::Resource_texture_color_space roundtrip_color_space =
        MDL::convert_color_space_for_lookup( tuple.m_core_kind, tuple.m_tex_color_space);
    MI_CHECK_EQUAL(
        mi::mdl::Resource_tag_tuple::has_color_space( tuple.m_core_kind),
        core_kind == mi::mdl::Resource_tag_tuple::RK_TEXTURE);
    MI_CHECK_EQUAL(
        roundtrip_color_space.get_gamma_mode(), mi::mdl::IValue_texture::gamma_linear);

    MDL::Resource_tag_tuple explicit_tuple( kind, core_tuple);
    MI_CHECK_EQUAL( explicit_tuple.m_kind, kind);

    tuple.m_tex_color_space = TEXTURE::Color_space::create_metadata();
    SERIAL::Buffer_serializer serializer;
    MDL::write( &serializer, tuple);
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    MDL::Resource_tag_tuple deserialized_tuple;
    MDL::read( &deserializer, &deserialized_tuple);

    MI_CHECK_EQUAL( deserialized_tuple.m_kind, tuple.m_kind);
    MI_CHECK_EQUAL( deserialized_tuple.m_core_kind, tuple.m_core_kind);
    MI_CHECK_EQUAL( deserialized_tuple.m_mdl_file_path, tuple.m_mdl_file_path);
    MI_CHECK_EQUAL( deserialized_tuple.m_tex_shape, tuple.m_tex_shape);
    MI_CHECK( deserialized_tuple.m_tex_color_space == tuple.m_tex_color_space);
    MI_CHECK_EQUAL( deserialized_tuple.m_tex_color_space.origin_identifier,
        tuple.m_tex_color_space.origin_identifier);
    MI_CHECK_EQUAL( deserialized_tuple.m_tex_selector, tuple.m_tex_selector);
    MI_CHECK_EQUAL( deserialized_tuple.m_tag, tuple.m_tag);
}

void test_resource_tag_tuple()
{
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_TEXTURE,
        MDL::IType::TK_TEXTURE,
        MDL::IType_texture::TS_CUBE,
        MDL::IType_texture::TS_CUBE);
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_SIMPLE_GLOSSY_MULTISCATTER,
        MDL::IType::TK_TEXTURE,
        MDL::IType_texture::TS_2D,
        MDL::IType_texture::TS_BSDF_DATA);
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_LIGHT_PROFILE,
        MDL::IType::TK_LIGHT_PROFILE,
        MDL::IType_texture::TS_2D,
        MDL::IType_texture::TS_2D);
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_BSDF_MEASUREMENT,
        MDL::IType::TK_BSDF_MEASUREMENT,
        MDL::IType_texture::TS_2D,
        MDL::IType_texture::TS_2D);
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_STRING,
        MDL::IType::TK_STRING,
        MDL::IType_texture::TS_2D,
        MDL::IType_texture::TS_2D);
    check_resource_tag_tuple(
        mi::mdl::Resource_tag_tuple::RK_INVALID_REF,
        MDL::IType::TK_TEXTURE,
        MDL::IType_texture::TS_2D,
        MDL::IType_texture::TS_2D);
}

// *************************************************************************************************

void set_context_options( MDL::Resource_mode mode, MDL::Execution_context* context)
{
    context->set_option( MDL_CTX_OPTION_RESOLVE_RESOURCES, mode != MDL::NOT_RESOLVED);
    context->set_option( MDL_CTX_OPTION_LOAD_RESOURCES,    mode != MDL::NOT_LOADED);
}

void test_resources_load( DB::Scope* scope, MDL::Resource_mode mode)
{
    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    MDL::Execution_context context;
    set_context_options( mode, &context);

    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resolver_success", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resolver_failures", &context);
    MI_CHECK_EQUAL( 0, result);
    context.clear_messages();

    int index = mode != MDL::NOT_RESOLVED ? 0 : 1;

    std::vector<const char*> expected[2] = {
        {
            // DEFAULT and NOT_LOADED
            "/mdl_elements/resources/test.png",
            "/mdl_elements/resources/test<UDIM>.png",
            "/mdl_elements/resources/test.png",
            "/mdl_elements/resources/test.png",
            "/mdl_elements/resources/test.png",
            "/mdl_elements/resources/test.ies",
            "/mdl_elements/resources/test.mbsdf",
            // no file paths in case of resolver failures
            nullptr,
            nullptr,
            nullptr
        },
        {
            // NOT_RESOLVED
            "resources/test.png",
            "resources/test<UDIM>.png",
            "./resources/test.png",
            "./resources/test.png",
            "./resources/test.png",
            "../mdl_elements/resources/test.ies",
            "/mdl_elements/resources/test.mbsdf",
            // unresolved file paths are passed as file paths in case of resolver failures
            "./test.png",
            "../../test.ies",
            "resources/../resources/test.mbsdf"
        }
    };

    check_texture_def( transaction, // weak-relative file path
        "mdl::mdl_elements::test_resolver_success::fd_texture(texture_2d)",
        "t", true, mode, expected[index][0]);

    check_texture_def( transaction, // weak-relative file path, udim image sequence
        "mdl::mdl_elements::test_resolver_success::fd_texture_udim(texture_2d)",
        "t", true, mode, expected[index][1]);

    check_texture_def( transaction, // strict-relative file path, gamma_srgb
        "mdl::mdl_elements::test_resolver_success::fd_texture_gamma_srgb(texture_2d)",
        "t", true, mode, expected[index][2]);

    check_texture_def( transaction, // strict-relative file path, gamma_linear
        "mdl::mdl_elements::test_resolver_success::fd_texture_gamma_linear(texture_2d)",
        "t", true, mode, expected[index][3]);

    check_texture_def( transaction, // strict-relative file path, body
        "mdl::mdl_elements::test_resolver_success::fd_texture_body()",
        {0, 0}, true, mode, expected[index][4]);

    check_light_profile_def( transaction, // strict-relative file path
        "mdl::mdl_elements::test_resolver_success::fd_light_profile(light_profile)",
        "l", true, mode, expected[index][5]);

    check_bsdf_measurement_def( transaction, // absolute path
        "mdl::mdl_elements::test_resolver_success::fd_bsdf_measurement(bsdf_measurement)",
        "b", true, mode, expected[index][6]);

    check_texture_def( transaction, // strict-relative file path, resolver failure
        "mdl::mdl_elements::test_resolver_failures::fd_texture_failure(texture_2d)",
        "t", false, mode, expected[index][7]);

    check_light_profile_def( transaction, // strict-relative file path, resolver failure
        "mdl::mdl_elements::test_resolver_failures::fd_light_profile_failure(light_profile)",
        "l", false, mode, expected[index][8]);

    check_bsdf_measurement_def( transaction, // weak-relative file path, resolver failure
        "mdl::mdl_elements::test_resolver_failures::fd_bsdf_measurement_failure(bsdf_measurement)",
        "b", false, mode, expected[index][9]);

    transaction->commit();
}

// *************************************************************************************************

void test_resources_factory( DB::Scope* scope, MDL::Resource_mode mode)
{
    // The artifical MDL file paths here "work" only if they are not resolved.
    ASSERT( M_SCENE, mode == MDL::NOT_RESOLVED);

    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    MDL::Execution_context context;
    set_context_options( mode, &context);

    TEXTURE::Color_space color_space = TEXTURE::Color_space::create_g22_rec709();

    {
        // with owner module
        mi::base::Handle<MDL::IValue_texture> t1( MDL::create_texture(
            transaction,
            "::test_module::./test.png",
            MDL::IType_texture::TS_2D,
            color_space,
            "R",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( t1);
        MI_CHECK_EQUAL( t1->get_value(), DB::Tag());
        MI_CHECK_EQUAL_CSTR( t1->get_unresolved_file_path(), "./test.png");
        MI_CHECK_EQUAL_CSTR( t1->get_owner_module(), "::test_module");
        mi::base::Handle<const MDL::IValue_struct> color_space_value( t1->get_color_space());
        MI_CHECK( MDL::convert_color_space( color_space_value.get()) == color_space);
        MI_CHECK_EQUAL_CSTR( t1->get_selector(), "R");

        // without owner module
        mi::base::Handle<MDL::IValue_texture> t2( MDL::create_texture(
            transaction,
            "/test.png",
            MDL::IType_texture::TS_2D,
            color_space,
            "R",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( t2);

        // invalid owner module
        mi::base::Handle<MDL::IValue_texture> t3( MDL::create_texture(
            transaction,
            "garbage::/test.png",
            MDL::IType_texture::TS_2D,
            color_space,
            "R",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX_RESULT( &context, -2);
        MI_CHECK( !t3);
        context.clear_messages();
        context.set_result( 0);
    }

    {
        // with owner module
        mi::base::Handle<MDL::IValue_light_profile> l1( MDL::create_light_profile(
            transaction,
            "::test_module::./test.ies",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( l1);
        MI_CHECK_EQUAL( l1->get_value(), DB::Tag());
        MI_CHECK_EQUAL_CSTR( l1->get_unresolved_file_path(), "./test.ies");
        MI_CHECK_EQUAL_CSTR( l1->get_owner_module(), "::test_module");

        // without owner module
        mi::base::Handle<MDL::IValue_light_profile> l2( MDL::create_light_profile(
            transaction,
            "/test.ies",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( l2);

        // invalid owner module
        mi::base::Handle<MDL::IValue_light_profile> l3( MDL::create_light_profile(
            transaction,
            "garbage::/test.ies",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX_RESULT( &context, -2);
        MI_CHECK( !l3);
        context.clear_messages();
        context.set_result( 0);
    }

    {
        // with owner module
        mi::base::Handle<MDL::IValue_bsdf_measurement> b1( MDL::create_bsdf_measurement(
            transaction,
            "::test_module::./test.mbsdf",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( b1);
        MI_CHECK_EQUAL( b1->get_value(), DB::Tag());
        MI_CHECK_EQUAL_CSTR( b1->get_unresolved_file_path(), "./test.mbsdf");
        MI_CHECK_EQUAL_CSTR( b1->get_owner_module(), "::test_module");

        // without owner module
        mi::base::Handle<MDL::IValue_bsdf_measurement> b2( MDL::create_bsdf_measurement(
            transaction,
            "/test.mbsdf",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX( &context);
        MI_CHECK( b2);

        // invalid owner module
        mi::base::Handle<MDL::IValue_bsdf_measurement> b3( MDL::create_bsdf_measurement(
            transaction,
            "garbage::/test.mbsdf",
            /*shared*/ false,
            &context));
        MI_CHECK_CTX_RESULT( &context, -2);
        MI_CHECK( !b3);
        context.clear_messages();
        context.set_result( 0);
    }

    transaction->commit();
}

// *************************************************************************************************

std::set<std::string> expected[3] = {
    {
        // DEFAULT and NOT_LOADED
        "/mdl_elements/resources/test1001.png",
        "/mdl_elements/resources/test1002.png",
        "/mdl_elements/resources/test1011.png"
    },
    {
        // NOT_RESOLVED
        "::mdl_elements::test_resource_maps::./resources/test1001.png",
        "::mdl_elements::test_resource_maps::./resources/test1002.png",
        "::mdl_elements::test_resource_maps::./resources/test1011.png",
        "::mdl_elements::test_resource_maps::resources/test1001.png",
        "::mdl_elements::test_resource_maps::resources/test1002.png",
        "::mdl_elements::test_resource_maps::resources/test1011.png"
    }
};

template <class T>
void check_resource_map(
    const T* object, const std::set<std::string> expected[2], MDL::Resource_mode mode)
{
    int index = mode != MDL::NOT_RESOLVED ? 0 : 1;
    mi::Size n = object->get_resources_count();

    std::set<std::string> got;
    for( mi::Size i = 0; i < n; ++i) {
        const MDL::Resource_tag_tuple* rtt = object->get_resource_tag_tuple( i);
        MI_CHECK_EQUAL( rtt->m_kind, MDL::IType::TK_TEXTURE);
        MI_CHECK_EQUAL( rtt->m_core_kind, mi::mdl::Resource_tag_tuple::RK_TEXTURE);
        got.insert( rtt->m_mdl_file_path);
        MI_CHECK_EQUAL( mode != MDL::NOT_RESOLVED, rtt->m_tag.is_valid());
    }

    MI_CHECK_EQUAL_COLLECTIONS(
        expected[index].begin(), expected[index].end(), got.begin(), got.end());
    MI_CHECK_EQUAL( expected[index].size(), got.size());
}

template <class T>
void check_resource_ivalue( DB::Transaction* transaction, const T* object, MDL::Resource_mode mode)
{
    int index = mode != MDL::NOT_RESOLVED ? 0 : 1;
    mi::Size n = object->get_resources_count();

    std::set<std::string> got;

    for( mi::Size i = 0; i < n; ++i) {
        mi::base::Handle<const MDL::IValue_resource> res( object->get_resource( i));
        if( mode != MDL::NOT_RESOLVED) {
            got.insert( res->get_file_path( transaction));
        } else {
            // get_file_path() does not include the owner module for weak relative paths
            const char* unresolved_file_path = res->get_unresolved_file_path();
            const char* owner_module = res->get_owner_module();
            std::string s2 = owner_module;
            if( !s2.empty())
                s2 += "::";
            s2 += unresolved_file_path;
            got.insert( s2);
        }
        MI_CHECK_EQUAL( mode != MDL::NOT_RESOLVED, res->get_value().is_valid());
    }

    MI_CHECK_EQUAL_COLLECTIONS(
        expected[index].begin(), expected[index].end(), got.begin(), got.end());
    MI_CHECK_EQUAL( expected[index].size(), got.size());
}

void test_resource_maps( DB::Scope* scope, MDL::Resource_mode mode)
{
    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    MDL::Execution_context context;
    set_context_options( mode, &context);

    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resource_maps", &context);
    MI_CHECK_EQUAL( 0, result);

    DB::Tag module_tag = transaction->name_to_tag( "mdl::mdl_elements::test_resource_maps");
    DB::Access<MDL::Mdl_module> module( module_tag, transaction);
    check_resource_map( module.get_ptr(), expected, mode);
    check_resource_ivalue( transaction, module.get_ptr(), mode);

    result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resource_maps2", &context);
    MI_CHECK_EQUAL( 0, result);

    // Also test call of a function from a different module using resources from its defaults.
    // The full DAG resource table includes textures from both func_inline() and func_noinline(),
    // in addition to the defaults. Unresolved paths retain the original owner module.
    DB::Tag module_tag2 = transaction->name_to_tag( "mdl::mdl_elements::test_resource_maps2");
    DB::Access<MDL::Mdl_module> module2( module_tag2, transaction);
    check_resource_map( module2.get_ptr(), expected, mode);

    DB::Tag fd_tag = transaction->name_to_tag(
        "mdl::mdl_elements::test_resource_maps::test_resources(texture_2d,texture_2d)");
    DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

    std::unique_ptr<MDL::Mdl_function_call> fc(
        fd->create_function_call( transaction, /*arguments*/ nullptr));

    std::unique_ptr<MDL::Mdl_compiled_material> cm_i( fc->create_compiled_material(
        transaction, /*class_compilation*/ false, /*target_type*/ nullptr, &context));
    check_resource_map( cm_i.get(), expected, mode);
    check_resource_ivalue( transaction, cm_i.get(), mode);

    std::unique_ptr<MDL::Mdl_compiled_material> cm_c( fc->create_compiled_material(
        transaction, /*class_compilation*/ true, /*target_type*/ nullptr, &context));
    // TODO Should resources only used in the arguments show up here (with class compilation)?
    check_resource_map( cm_c.get(), expected, mode);
    check_resource_ivalue( transaction, cm_c.get(), mode);

    transaction->commit();
}

// *************************************************************************************************

void check_color_space_texture_value(
    const MDL::IValue_texture* texture,
    MDL::Resource_mode mode,
    const TEXTURE::Color_space& expected_color_space,
    const char* expected_origin_identifier)
{
    MI_CHECK( texture);
    MI_CHECK_EQUAL( texture->get_mode(), mode);
    mi::base::Handle<const MDL::IValue_struct> color_space( texture->get_color_space());
    MI_CHECK( color_space);
    MI_CHECK( MDL::convert_color_space( color_space.get()) == expected_color_space);
    if( expected_origin_identifier)
        MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), expected_origin_identifier);
    else
        MI_CHECK( !color_space->get_origin_identifier());
}

template <class T>
void check_color_space_resource_table(
    const T* object,
    MDL::Resource_mode expected_mode,
    const TEXTURE::Color_space& expected_color_space,
    const char* expected_origin_identifier)
{
    MI_CHECK_EQUAL( object->get_resources_count(), 1);
    mi::base::Handle<const MDL::IValue_resource> resource( object->get_resource( 0));
    MI_CHECK( resource);
    mi::base::Handle<const MDL::IValue_texture> texture(
        resource->get_interface<MDL::IValue_texture>());
    MI_CHECK( texture);
    MI_CHECK_EQUAL( texture->get_mode(), expected_mode);
    mi::base::Handle<const MDL::IValue_struct> color_space( texture->get_color_space());
    MI_CHECK( color_space);
    MI_CHECK( MDL::convert_color_space( color_space.get()) == expected_color_space);
    if( expected_origin_identifier)
        MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), expected_origin_identifier);
    else
        MI_CHECK( !color_space->get_origin_identifier());
}

void collect_texture_values(
    const MDL::IExpression* expression,
    std::vector<mi::base::Handle<const MDL::IValue_texture>>* textures)
{
    MI_CHECK( expression);
    if( expression->get_kind() == MDL::IExpression::EK_CONSTANT) {
        mi::base::Handle<const MDL::IExpression_constant> constant(
            expression->get_interface<MDL::IExpression_constant>());
        mi::base::Handle<const MDL::IValue_texture> texture(
            constant->get_value<MDL::IValue_texture>());
        if( texture)
            textures->push_back( texture);
        return;
    }

    MI_CHECK_EQUAL( expression->get_kind(), MDL::IExpression::EK_DIRECT_CALL);
    mi::base::Handle<const MDL::IExpression_direct_call> call(
        expression->get_interface<MDL::IExpression_direct_call>());
    MI_CHECK( call);
    mi::base::Handle<const MDL::IExpression_list> arguments( call->get_arguments());
    for( mi::Size i = 0, n = arguments->get_size(); i < n; ++i) {
        mi::base::Handle<const MDL::IExpression> argument( arguments->get_expression( i));
        collect_texture_values( argument.get(), textures);
    }
}

void test_resource_color_spaces( DB::Scope* scope, MDL::Resource_mode mode)
{
    struct Test_case
    {
        const char* module_name;
        const char* module_source;
        TEXTURE::Color_space expected_color_space;
        const char* expected_origin_identifier;
    };

    const Test_case test_cases[] = {
        {
            "::resource_color_spaces_1_11",
            "mdl 1.11;\n"
            "import ::df::*;\n"
            "import ::tex::*;\n"
            "export material m(uniform texture_2d t = texture_2d(\n"
            "    \"/mdl_elements/resources/test.png\", ::tex::gamma_srgb))\n"
            "= material(surface: material_surface(scattering: df::diffuse_reflection_bsdf(\n"
            "    tint: tex::lookup_color(t, float2(0.0)))));\n",
            TEXTURE::Color_space::create_srgb_rec709(),
            IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709
        },
        {
            "::resource_color_spaces_1_12",
            "mdl 1.12;\n"
            "import ::color_space::*;\n"
            "import ::df::*;\n"
            "import ::tex::*;\n"
            "export material m(uniform texture_2d t = texture_2d(\n"
            "    \"/mdl_elements/resources/test1001.png\",\n"
            "    ::color_space::cs_srgb_rec709))\n"
            "= material(surface: material_surface(scattering: df::diffuse_reflection_bsdf(\n"
            "    tint: tex::lookup_color(t, float2(0.0)))));\n",
            TEXTURE::Color_space::create_srgb_rec709(),
            IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709
        }
    };

    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();
    MDL::Execution_context context;
    set_context_options( mode, &context);

    for( const Test_case& test_case: test_cases) {
        mi::base::Handle<mi::neuraylib::IReader> reader(
            MDL::create_reader( test_case.module_source));
        mi::Sint32 result = MDL::Mdl_module::create_module(
            transaction, test_case.module_name, reader.get(), &context);
        MI_CHECK_EQUAL( result, 0);
        MI_CHECK_CTX( &context);
        context.clear_messages();

        std::string module_db_name = MDL::get_db_name( test_case.module_name);
        DB::Tag module_tag = transaction->name_to_tag( module_db_name.c_str());
        DB::Access<MDL::Mdl_module> module( module_tag, transaction);
        MI_CHECK( module);
        // Map the resource mode to match the behavior of Mdl_module::get_resource().
        MDL::Resource_mode module_resource_mode
            = mode == MDL::NOT_RESOLVED ? MDL::NOT_RESOLVED : MDL::DEFAULT;
        check_color_space_resource_table(
            module.get_ptr(), module_resource_mode, test_case.expected_color_space,
            test_case.expected_origin_identifier);

        std::string definition_db_name = module_db_name + "::m(texture_2d)";
        DB::Tag definition_tag = transaction->name_to_tag( definition_db_name.c_str());
        DB::Access<MDL::Mdl_function_definition> definition( definition_tag, transaction);
        MI_CHECK( definition);

        mi::base::Handle<const MDL::IExpression_list> defaults( definition->get_defaults());
        mi::base::Handle<const MDL::IExpression_constant> default_expression(
            defaults->get_expression<MDL::IExpression_constant>( "t"));
        MI_CHECK( default_expression);
        mi::base::Handle<const MDL::IValue_texture> default_texture(
            default_expression->get_value<MDL::IValue_texture>());
        check_color_space_texture_value(
            default_texture.get(),
            mode,
            test_case.expected_color_space,
            test_case.expected_origin_identifier);

        std::unique_ptr<MDL::Mdl_function_call> call(
            definition->create_function_call( transaction, /*arguments*/ nullptr));
        MI_CHECK( call);
        std::unique_ptr<MDL::Mdl_compiled_material> instance( call->create_compiled_material(
            transaction, /*class_compilation*/ false, /*target_type*/ nullptr, &context));
        MI_CHECK( instance);
        check_color_space_resource_table(
            instance.get(), mode, test_case.expected_color_space,
            test_case.expected_origin_identifier);
        MI_CHECK_EQUAL( instance->get_parameter_count(), 0);
        mi::base::Handle<const MDL::IExpression> tint(
            instance->lookup_sub_expression( transaction, "surface.scattering.tint"));
        std::vector<mi::base::Handle<const MDL::IValue_texture>> textures;
        collect_texture_values( tint.get(), &textures);
        MI_CHECK_EQUAL( textures.size(), 1);
        check_color_space_texture_value(
            textures[0].get(),
            mode,
            test_case.expected_color_space,
            test_case.expected_origin_identifier);

        std::unique_ptr<MDL::Mdl_compiled_material> class_( call->create_compiled_material(
            transaction, /*class_compilation*/ true, /*target_type*/ nullptr, &context));
        MI_CHECK( class_);
        check_color_space_resource_table(
            class_.get(), mode, test_case.expected_color_space,
            test_case.expected_origin_identifier);
        MI_CHECK_EQUAL( class_->get_parameter_count(), 1);
        mi::base::Handle<const MDL::IValue> class_argument(
            class_->get_argument( transaction, 0));
        MI_CHECK( class_argument);
        mi::base::Handle<const MDL::IValue_texture> class_texture(
            class_argument->get_interface<MDL::IValue_texture>());
        check_color_space_texture_value(
            class_texture.get(),
            mode,
            test_case.expected_color_space,
            test_case.expected_origin_identifier);
    }

    transaction->commit();
}

// *************************************************************************************************

void check_tint_r(
    DB::Transaction* transaction,
    MDL::Execution_context& context,
    const char* fd_name,
    mi::Float32 expected)
{
    DB::Tag module_tag = transaction->name_to_tag( "mdl::mdl_elements::test_resource_folding");
    DB::Access<MDL::Mdl_module> module( module_tag, transaction);

    DB::Tag fd_tag = transaction->name_to_tag( fd_name);
    DB::Access<MDL::Mdl_function_definition> fd( fd_tag, transaction);

    std::unique_ptr<MDL::Mdl_function_call> fc(
        fd->create_function_call( transaction, /*arguments*/ nullptr));

    std::unique_ptr<MDL::Mdl_compiled_material> cm( fc->create_compiled_material(
        transaction, /*class_compilation*/ false, /*target_type*/ nullptr, &context));

    mi::base::Handle<const MDL::IExpression> expr(
        cm->lookup_sub_expression( transaction, "surface.scattering.tint"));
    mi::base::Handle<const MDL::IExpression_constant> constant(
        expr->get_interface<MDL::IExpression_constant>());
    mi::base::Handle<const MDL::IValue_color> color( constant->get_value<MDL::IValue_color>());
    mi::base::Handle<const MDL::IValue_float> float_( color->get_value( 0));
    mi::Float32 got = float_->get_value();
    MI_CHECK_EQUAL( got, expected);
}

void test_resource_folding( DB::Scope* scope, MDL::Resource_mode mode)
{
    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    MDL::Execution_context context;
    set_context_options( mode, &context);

    mi::base::Handle<MDL::IType_factory> tf( MDL::get_type_factory());
    mi::base::Handle<MDL::IValue_factory> vf( MDL::get_value_factory());
    mi::base::Handle<MDL::IExpression_factory> ef( MDL::get_expression_factory());

    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_resource_folding", &context);
    MI_CHECK_EQUAL( 0, result);

    check_tint_r( transaction, context,
        "mdl::mdl_elements::test_resource_folding::test_isvalid_on_valid(texture_2d)", 1.0f);
    check_tint_r( transaction, context,
        "mdl::mdl_elements::test_resource_folding::test_isvalid_on_invalid(texture_2d)", 4.0f);

    transaction->commit();
}

// *************************************************************************************************

/// A very simple implementation of #mi::neuraylib::IExport_result_ext which keeps only track
/// of the first errror number added via #message_push_back().
class Export_result_ext_impl
  : public mi::base::Interface_implement<mi::neuraylib::IExport_result_ext>,
    public boost::noncopyable
{
public:

    // public API methods of IExport_result

    mi::Uint32 get_error_number() const { return m_message_number; }

    // Stubs with assertions.
    const char* get_error_message() const { ASSERT( M_SCENE, false); return nullptr; }
    mi::Size get_messages_length() const { ASSERT( M_SCENE, false); return 0; };
    mi::Uint32 get_message_number( mi::Size index) const { ASSERT( M_SCENE, false); return 0; }
    const char* get_message( mi::Size index) const { ASSERT( M_SCENE, false); return nullptr; }
    mi::base::Message_severity get_message_severity( mi::Size index) const
    { ASSERT( M_SCENE, false); return mi::base::MESSAGE_SEVERITY_ERROR; }

    // public API methods of IExport_result_ext

    mi::Sint32 message_push_back(
        mi::Uint32 number, mi::base::Message_severity severity, const char* message)
    {
        if( m_message_number == 0)
            m_message_number = number;
        return 0;
    }

    // Stubs with assertions.
    mi::Sint32 set_message(
        mi::Uint32 number, mi::base::Message_severity severity, const char* message)
    { ASSERT( M_SCENE, false); return -1; }

    mi::Sint32 set_message(
        mi::Size index,
        mi::Uint32 number,
        mi::base::Message_severity severity,
        const char* message)
    { ASSERT( M_SCENE, false); return -1; }

    void clear_messages()  { ASSERT( M_SCENE, false); }

    mi::Sint32 append_messages( const IExport_result* export_result)
    { ASSERT( M_SCENE, false); return -1; }

private:
    /// Holds first added message number.
    mi::Uint32 m_message_number = 0;
};

struct Export_test_options
{
    std::string handle_filename_conflicts;
    bool success;
    size_t factor;
};

Export_test_options export_tests[] = {
    { "fail_if_existing",   true,  1 }, // directory is initially empty, success
    { "fail_if_existing",   false, 1 }, // directory is no longer empty, failure
    { "overwrite_existing", true,  1 }, // overwrite existing files, success
    { "generate_unique",    true,  2 }  // generate unique files, success, additional files
};

void do_resource_export(
    DB::Transaction* transaction,
    const mi::mdl::IModule* core_module,
    const char* db_module_name,
    const fs::path& export_directory,
    const char* export_filename,
    size_t resource_count,
    MDL::Execution_context* context,
    const Export_test_options& options)
{
    std::cerr << "Exporting \"" << db_module_name
              << "\" with option value \"" << options.handle_filename_conflicts
              << "\"" << std::endl;

    context->set_option(
        MDL_CTX_OPTION_HANDLE_FILENAME_CONFLICTS, options.handle_filename_conflicts);

    // Create writer and output stream.
    DISK::File_writer_impl writer;
    bool success = writer.open( export_filename);
    MI_CHECK( success);
    mi::base::Handle<MDL::IOutput_stream> output_stream( MDL::get_output_stream( &writer));

    // Create resource callback.
    Export_result_ext_impl export_result;
    MDL::Resource_callback resource_callback(
        transaction,
        core_module,
        db_module_name,
        export_filename,
        context,
        &export_result);

    // Create MDL exporter.
    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<mi::mdl::IMDL_exporter> mdl_exporter( mdl->create_exporter());

    // Export the module and check success/failure.
    mdl_exporter->export_module( output_stream.get(), core_module, &resource_callback);
    bool stream_success = !output_stream->has_error();
    bool export_result_success = export_result.get_error_number() == 0;
    MI_CHECK_EQUAL( stream_success && export_result_success, options.success);

    // Check that the directory contains the expected number of files.
    size_t file_count = 0;
    for( const auto& entry: std::filesystem::directory_iterator( export_directory)) {
        ++file_count;
        (void) entry;
    }
    size_t expected_file_count = 1 + options.factor * resource_count;
    MI_CHECK_EQUAL( file_count, expected_file_count);
}

void test_resource_export( DB::Scope* scope, const char* base_name, size_t resource_count)
{
    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    {
        MDL::Execution_context context;
        context.set_option( "bundle_resources", true);
        context.set_option( "export_resources_with_module_prefix", true);

        std::string mdl_module_name = std::string( "::mdl_elements::") + base_name;
        std::string db_module_name  = std::string( "mdl") + mdl_module_name;

        // Load module identified by "base_name".
        mi::Sint32 result = MDL::Mdl_module::create_module(
            transaction, mdl_module_name.c_str(), &context);
        MI_CHECK_EQUAL( 0, result);

        // Prepare export directory.
        fs::path export_directory = fs::u8path( "output_test_misc") / base_name;
        fs::remove_all( export_directory);
        fs::create_directories( export_directory);

        // Access module to export.
        DB::Tag tag = transaction->name_to_tag( db_module_name.c_str());
        DB::Access<MDL::Mdl_module> module( tag, transaction);
        mi::base::Handle<const mi::mdl::IModule> core_module( module->get_core_module());

        fs::path export_filename = export_directory / (std::string( base_name) + ".mdl");

        for( const auto& options: export_tests) {
            do_resource_export(
                transaction,
                core_module.get(),
                db_module_name.c_str(),
                export_directory,
                DISK::to_string( export_filename).c_str(),
                resource_count,
                &context,
                options);
        }
    }

    transaction->commit();
}

// *************************************************************************************************

// Thread that repeatedly imports and removes a fixed module (name depending on the thread ID).
class Test_thread : public THREAD::Thread
{
public:
    void initialize( DB::Database* database, DB::Scope* scope,
        mi::Size thread_id, mi::Size thread_count, mi::Size iteration_count,
        THREAD::Condition* before, THREAD::Condition* after)
    {
        m_database = database;
        m_scope = scope;
        m_thread_id = thread_id;
        m_thread_count = thread_count;
        m_iteration_count = iteration_count;
        m_before = before;
        m_after = after;
        std::ostringstream s;
        s << thread_id;
        m_module_mdl_name = std::string( "::M") + s.str();
        m_module_db_name  = std::string( "mdl") + m_module_mdl_name;
    }

    void run() final
    {
        MDL::Execution_context context;
        for( mi::Size i = 0; i < m_iteration_count; ++i) {

            DB::Transaction* transaction = m_scope->start_transaction();
            mi::base::Handle<mi::neuraylib::IReader> reader(
                MDL::create_reader( "mdl 1.0; import mdl_elements::test_misc::*;"));
            mi::Sint32 result = MDL::Mdl_module::create_module(
                transaction, m_module_mdl_name.c_str(), reader.get(), &context);
            MI_CHECK_LESS_OR_EQUAL( 0, result);
            DB::Tag tag = transaction->name_to_tag( m_module_db_name.c_str());
            bool result2 = transaction->remove( tag);
            MI_CHECK_EQUAL( true, result2);
            transaction->commit();

            std::this_thread::sleep_for( std::chrono::duration<float>( 0.02f));

            // make sure no thread has an open transaction while the last thread triggers the
            // garbage collection
            if( m_thread_id < m_thread_count-1)
                m_before[m_thread_id].wait();
            if( m_thread_id > 0)
                m_before[m_thread_id-1].signal();

            if( m_thread_id == 0)
                m_database->garbage_collection( 2);

            if( m_thread_id > 0)
                m_after[m_thread_id-1].wait();
            if( m_thread_id < m_thread_count-1)
                m_after[m_thread_id].signal();
        }
    }

private:
    DB::Database* m_database;
    DB::Scope* m_scope;
    mi::Size m_thread_id;
    mi::Size m_thread_count;
    mi::Size m_iteration_count;
    THREAD::Condition* m_before;
    THREAD::Condition* m_after;
    std::string m_module_mdl_name;
    std::string m_module_db_name;
};

// Check that concurrent restoring and dropping of the mi::mdl::IModule pointers for the "test"
// module works.
void test_module_pointers( DB::Database* database, DB::Scope* scope)
{
    // Temporarily skip log messages at INFO level.
    SYSTEM::Access_module<LOG::Log_module> log_module( false);
    unsigned int old_value = log_module->get_severity_limit();
    log_module->set_severity_limit( LOG::ILogger::S_TERSE);

    mi::Size thread_count = 10;
    mi::Size iteration_count = 10;

    auto* threads = new Test_thread[thread_count];
    auto* before = new THREAD::Condition[thread_count-1];
    auto* after = new THREAD::Condition[thread_count-1];
    for( mi::Size i = 0; i < thread_count; ++i) {
        std::ostringstream s;
        s << i;
        threads[i].initialize( database, scope, i, thread_count, iteration_count, before, after);
        threads[i].start();
    }
    for( mi::Size i = 0; i < thread_count; ++i) {
        threads[i].join();
    }
    delete[] after;
    delete[] before;
    delete[] threads;

    log_module->set_severity_limit( old_value);
}

void test_multithreading( DB::Database* database, DB::Scope* scope)
{
    DB::Scope* child_scope = scope->create_child( 1);
    DB::Transaction* transaction = child_scope->start_transaction();

    MDL::Execution_context context;
    mi::Sint32 result = MDL::Mdl_module::create_module(
        transaction, "::mdl_elements::test_misc", &context);
    MI_CHECK( result == 0 || result == 1);
    transaction->commit();

    test_module_pointers( database, child_scope);
}

// *************************************************************************************************

MI_TEST_AUTO_FUNCTION( test )
{
    Unified_database_access db_access;

    SYSTEM::Access_module<CONFIG::Config_module> config_module( false);
    config_module->override( "check_serializer_store=1");
    config_module->override( "check_serializer_edit=1");

    SYSTEM::Access_module<PATH::Path_module> path_module( false);
    path_module->clear_search_path( PATH::MDL);
    std::string path = TEST::mi_src_path( "io/scene");
    MI_CHECK_EQUAL( 0, path_module->add_path( PATH::MDL, path));
    path = TEST::mi_src_path( "shaders/mdl");
    MI_CHECK_EQUAL( 0, path_module->add_path( PATH::MDL, path));
    path = TEST::mi_src_path( "../examples/mdl");
    path_module->add_path( PATH::MDL, path);

    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    MI_CHECK( plug_module->load_library( plugin_path_openimageio));

    // Avoid repeated initialization on the fly.
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    DB::Database* database = db_access.get_database();
    DB::Scope* global_scope = database->get_global_scope();

    // Main tests in the global scope

    test_main( global_scope);

    test_resource_tag_tuple();

    // Tests with special context options in separate child scopes.

    // see also test_resources() for more test of the DEFAULT case
    test_resources_load( global_scope, MDL::DEFAULT);
    test_resources_load( global_scope, MDL::NOT_RESOLVED);
    test_resources_load( global_scope, MDL::NOT_LOADED);

    test_resources_factory( global_scope, MDL::NOT_RESOLVED);

    test_resource_maps( global_scope, MDL::DEFAULT);
    test_resource_maps( global_scope, MDL::NOT_RESOLVED);
    test_resource_maps( global_scope, MDL::NOT_LOADED);

    test_resource_color_spaces( global_scope, MDL::DEFAULT);
    test_resource_color_spaces( global_scope, MDL::NOT_RESOLVED);
    test_resource_color_spaces( global_scope, MDL::NOT_LOADED);

    test_resource_folding( global_scope, MDL::DEFAULT);
    test_resource_folding( global_scope, MDL::NOT_RESOLVED);
    test_resource_folding( global_scope, MDL::NOT_LOADED);

    test_resource_export( global_scope, "test_resource_export_texture", 1);
    test_resource_export( global_scope, "test_resource_export_texture_uvtile", 3);
    test_resource_export( global_scope, "test_resource_export_lightprofile", 1);
    test_resource_export( global_scope, "test_resource_export_bsdf_measurement", 1);

    test_multithreading( database, global_scope);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

