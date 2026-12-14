/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/image/image color spaces"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "i_image.h"
#include "i_image_mipmap.h"
#include "image_canvas_impl.h"
#include "image_color_space_impl.h"
#include "image_image_api_impl.h"

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/itile.h>

#include <base/system/main/access_module.h>
#include <base/data/serial/i_serial_buffer_serializer.h>
#include <base/lib/log/i_log_module.h>
#include <base/lib/plug/i_plug.h>

#include <prod/lib/neuray/test_shared.h>

using namespace MI;

namespace {

// Use a larger tolerance to account for mi::math::fast_pow/fast_pow4 instead of std::pow.
const mi::Float32 TRANSFER_APPROXIMATION_TOLERANCE = 2.0e-2f;

class Test_color_space final
  : public mi::base::Interface_implement<mi::neuraylib::IColor_space>
{
public:
    mi::Float32_2_struct get_red_primary() const final { return m_red_primary; }
    void set_red_primary( const mi::Float32_2_struct& value) final { m_red_primary = value; }

    mi::Float32_2_struct get_green_primary() const final { return m_green_primary; }
    void set_green_primary( const mi::Float32_2_struct& value) final { m_green_primary = value; }

    mi::Float32_2_struct get_blue_primary() const final { return m_blue_primary; }
    void set_blue_primary( const mi::Float32_2_struct& value) final { m_blue_primary = value; }

    mi::Float32_2_struct get_white_point() const final { return m_white_point; }
    void set_white_point( const mi::Float32_2_struct& value) final { m_white_point = value; }

    mi::Float32 get_gamma() const final { return m_gamma; }
    void set_gamma( mi::Float32 value) final { m_gamma = value; }

    mi::Float32 get_linear_bias() const final { return m_linear_bias; }
    void set_linear_bias( mi::Float32 value) final { m_linear_bias = value; }

    mi::Float32_2_struct get_adaptation_white_point() const final
    { return m_adaptation_white_point; }
    void set_adaptation_white_point( const mi::Float32_2_struct& value) final
    { m_adaptation_white_point = value; }

    const char* get_origin_identifier() const final
    { return m_has_origin_identifier ? m_origin_identifier.c_str() : nullptr; }

    void set_origin_identifier( const char* value) final
    {
        m_has_origin_identifier = value != nullptr;
        m_origin_identifier = value ? value : "";
    }

private:
    mi::Float32_2_struct m_red_primary{};
    mi::Float32_2_struct m_green_primary{};
    mi::Float32_2_struct m_blue_primary{};
    mi::Float32_2_struct m_white_point{};
    mi::Float32 m_gamma = 0.0f;
    mi::Float32 m_linear_bias = 0.0f;
    mi::Float32_2_struct m_adaptation_white_point{};
    bool m_has_origin_identifier = false;
    std::string m_origin_identifier;
};

mi::neuraylib::IColor_space* create_test_color_space( IMAGE::Image_api_impl& image_api)
{
    return image_api.create_color_space(
        { 0.1f, 0.2f },
        { 0.3f, 0.4f },
        { 0.5f, 0.6f },
        { 0.7f, 0.8f },
        1.8f,
        0.09f,
        { 0.7f, 0.8f },
        "::color_space::test");
}

} // namespace


MI_TEST_AUTO_FUNCTION( test_named_color_space_factory )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    MI_CHECK( !IMAGE::get_color_space_definition( static_cast<const char*>( nullptr)));
    MI_CHECK( !IMAGE::get_color_space_definition( "::color_space::invalid"));
    MI_CHECK( !image_module->create_color_space( static_cast<const char*>( nullptr)));
    MI_CHECK( !image_module->create_color_space( "::color_space::invalid"));

    const char* origin_identifiers[] = {
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP0,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_P3D65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC2020,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_ADOBERGB,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G24_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_P3D65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_ADOBERGB,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY
    };
    for( const char* origin_identifier: origin_identifiers) {
        const IMAGE::Color_space_definition* definition
            = IMAGE::get_color_space_definition( origin_identifier);
        MI_CHECK( definition);
        MI_CHECK_EQUAL_CSTR( definition->origin_identifier, origin_identifier);
        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            image_module->create_color_space( origin_identifier));
        MI_CHECK( color_space);
        MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), origin_identifier);
    }
}

MI_TEST_AUTO_FUNCTION( test_gamma_color_space_compatibility )
{
    IMAGE::Image_api_impl image_api( nullptr);

    IMAGE::Color_space_definition custom_gamma_definition
        = IMAGE::get_color_space_definition( 1.8f);
    MI_CHECK_EQUAL( custom_gamma_definition.gamma, 1.8f);
    MI_CHECK( !custom_gamma_definition.origin_identifier);

    MI_CHECK_EQUAL(
        IMAGE::project_to_gamma(
            IMAGE::COLOR_SPACE_GAMMA_METADATA, IMAGE::COLOR_SPACE_LINEAR_BIAS_NONE),
        IMAGE::COLOR_SPACE_GAMMA_DATA);

    MI_CHECK_EQUAL(
        IMAGE::project_to_gamma( 1.8f, IMAGE::COLOR_SPACE_LINEAR_BIAS_SRGB),
        IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);

    MI_CHECK_EQUAL( image_api.project_to_gamma( nullptr), IMAGE::COLOR_SPACE_GAMMA_DATA);

    mi::base::Handle<mi::neuraylib::IColor_space> legacy(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY));
    MI_CHECK( legacy);
    MI_CHECK_EQUAL( legacy->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_LEGACY);
    MI_CHECK_EQUAL_CSTR(
        legacy->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);
    MI_CHECK_EQUAL( image_api.project_to_gamma( legacy.get()), IMAGE::COLOR_SPACE_GAMMA_DATA);

    mi::base::Handle<mi::neuraylib::IColor_space> legacy_from_gamma(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_DATA));
    MI_CHECK( legacy_from_gamma);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( legacy.get(), legacy_from_gamma.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        legacy_from_gamma->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);

    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709));
    MI_CHECK( linear);
    MI_CHECK_EQUAL( linear->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_LINEAR);
    MI_CHECK_EQUAL_CSTR(
        linear->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
    MI_CHECK_EQUAL(
        image_api.project_to_gamma( linear.get()), IMAGE::COLOR_SPACE_GAMMA_LINEAR);

    mi::base::Handle<mi::neuraylib::IColor_space> linear_from_gamma(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_LINEAR));
    MI_CHECK( linear_from_gamma);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( linear.get(), linear_from_gamma.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        linear_from_gamma->get_origin_identifier(),
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);

    mi::base::Handle<mi::neuraylib::IColor_space> gamma22(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709));
    MI_CHECK( gamma22);
    MI_CHECK_EQUAL( gamma22->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_G22);
    MI_CHECK_EQUAL_CSTR(
        gamma22->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);
    MI_CHECK_EQUAL(
        image_api.project_to_gamma( gamma22.get()), IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);

    mi::base::Handle<mi::neuraylib::IColor_space> gamma22_from_gamma(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_G22));
    MI_CHECK( gamma22_from_gamma);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( gamma22.get(), gamma22_from_gamma.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        gamma22_from_gamma->get_origin_identifier(),
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);

    mi::base::Handle<mi::neuraylib::IColor_space> gamma18(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709));
    MI_CHECK( gamma18);
    MI_CHECK_EQUAL( gamma18->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_G18);
    MI_CHECK_EQUAL_CSTR(
        gamma18->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709);
    MI_CHECK_EQUAL( image_api.project_to_gamma( gamma18.get()), IMAGE::COLOR_SPACE_GAMMA_G18);

    mi::base::Handle<mi::neuraylib::IColor_space> gamma18_from_gamma(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_G18));
    MI_CHECK( gamma18_from_gamma);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( gamma18.get(), gamma18_from_gamma.get()), 0);
    MI_CHECK( !gamma18_from_gamma->get_origin_identifier());

    mi::base::Handle<mi::neuraylib::IColor_space> metadata(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA));
    MI_CHECK( metadata);
    MI_CHECK_EQUAL( metadata->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_METADATA);
    MI_CHECK_EQUAL_CSTR(
        metadata->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA);
    MI_CHECK_EQUAL( image_api.project_to_gamma( metadata.get()), IMAGE::COLOR_SPACE_GAMMA_DATA);

    mi::base::Handle<mi::neuraylib::IColor_space> data(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA));
    MI_CHECK( data);
    MI_CHECK_EQUAL( data->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_DATA);
    MI_CHECK_EQUAL_CSTR(
        data->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA);
    MI_CHECK_EQUAL( image_api.project_to_gamma( data.get()), IMAGE::COLOR_SPACE_GAMMA_DATA);
}

MI_TEST_AUTO_FUNCTION( test_color_space_interface )
{
    IMAGE::Image_api_impl image_api( nullptr);

    mi::base::Handle<mi::neuraylib::IColor_space> color_space(
        image_api.create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.8f,
            0.09f,
            { 0.9f, 1.0f },
            "::color_space::test"));
    MI_CHECK( color_space);

    MI_CHECK_EQUAL( color_space->get_red_primary().x, 0.1f);
    MI_CHECK_EQUAL( color_space->get_red_primary().y, 0.2f);
    MI_CHECK_EQUAL( color_space->get_green_primary().x, 0.3f);
    MI_CHECK_EQUAL( color_space->get_green_primary().y, 0.4f);
    MI_CHECK_EQUAL( color_space->get_blue_primary().x, 0.5f);
    MI_CHECK_EQUAL( color_space->get_blue_primary().y, 0.6f);
    MI_CHECK_EQUAL( color_space->get_white_point().x, 0.7f);
    MI_CHECK_EQUAL( color_space->get_white_point().y, 0.8f);
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().x, 0.9f);
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().y, 1.0f);
    MI_CHECK_EQUAL( color_space->get_gamma(), 1.8f);
    MI_CHECK_EQUAL( color_space->get_linear_bias(), 0.09f);
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), "::color_space::test");
    MI_CHECK_EQUAL(
        image_api.project_to_gamma( color_space.get()),
        IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);

    color_space->set_red_primary( { 1.1f, 1.2f });
    color_space->set_green_primary( { 1.3f, 1.4f });
    color_space->set_blue_primary( { 1.5f, 1.6f });
    color_space->set_white_point( { 1.7f, 1.8f });
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().x, 0.9f);
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().y, 1.0f);
    color_space->set_adaptation_white_point( { 0.3127f, 0.3290f });
    color_space->set_gamma( 2.2f);
    color_space->set_linear_bias( 0.055f);
    color_space->set_origin_identifier( "::color_space::modified");
    MI_CHECK_EQUAL( color_space->get_red_primary().x, 1.1f);
    MI_CHECK_EQUAL( color_space->get_red_primary().y, 1.2f);
    MI_CHECK_EQUAL( color_space->get_green_primary().x, 1.3f);
    MI_CHECK_EQUAL( color_space->get_green_primary().y, 1.4f);
    MI_CHECK_EQUAL( color_space->get_blue_primary().x, 1.5f);
    MI_CHECK_EQUAL( color_space->get_blue_primary().y, 1.6f);
    MI_CHECK_EQUAL( color_space->get_white_point().x, 1.7f);
    MI_CHECK_EQUAL( color_space->get_white_point().y, 1.8f);
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().x, 0.3127f);
    MI_CHECK_EQUAL( color_space->get_adaptation_white_point().y, 0.3290f);
    MI_CHECK_EQUAL( color_space->get_gamma(), 2.2f);
    MI_CHECK_EQUAL( color_space->get_linear_bias(), 0.055f);
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), "::color_space::modified");

    color_space->set_origin_identifier( nullptr);
    MI_CHECK( !color_space->get_origin_identifier());
}

MI_TEST_AUTO_FUNCTION( test_color_space_assignment_and_cloning )
{
    IMAGE::Image_api_impl image_api( nullptr);

    mi::base::Handle<mi::neuraylib::IColor_space> source(
        create_test_color_space( image_api));
    source->set_adaptation_white_point( { 0.9f, 1.0f });
    mi::base::Handle<mi::neuraylib::IColor_space> target(
        image_api.create_color_space( 1.0f));

    MI_CHECK_EQUAL( image_api.assign_color_space_from_to( nullptr, target.get()), -1);
    MI_CHECK_EQUAL( image_api.assign_color_space_from_to( source.get(), nullptr), -1);
    MI_CHECK_EQUAL( image_api.assign_color_space_from_to( source.get(), target.get()), 0);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), target.get()), 0);
    MI_CHECK_EQUAL_CSTR( target->get_origin_identifier(), "::color_space::test");
    MI_CHECK_EQUAL( image_api.assign_color_space_from_to( source.get(), source.get()), 0);
    MI_CHECK_EQUAL_CSTR( source->get_origin_identifier(), "::color_space::test");

    mi::base::Handle<mi::neuraylib::IColor_space> clone(
        image_api.clone_color_space( source.get()));
    MI_CHECK( clone);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), clone.get()), 0);
    MI_CHECK_EQUAL_CSTR( clone->get_origin_identifier(), "::color_space::test");
    clone->set_origin_identifier( "::color_space::other");
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), clone.get()), 0);
    clone->set_gamma( 2.2f);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), clone.get()), -1);
    MI_CHECK_EQUAL( source->get_gamma(), 1.8f);
    MI_CHECK_EQUAL_CSTR( source->get_origin_identifier(), "::color_space::test");
    MI_CHECK( !image_api.clone_color_space( nullptr));

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    mi::base::Handle<mi::neuraylib::IColor_space> module_clone(
        image_module->clone_color_space( source.get()));
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), module_clone.get()), 0);
    MI_CHECK_EQUAL( image_module->project_to_gamma( module_clone.get()),
        IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);
}

MI_TEST_AUTO_FUNCTION( test_color_space_comparison )
{
    IMAGE::Image_api_impl image_api( nullptr);
    mi::base::Handle<mi::neuraylib::IColor_space> source(
        create_test_color_space( image_api));
    mi::base::Handle<mi::neuraylib::IColor_space> target(
        image_api.clone_color_space( source.get()));

    MI_CHECK_EQUAL( image_api.compare_color_spaces( nullptr, nullptr), 0);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( nullptr, source.get()), -1);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), nullptr), +1);

    auto reset_target = [&]() {
        MI_CHECK_EQUAL( image_api.assign_color_space_from_to( source.get(), target.get()), 0);
    };
    auto check_less = [&]() {
        MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), target.get()), -1);
        MI_CHECK_EQUAL( image_api.compare_color_spaces( target.get(), source.get()), +1);
        reset_target();
    };

    target->set_red_primary( { 0.2f, 0.2f });
    check_less();
    target->set_red_primary( { 0.1f, 0.3f });
    check_less();
    target->set_green_primary( { 0.4f, 0.4f });
    check_less();
    target->set_green_primary( { 0.3f, 0.5f });
    check_less();
    target->set_blue_primary( { 0.6f, 0.6f });
    check_less();
    target->set_blue_primary( { 0.5f, 0.7f });
    check_less();
    target->set_white_point( { 0.8f, 0.8f });
    check_less();
    target->set_white_point( { 0.7f, 0.9f });
    check_less();
    target->set_gamma( 1.9f);
    check_less();
    target->set_linear_bias( 0.1f);
    check_less();
    target->set_adaptation_white_point( { 0.8f, 0.8f });
    check_less();
    target->set_adaptation_white_point( { 0.7f, 0.9f });
    check_less();

    target->set_gamma( 1.9f);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), target.get(), 0.09f), -1);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), target.get(), 0.11f), 0);
    MI_CHECK_EQUAL( image_api.compare_color_spaces( target.get(), source.get(), 0.11f), 0);
    reset_target();
}

MI_TEST_AUTO_FUNCTION( test_color_space_serialization )
{
    IMAGE::Image_api_impl image_api( nullptr);
    mi::base::Handle<mi::neuraylib::IColor_space> source(
        create_test_color_space( image_api));
    source->set_adaptation_white_point( { 0.3457f, 0.3585f });
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    SERIAL::Buffer_serializer serializer;
    image_module->serialize_color_space( &serializer, source.get());
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    mi::base::Handle<mi::neuraylib::IColor_space> deserialized(
        image_module->deserialize_color_space( &deserializer));
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), deserialized.get()), 0);
    MI_CHECK_EQUAL_CSTR( deserialized->get_origin_identifier(), "::color_space::test");
}

MI_TEST_AUTO_FUNCTION( test_color_space_formatting )
{
    IMAGE::Image_api_impl image_api( nullptr);
    mi::base::Handle<mi::neuraylib::IColor_space> source(
        create_test_color_space( image_api));
    source->set_adaptation_white_point( { 0.3127f, 0.3290f });

    std::string logged_color_space = IMAGE::log_color_space( source.get());
    MI_CHECK_EQUAL_CSTR( logged_color_space.c_str(), "::color_space::test");
    source->set_origin_identifier( nullptr);
    logged_color_space = IMAGE::log_color_space( source.get());
    MI_CHECK_EQUAL_CSTR(
        logged_color_space.c_str(),
        "0.1/0.2/0.3/0.4/0.5/0.6/0.7/0.8/1.8/0.09/0.3127/0.329");
    MI_CHECK( IMAGE::log_color_space( nullptr).empty());
    source->set_origin_identifier( "::color_space::test");

    mi::base::Handle<const mi::IString> dump(
        image_api.dump_color_space( source.get(), "example", 0));
    MI_CHECK_EQUAL_CSTR(
        dump->get_c_str(),
        "Color_space example = {\n"
        "    Float32<2> red_primary = (0.1, 0.2);\n"
        "    Float32<2> green_primary = (0.3, 0.4);\n"
        "    Float32<2> blue_primary = (0.5, 0.6);\n"
        "    Float32<2> white_point = (0.7, 0.8);\n"
        "    Float32 gamma = 1.8;\n"
        "    Float32 linear_bias = 0.09;\n"
        "    Float32<2> adaptation_white_point = (0.3127, 0.329);\n"
        "    String origin_identifier = \"::color_space::test\";\n"
        "}");

    MI_CHECK( !image_api.dump_color_space( nullptr, nullptr, 0));
}

MI_TEST_AUTO_FUNCTION( test_canvas_color_space )
{
    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        new IMAGE::Canvas_impl(
            IMAGE::PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr));
    mi::base::Handle<Test_color_space> source( new Test_color_space);
    source->set_red_primary( { 0.1f, 0.2f });
    source->set_green_primary( { 0.3f, 0.4f });
    source->set_blue_primary( { 0.5f, 0.6f });
    source->set_white_point( { 0.7f, 0.8f });
    source->set_gamma( 1.8f);
    source->set_linear_bias( 0.09f);
    source->set_origin_identifier( "::color_space::canvas");

    MI_CHECK_EQUAL( canvas->set_color_space( source.get()), 0);
    source->set_red_primary( { 1.0f, 1.0f });
    source->set_origin_identifier( "::color_space::modified");

    mi::base::Handle<const mi::neuraylib::IColor_space> color_space( canvas->get_color_space());
    MI_CHECK( color_space);
    MI_CHECK_EQUAL( color_space.get(), source.get());
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), "::color_space::modified");

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    SERIAL::Buffer_serializer serializer;
    image_module->serialize_canvas( &serializer, canvas.get());
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    canvas = image_module->deserialize_canvas( &deserializer);
    color_space = canvas->get_color_space();
    IMAGE::Image_api_impl image_api( image_module.get());
    MI_CHECK_EQUAL( image_api.compare_color_spaces( source.get(), color_space.get()), 0);
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), "::color_space::modified");

    MI_CHECK_EQUAL( canvas->set_color_space( nullptr), -1);
    color_space = canvas->get_color_space();
    MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), "::color_space::modified");

    mi::base::Handle<mi::neuraylib::ICanvas> default_ldr_canvas(
        new IMAGE::Canvas_impl(
            IMAGE::PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr));
    color_space = default_ldr_canvas->get_color_space();
    MI_CHECK_EQUAL_CSTR(
        color_space->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);

    mi::base::Handle<mi::neuraylib::ICanvas> default_hdr_canvas(
        new IMAGE::Canvas_impl(
            IMAGE::PT_COLOR, 1, 1, 1, false, /*color_space*/ nullptr));
    color_space = default_hdr_canvas->get_color_space();
    MI_CHECK_EQUAL_CSTR(
        color_space->get_origin_identifier(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
}

MI_TEST_AUTO_FUNCTION( test_canvas_color_space_propagation )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::ICanvas> source_canvas(
        new IMAGE::Canvas_impl(
            IMAGE::PT_RGBA, 4, 4, 1, false, /*color_space*/ nullptr));
    mi::base::Handle<mi::neuraylib::IColor_space> source_color_space(
        image_api.create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.8f,
            0.09f,
            { 0.7f, 0.8f },
            "::color_space::propagation"));
    MI_CHECK_EQUAL( source_canvas->set_color_space( source_color_space.get()), 0);

    auto check_color_space = [&]( const mi::neuraylib::ICanvas* canvas) {
        mi::base::Handle<const mi::neuraylib::IColor_space> color_space(
            canvas->get_color_space());
        MI_CHECK( color_space.get() != source_color_space.get());
        MI_CHECK_EQUAL(
            image_api.compare_color_spaces( source_color_space.get(), color_space.get()), 0);
        MI_CHECK_EQUAL_CSTR(
            color_space->get_origin_identifier(), "::color_space::propagation");
    };

    mi::base::Handle<mi::neuraylib::ICanvas> clone(
        image_module->clone_canvas( source_canvas.get()));
    check_color_space( clone.get());

    mi::base::Handle<mi::neuraylib::ICanvas> converted(
        image_module->convert_canvas( source_canvas.get(), IMAGE::PT_COLOR));
    check_color_space( converted.get());

    mi::base::Handle<mi::neuraylib::ICanvas> extracted(
        image_module->extract_channel( source_canvas.get(), "R"));
    check_color_space( extracted.get());

    std::vector<mi::base::Handle<mi::neuraylib::ICanvas>> levels;
    image_module->create_mipmap( levels, source_canvas.get(), 2.2f);
    MI_CHECK( !levels.empty());
    check_color_space( levels[0].get());

    levels.clear();
    image_module->create_mipmap( levels, source_canvas.get());
    MI_CHECK( !levels.empty());
    check_color_space( levels[0].get());

    mi::base::Handle<mi::neuraylib::ICanvas> dest_canvas(
        new IMAGE::Canvas_impl(
            IMAGE::PT_RGBA, 4, 4, 1, false, /*color_space*/ nullptr));
    mi::base::Handle<mi::neuraylib::IColor_space> dest_color_space(
        image_api.clone_color_space( source_color_space.get()));
    dest_color_space->set_origin_identifier( "::color_space::destination");
    MI_CHECK_EQUAL( dest_canvas->set_color_space( dest_color_space.get()), 0);
    MI_CHECK_EQUAL(
        image_module->copy_canvas_data( source_canvas.get(), dest_canvas.get()), 0);
    mi::base::Handle<const mi::neuraylib::IColor_space> result_color_space(
        dest_canvas->get_color_space());
    MI_CHECK_EQUAL( result_color_space.get(), dest_color_space.get());
    MI_CHECK_EQUAL_CSTR(
        result_color_space->get_origin_identifier(), "::color_space::destination");

    dest_color_space->set_gamma( 2.0f);
    MI_CHECK_EQUAL(
        image_module->copy_canvas_data( source_canvas.get(), dest_canvas.get()), -1);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_transfer_functions )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_LINEAR));
    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));
    MI_CHECK_EQUAL( srgb->get_linear_bias(), 0.055f);

    // Known sRGB values, including the exact breakpoint.
    mi::Float32 srgb_values[] = { 0.0f, 0.04045f, 0.5f, 1.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( srgb_values, 4, 1, 1, srgb.get(), linear.get()), 0);
    MI_CHECK_CLOSE( srgb_values[0], 0.0f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[1], 0.0031308f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[2], 0.21404114f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[3], 1.0f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( srgb_values, 4, 1, 1, linear.get(), srgb.get()), 0);
    MI_CHECK_CLOSE( srgb_values[0], 0.0f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[1], 0.04045f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[2], 0.5f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( srgb_values[3], 1.0f, TRANSFER_APPROXIMATION_TOLERANCE);

    // One- and two-channel data ignores differing primaries and white points, even with adaptation
    // enabled. Five pixels exercise both SIMD blocks and the scalar tail.
    mi::base::Handle<mi::neuraylib::IColor_space> linear_ap1(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1));
    mi::Float32 encoded[] = { 0.04045f, 0.5f, 1.0f, -0.2f, 0.5f };
    mi::Float32 decoded[] = { 0.0031308f, 0.21404114f, 1.0f, -0.2f / 12.92f, 0.21404114f };
    for( mi::Size channels: { 1, 2 }) {
        for( bool adapt: { false, true }) {
            std::vector<mi::Float32> pixels( 5 * channels);
            for( mi::Size i = 0; i < pixels.size(); ++i)
                pixels[i] = encoded[i % 5];
            MI_CHECK_EQUAL( image_module->convert_color_space(
                pixels.data(), 5, channels, channels, srgb.get(), linear_ap1.get(), adapt), 0);
            for( mi::Size i = 0; i < pixels.size(); ++i)
                MI_CHECK_CLOSE( pixels[i], decoded[i % 5], TRANSFER_APPROXIMATION_TOLERANCE);
        }
    }

    // Identical primaries and white points require transfer conversion only.
    mi::Float32 srgb_red[] = { 0.5f, 0.0f, 0.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( srgb_red, 1, 3, 3, srgb.get(), linear.get()), 0);
    MI_CHECK_CLOSE( srgb_red[0], 0.21404114f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL( srgb_red[1], 0.0f);
    MI_CHECK_EQUAL( srgb_red[2], 0.0f);

    // Transfer-only conversion does not require the shared gamut definition to be usable.
    mi::base::Handle<mi::neuraylib::IColor_space> malformed_srgb(
        image_api.clone_color_space( srgb.get()));
    mi::base::Handle<mi::neuraylib::IColor_space> malformed_linear(
        image_api.clone_color_space( linear.get()));
    malformed_srgb->set_green_primary( malformed_srgb->get_red_primary());
    malformed_linear->set_green_primary( malformed_linear->get_red_primary());
    mi::Float32 malformed_srgb_red[] = { 0.5f, 0.0f, 0.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space(
            malformed_srgb_red, 1, 3, 3, malformed_srgb.get(), malformed_linear.get()),
        0);
    MI_CHECK_CLOSE(
        malformed_srgb_red[0], 0.21404114f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL( malformed_srgb_red[1], 0.0f);
    MI_CHECK_EQUAL( malformed_srgb_red[2], 0.0f);

    // Unbiased gamma passes negative values through unchanged in both directions.
    mi::base::Handle<mi::neuraylib::IColor_space> gamma2( image_api.create_color_space( 2.0f));
    mi::Float32 gamma_values[] = { -0.5f, 0.5f, 1.25f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( gamma_values, 3, 1, 1, gamma2.get(), linear.get()), 0);
    MI_CHECK_EQUAL( gamma_values[0], -0.5f);
    MI_CHECK_CLOSE( gamma_values[1], 0.25f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( gamma_values[2], 1.5625f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( gamma_values, 3, 1, 1, linear.get(), gamma2.get()), 0);
    MI_CHECK_EQUAL( gamma_values[0], -0.5f);
    MI_CHECK_CLOSE( gamma_values[1], 0.5f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( gamma_values[2], 1.25f, TRANSFER_APPROXIMATION_TOLERANCE);

    // cs_g24_rec709 is a pure 2.4 power function on cs_linear_rec709, without the sRGB toe.
    mi::base::Handle<mi::neuraylib::IColor_space> g24(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G24_REC709));
    MI_CHECK_EQUAL( g24->get_gamma(), IMAGE::COLOR_SPACE_GAMMA_G24);
    MI_CHECK_EQUAL( g24->get_linear_bias(), IMAGE::COLOR_SPACE_LINEAR_BIAS_NONE);
    mi::Float32 g24_values[] = { -0.5f, 0.04045f, 0.5f, 1.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( g24_values, 4, 1, 1, g24.get(), linear.get()), 0);
    MI_CHECK_EQUAL( g24_values[0], -0.5f);
    MI_CHECK_CLOSE( g24_values[1], 0.00045353f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( g24_values[2], 0.18946457f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( g24_values[3], 1.0f, TRANSFER_APPROXIMATION_TOLERANCE);
    // Round-trips, and differs from the sRGB toe at the same encoded value.
    MI_CHECK_EQUAL(
        image_module->convert_color_space( g24_values, 4, 1, 1, linear.get(), g24.get()), 0);
    MI_CHECK_EQUAL( g24_values[0], -0.5f);
    MI_CHECK_CLOSE( g24_values[1], 0.04045f, TRANSFER_APPROXIMATION_TOLERANCE);

    // Rec.709 parameters exercise a generic NanoColor-style biased curve. They derive an encoded
    // breakpoint of 0.081 and a linear slope of approximately 4.51379.
    mi::base::Handle<mi::neuraylib::IColor_space> rec709_transfer(
        image_api.create_color_space(
            IMAGE::COLOR_SPACE_RED_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_GREEN_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_BLUE_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_WHITE_POINT_D65,
            1.0f / 0.45f,
            0.099f,
            IMAGE::COLOR_SPACE_WHITE_POINT_D65,
            "::test::rec709_transfer"));
    mi::Float32 rec709_values[] = { 0.0f, 0.04f, 0.081f, 0.5f, 1.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space(
            rec709_values, 5, 1, 1, rec709_transfer.get(), linear.get()), 0);
    const mi::Float32 rec709_expected[] = {
        0.0f, 0.00886174f, 0.01794502f, 0.2595894f, 1.0f };
    MI_CHECK_CLOSE_COLLECTIONS(
        rec709_values, rec709_values + 5,
        rec709_expected, rec709_expected + 5,
        TRANSFER_APPROXIMATION_TOLERANCE);

    // A generic positive bias follows the derived continuous toe and round-trips.
    mi::base::Handle<mi::neuraylib::IColor_space> biased(
        image_api.create_color_space(
            IMAGE::COLOR_SPACE_RED_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_GREEN_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_BLUE_PRIMARY_REC709,
            IMAGE::COLOR_SPACE_WHITE_POINT_D65,
            1.8f,
            0.09f,
            IMAGE::COLOR_SPACE_WHITE_POINT_D65,
            "::test::biased"));
    mi::Float32 biased_values[] = { -0.2f, 0.02f, 0.4f, 1.2f };
    const mi::Float32 biased_expected[] = { -0.2f, 0.02f, 0.4f, 1.2f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( biased_values, 4, 1, 1, biased.get(), linear.get()), 0);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( biased_values, 4, 1, 1, linear.get(), biased.get()), 0);
    MI_CHECK_CLOSE_COLLECTIONS(
        biased_values, biased_values + 4,
        biased_expected, biased_expected + 4,
        TRANSFER_APPROXIMATION_TOLERANCE);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_buffer_layout )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_LINEAR));
    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));

    // Two-channel data is transfer-only, and padding elements are untouched.
    mi::Float32 two_channel[] = { 0.04045f, 0.5f, 91.0f, 1.0f, -0.2f, 92.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( two_channel, 2, 2, 3, srgb.get(), linear.get()), 0);
    MI_CHECK_CLOSE( two_channel[0], 0.0031308f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( two_channel[1], 0.21404114f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL( two_channel[2], 91.0f);
    MI_CHECK_CLOSE( two_channel[3], 1.0f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( two_channel[4], -0.2f / 12.92f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL( two_channel[5], 92.0f);

    // Four pixels exercise the SIMD transpose path and preserve the fourth channel as padding.
    mi::Float32 padded_rgb[] = {
        0.1f, 0.2f, 0.3f, 91.0f,
        0.4f, 0.5f, 0.6f, 92.0f,
        0.7f, 0.8f, 0.9f, 93.0f,
        1.0f, 0.0f, 0.5f, 94.0f
    };
    mi::Float32 padded_rgb_before[16];
    std::copy( padded_rgb, padded_rgb + 16, padded_rgb_before);
    auto decode_srgb = []( mi::Float32 value) {
        return value <= 0.04045f
            ? value / 12.92f
            : std::pow( (value + 0.055f) / 1.055f, 2.4f);
    };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( padded_rgb, 4, 3, 4, srgb.get(), linear.get()), 0);
    for( mi::Size pixel = 0; pixel < 4; ++pixel) {
        for( mi::Size channel = 0; channel < 3; ++channel)
            MI_CHECK_CLOSE(
                padded_rgb[4 * pixel + channel],
                decode_srgb( padded_rgb_before[4 * pixel + channel]),
                TRANSFER_APPROXIMATION_TOLERANCE);
        MI_CHECK_EQUAL( padded_rgb[4 * pixel + 3], padded_rgb_before[4 * pixel + 3]);
    }
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_gamut_conversion )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    // cs_lin_rec2020 to cs_lin_rec709 tests primary conversion with no white-point adaptation
    mi::base::Handle<mi::neuraylib::IColor_space> rec2020(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC2020));
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709));
    mi::Float32 rec2020_pixels[] = { 1.0f, 0.0f, 0.0f, 93.0f, 0.0f, 1.0f, 0.0f, 94.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( rec2020_pixels, 2, 3, 4, rec2020.get(), linear.get()),
        0);
    MI_CHECK_CLOSE( rec2020_pixels[0], 1.66049f, 2.0e-4f);
    MI_CHECK_CLOSE( rec2020_pixels[1], -0.12455f, 2.0e-4f);
    MI_CHECK_CLOSE( rec2020_pixels[2], -0.01815f, 2.0e-4f);
    MI_CHECK_EQUAL( rec2020_pixels[3], 93.0f);
    MI_CHECK_CLOSE( rec2020_pixels[4], -0.58764f, 2.0e-4f);
    MI_CHECK_CLOSE( rec2020_pixels[5], 1.13290f, 2.0e-4f);
    MI_CHECK_CLOSE( rec2020_pixels[6], -0.10058f, 2.0e-4f);
    MI_CHECK_EQUAL( rec2020_pixels[7], 94.0f);

    // Four pixels exercise the combined decode, primary transform, and encode SIMD stages.
    mi::base::Handle<mi::neuraylib::IColor_space> gamma2_rec2020(
        image_api.clone_color_space( rec2020.get()));
    gamma2_rec2020->set_gamma( 2.0f);
    mi::base::Handle<mi::neuraylib::IColor_space> gamma2_rec709(
        image_api.create_color_space( 2.0f));
    mi::Float32 combined_pixels[] = {
        1.0f, 0.0f, 0.0f, 91.0f,
        1.0f, 0.0f, 0.0f, 92.0f,
        1.0f, 0.0f, 0.0f, 93.0f,
        1.0f, 0.0f, 0.0f, 94.0f
    };
    MI_CHECK_EQUAL(
        image_module->convert_color_space(
            combined_pixels, 4, 3, 4, gamma2_rec2020.get(), gamma2_rec709.get()),
        0);
    for( mi::Size pixel = 0; pixel < 4; ++pixel) {
        MI_CHECK_CLOSE(
            combined_pixels[4 * pixel], 1.28860f, TRANSFER_APPROXIMATION_TOLERANCE);
        MI_CHECK_CLOSE(
            combined_pixels[4 * pixel + 1], -0.12455f, TRANSFER_APPROXIMATION_TOLERANCE);
        MI_CHECK_CLOSE(
            combined_pixels[4 * pixel + 2], -0.01815f, TRANSFER_APPROXIMATION_TOLERANCE);
        MI_CHECK_EQUAL( combined_pixels[4 * pixel + 3], 91.0f + pixel);
    }

    // ACEScg (D60) to cs_lin_rec709 exercises Bradford white-point adaptation.
    mi::base::Handle<mi::neuraylib::IColor_space> acescg(
        image_api.create_color_space(
            { 0.713f, 0.293f },
            { 0.165f, 0.830f },
            { 0.128f, 0.044f },
            { 0.32168f, 0.33767f },
            1.0f,
            0.0f,
            { 0.32168f, 0.33767f },
            "::test::acescg"));
    mi::Float32 acescg_red[] = { 1.0f, 0.0f, 0.0f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( acescg_red, 1, 3, 3, acescg.get(), linear.get()), 0);
    MI_CHECK_CLOSE( acescg_red[0], 1.70505f, 3.0e-4f);
    MI_CHECK_CLOSE( acescg_red[1], -0.13026f, 3.0e-4f);
    MI_CHECK_CLOSE( acescg_red[2], -0.02400f, 3.0e-4f);

    // CIE XYZ primaries with illuminant E normalization yield an identity RGB-to-XYZ matrix.
    mi::base::Handle<mi::neuraylib::IColor_space> xyz(
        image_api.create_color_space(
            { 1.0f, 0.0f },
            { 0.0f, 1.0f },
            { 0.0f, 0.0f },
            IMAGE::COLOR_SPACE_WHITE_POINT_E,
            1.0f,
            0.0f,
            IMAGE::COLOR_SPACE_WHITE_POINT_D65,
            "::test::xyz"));
    mi::Float32 xyz_red[] = { 0.4123908f, 0.2126390f, 0.0193308f };
    MI_CHECK_EQUAL(
        image_module->convert_color_space( xyz_red, 1, 3, 3, xyz.get(), linear.get()), 0);
    MI_CHECK_CLOSE( xyz_red[0], 1.0f, 3.0e-5f);
    MI_CHECK_CLOSE( xyz_red[1], 0.0f, 3.0e-5f);
    MI_CHECK_CLOSE( xyz_red[2], 0.0f, 3.0e-5f);
}

// Reference values have been rounded to nine significant digits.
MI_TEST_AUTO_FUNCTION( test_convert_color_space_fixed_references )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    // Use a color space with an uncommon adaptation white point as hub, such that most conversions
    // involve chromatic adaptation. Its adaptation white point differs from lin_ciexyzd65's.
    mi::base::Handle<mi::neuraylib::IColor_space> hub(
        image_module->create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1));
    MI_CHECK( hub);
    mi::base::Handle<mi::neuraylib::IColor_space> special(
        image_module->create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65));
    MI_CHECK( special);
    MI_CHECK( mi::Float32_2( hub->get_adaptation_white_point())
        != mi::Float32_2( special->get_adaptation_white_point()));

    // Twelve distinct pixels cover multiple SIMD blocks, primaries/secondaries, mixed colors,
    // negative/HDR values, and both sides of the linear and encoded sRGB breakpoints.
    mi::Float32 inputs[][3] = {
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f },
        { 0.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 1.0f },
        { 1.0f, 1.0f, 0.0f },
        { 0.5f, 0.25f, 0.125f },
        { -0.25f, 0.5f, 2.0f },
        { 0.001f, 0.003f, 0.0032f },
        { 0.039f, 0.04045f, 0.041f },
    };

    constexpr mi::Size count = sizeof( inputs) / sizeof( inputs[0]);
    static_assert( count % 4 == 0, "Reference vectors must fill complete SIMD blocks");

    struct Reference {
        const char* origin_identifier;
        bool adapt_white_point;
        bool nonlinear; // If non-linear, a higher tolerance is used.
        mi::Float32 from_hub[count][3];
        mi::Float32 to_hub[count][3];
    };

    Reference references[] = {
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 1.0f, 0.0f, 0.0f },
            { 0.0f, 1.0f, 0.0f },
            { 0.0f, 0.0f, 1.0f },
            { 0.0f, 1.0f, 1.0f },
            { 1.0f, 0.0f, 1.0f },
            { 1.0f, 1.0f, 0.0f },
            { 0.5f, 0.25f, 0.125f },
            { -0.25f, 0.5f, 2.0f },
            { 0.00100000005f, 0.00300000003f, 0.00319999992f },
            { 0.0390000008f, 0.0404499993f, 0.0410000011f },
          },
          { // cs_lin_ap1 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 1.0f, 0.0f, 0.0f },
            { 0.0f, 1.0f, 0.0f },
            { 0.0f, 0.0f, 1.0f },
            { 0.0f, 1.0f, 1.0f },
            { 1.0f, 0.0f, 1.0f },
            { 1.0f, 1.0f, 0.0f },
            { 0.5f, 0.25f, 0.125f },
            { -0.25f, 0.5f, 2.0f },
            { 0.00100000005f, 0.00300000003f, 0.00319999992f },
            { 0.0390000008f, 0.0404499993f, 0.0410000011f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP0,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_ap0
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 0.695452213f, 0.0447946191f, -0.00552586745f },
            { 0.140678704f, 0.859671116f, 0.00402522366f },
            { 0.163869053f, 0.0955343172f, 1.00150061f },
            { 0.304547727f, 0.955205441f, 1.00552583f },
            { 0.859321356f, 0.140328974f, 0.995974779f },
            { 0.836130917f, 0.904465854f, -0.00150064356f },
            { 0.40337944f, 0.249256894f, 0.123430952f },
            { 0.22421439f, 0.609705567f, 2.00639534f },
            { 0.00164186931f, 0.00292951777f, 0.00321135204f },
            { 0.0395317264f, 0.0404375903f, 0.0410088338f },
          },
          { // cs_lin_ap0 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 1.45143938f, -0.0765537769f, 0.00831612758f },
            { -0.236510754f, 1.17622983f, -0.00603246223f },
            { -0.214928567f, -0.0996759161f, 0.997716308f },
            { -0.451439321f, 1.07655382f, 0.9916839f },
            { 1.23651075f, -0.176229686f, 1.00603247f },
            { 1.21492851f, 1.09967589f, 0.00228366535f },
            { 0.639725924f, 0.243321046f, 0.127364501f },
            { -0.910972357f, 0.407901525f, 1.99033737f },
            { 0.0000541356276f, 0.00313317263f, 0.00318291108f },
            { 0.0382272005f, 0.0405061804f, 0.0409866907f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_rec709
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 1.70505095f, -0.130256414f, -0.0240033772f },
            { -0.621792138f, 1.14080477f, -0.128968894f },
            { -0.0832589269f, -0.0105483122f, 1.15297222f },
            { -0.705051124f, 1.13025641f, 1.02400339f },
            { 1.62179208f, -0.140804693f, 1.12896883f },
            { 1.08325875f, 1.01054847f, -0.152972281f },
            { 0.686670065f, 0.218754455f, 0.0998776183f },
            { -0.903676629f, 0.5818699f, 2.2474606f },
            { -0.000426754472f, 0.00325840339f, 0.00327860098f },
            { 0.0379318818f, 0.0406330675f, 0.0411189348f },
          },
          { // cs_lin_rec709 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 0.99999994f },
            { 0.61309737f, 0.0701937526f, 0.0206156f },
            { 0.339523166f, 0.916353881f, 0.109569728f },
            { 0.0473794639f, 0.0134523977f, 0.869814634f },
            { 0.386902601f, 0.929806292f, 0.979384422f },
            { 0.660476804f, 0.0836461484f, 0.890430212f },
            { 0.952620566f, 0.986547589f, 0.130185321f },
            { 0.397351861f, 0.265866905f, 0.14642705f },
            { 0.111246169f, 0.46753332f, 1.78926027f },
            { 0.00178328087f, 0.00286230328f, 0.00313273165f },
            { 0.0395870693f, 0.040355619f, 0.0408985093f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709,
          /*adapt_white_point*/ false,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_rec709 without white-point adaptation
            { 0.0f, 0.0f, 0.0f },
            { 1.04710302f, 0.994543145f, 0.915318301f },
            { 1.73125382f, -0.131618929f, -0.0245682526f },
            { -0.604043087f, 1.13484151f, -0.125750404f },
            { -0.080107709f, -0.00867943255f, 1.06563696f },
            { -0.684150796f, 1.12616207f, 0.939886553f },
            { 1.65114611f, -0.140298361f, 1.04106871f },
            { 1.12721073f, 1.00322258f, -0.150318657f },
            { 0.704602674f, 0.216815983f, 0.0894828924f },
            { -0.895050416f, 0.582966620f, 2.07454078f },
            { -0.000337220111f, 0.00324513140f, 0.00300821880f },
            { 0.0398009400f, 0.0404153440f, 0.0376463496f },
          },
          { // cs_lin_rec709 -> cs_lin_ap1 without white-point adaptation
            { 0.0f, 0.0f, 0.0f },
            { 0.977436957f, 1.00279792f, 1.07927578f },
            { 0.603106811f, 0.0701179610f, 0.0221788877f },
            { 0.326334529f, 0.919916384f, 0.116078300f },
            { 0.0479956171f, 0.0127635789f, 0.941018596f },
            { 0.374330146f, 0.932679963f, 1.05709690f },
            { 0.651102428f, 0.0828815399f, 0.963197484f },
            { 0.929441340f, 0.990034345f, 0.138257188f },
            { 0.389136490f, 0.266633524f, 0.157736343f },
            { 0.108381796f, 0.467955860f, 1.93453162f },
            { 0.00173569637f, 0.00287071057f, 0.00338167329f },
            { 0.0386892176f, 0.0404685250f, 0.0441421063f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_P3D65,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_p3d65
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.00000012f, 1.0f },
            { 1.37921393f, -0.0693347529f, -0.00215902412f },
            { -0.308864087f, 1.08229661f, -0.0454593338f },
            { -0.0703499913f, -0.0129618719f, 1.04761827f },
            { -0.379214108f, 1.06933475f, 1.002159f },
            { 1.308864f, -0.0822966397f, 1.04545927f },
            { 1.07034993f, 1.01296198f, -0.0476183593f },
            { 0.603597164f, 0.234286591f, 0.118507944f },
            { -0.639935493f, 0.532558322f, 2.07304645f },
            { 0.000227501383f, 0.0031360779f, 0.00321384147f },
            { 0.0384114459f, 0.0405434109f, 0.0410293154f },
          },
          { // cs_lin_p3d65 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 0.735798001f, 0.047179848f, 0.00356367277f },
            { 0.212166443f, 0.93804574f, 0.0411418974f },
            { 0.0520355701f, 0.0147744007f, 0.95529443f },
            { 0.264202029f, 0.952820241f, 0.996436357f },
            { 0.787833571f, 0.0619542636f, 0.958858073f },
            { 0.947964251f, 0.985225618f, 0.0447055697f },
            { 0.427445024f, 0.259948134f, 0.131479114f },
            { 0.0262048244f, 0.486776769f, 1.930269f },
            { 0.00153881137f, 0.00290859514f, 0.00318393158f },
            { 0.0394117087f, 0.0403897129f, 0.0409702472f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC2020,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_rec2020
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.00000012f, 0.99999994f },
            { 1.02582467f, -0.00223426661f, -0.00501336483f },
            { -0.0200532004f, 1.00458658f, -0.0252900701f },
            { -0.00577154756f, -0.00235213526f, 1.03030348f },
            { -0.0258247554f, 1.00223434f, 1.00501347f },
            { 1.02005303f, -0.00458637066f, 1.02529001f },
            { 1.00577152f, 1.00235236f, -0.0303034354f },
            { 0.507177532f, 0.249735445f, 0.119958721f },
            { -0.278025836f, 0.498147577f, 2.04921508f },
            { 0.000947196153f, 0.00300399843f, 0.00321608712f },
            { 0.0389593802f, 0.0404519476f, 0.0410239324f },
          },
          { // cs_lin_rec2020 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 0.974894941f, 0.00217956305f, 0.0047972505f },
            { 0.019599095f, 0.995535433f, 0.0245320145f },
            { 0.00550588965f, 0.00228497759f, 0.97067076f },
            { 0.0251049697f, 0.997820437f, 0.99520278f },
            { 0.98040086f, 0.00446448848f, 0.97546798f },
            { 0.994494081f, 0.997714937f, 0.0293292664f },
            { 0.493035555f, 0.250259221f, 0.129865482f },
            { -0.222912401f, 0.501792848f, 1.95240831f },
            { 0.00105131092f, 0.00299609848f, 0.00318453973f },
            { 0.0390394256f, 0.0404480994f, 0.0409769155f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_ADOBERGB,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_adobergb
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 1.18221879f, -0.130256414f, -0.02837695f },
            { -0.119673386f, 1.14080477f, -0.0767026246f },
            { -0.0625454783f, -0.0105483122f, 1.10507965f },
            { -0.182218939f, 1.13025641f, 1.02837694f },
            { 1.11967337f, -0.140804693f, 1.07670271f },
            { 1.06254542f, 1.01054847f, -0.105079591f },
            { 0.55337292f, 0.218754455f, 0.104770809f },
            { -0.480482399f, 0.5818699f, 2.17890191f },
            { 0.00062305294f, 0.00325840339f, 0.00327776955f },
            { 0.0387013815f, 0.0406330675f, 0.0410989374f },
          },
          { // cs_lin_adobergb -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 0.857328236f, 0.0981558338f, 0.0288279429f },
            { 0.0932583064f, 0.887814283f, 0.0640171841f },
            { 0.0494133979f, 0.0140298922f, 0.907154858f },
            { 0.142671674f, 0.901844203f, 0.971172094f },
            { 0.906741619f, 0.112185687f, 0.935982883f },
            { 0.950586557f, 0.985970259f, 0.092845127f },
            { 0.458155364f, 0.272785246f, 0.143812627f },
            { -0.0688761175f, 0.447427928f, 1.83911145f },
            { 0.00129522616f, 0.00280649448f, 0.00312377512f },
            { 0.0392340496f, 0.0403154008f, 0.0409071371f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65,
          /*adapt_white_point*/ true,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_ciexyzd65
            { 0.0f, 0.0f, 0.0f },
            { 0.950455904f, 1.0f, 1.08905792f },
            { 0.652237535f, 0.267672211f, -0.00538182864f },
            { 0.12823613f, 0.67433995f, 0.00136906852f },
            { 0.169982255f, 0.0579878315f, 1.09307063f },
            { 0.298218369f, 0.732327759f, 1.09443974f },
            { 0.822219789f, 0.32566005f, 1.0876888f },
            { 0.78047365f, 0.942012191f, -0.00401276024f },
            { 0.379425585f, 0.309669584f, 0.134285182f },
            { 0.241023183f, 0.386227608f, 2.18817115f },
            { 0.0015808891f, 0.00247625331f, 0.00349655142f },
            { 0.0375936888f, 0.0400937684f, 0.0446613804f },
          },
          { // cs_lin_ciexyzd65 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.10378039f, 0.965763986f, 0.919078946f },
            { 1.66058528f, -0.659926116f, 0.00900259241f },
            { -0.315295547f, 1.60839152f, -0.00356689189f },
            { -0.241509318f, 0.0172986034f, 0.913643241f },
            { -0.556804895f, 1.6256901f, 0.91007632f },
            { 1.41907597f, -0.642627537f, 0.922645807f },
            { 1.34528971f, 0.948465407f, 0.00543570053f },
            { 0.721280098f, 0.074297145f, 0.11781498f },
            { -1.05581272f, 1.00377452f, 1.82325244f },
            { -0.0000581310596f, 0.00422060397f, 0.00292196032f },
            { 0.0421072468f, 0.0400315598f, 0.0376661941f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65,
          /*adapt_white_point*/ false,
          /*nonlinear*/ false,
          { // cs_lin_ap1 -> cs_lin_ciexyzd65 without white-point adaptation
            { 0.0f, 0.0f, 0.0f },
            { 0.952646106f, 1.0f, 1.00882516f },
            { 0.662454206f, 0.272228739f, -0.00557464976f },
            { 0.134004210f, 0.674081745f, 0.00406073340f },
            { 0.156187690f, 0.0536895156f, 1.01033908f },
            { 0.290191900f, 0.727771261f, 1.01439981f },
            { 0.818641896f, 0.325918255f, 1.00476443f },
            { 0.796458416f, 0.946310484f, -0.00151391636f },
            { 0.384251617f, 0.311345995f, 0.124520243f },
            { 0.213763933f, 0.376362719f, 2.02410219f },
            { 0.00156426744f, 0.00246628042f, 0.00323969261f },
            { 0.0376598796f, 0.0400847975f, 0.0413707476f },
          },
          { // cs_lin_ciexyzd65 -> cs_lin_ap1 without white-point adaptation
            { 0.0f, 0.0f, 0.0f },
            { 1.07979533f, 0.968425100f, 0.991832331f },
            { 1.64102333f, -0.663662914f, 0.0117218949f },
            { -0.324803304f, 1.61533166f, -0.00828444235f },
            { -0.236424698f, 0.0167563581f, 0.988394878f },
            { -0.561228001f, 1.63208801f, 0.980110436f },
            { 1.40459863f, -0.646906556f, 1.00011677f },
            { 1.31622003f, 0.951668742f, 0.00343745253f },
            { 0.709757753f, 0.0740960016f, 0.127339197f },
            { -1.04550688f, 1.00709427f, 1.96971706f },
            { -0.0000899456104f, 0.00423595240f, 0.00314973218f },
            { 0.0411682037f, 0.0401443225f, 0.0406462382f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_srgb_rec709
            { 0.0f, 0.0f, 0.0f },
            { 0.999999821f, 0.99999994f, 0.99999994f },
            { 1.26267922f, -1.68333149f, -0.310200751f },
            { -8.03555202f, 1.0595268f, -1.6666925f },
            { -1.07597291f, -0.136318088f, 1.06446445f },
            { -9.11152649f, 1.0552212f, 1.0104785f },
            { 1.23547745f, -1.8196491f, 1.05469406f },
            { 1.03574741f, 1.00462282f, -1.97689342f },
            { 0.847050428f, 0.505059898f, 0.348984033f },
            { -11.6784058f, 0.786905289f, 1.42339611f },
            { -0.00551503897f, 0.0420520008f, 0.0423022136f },
            { 0.214880139f, 0.222727537f, 0.224106461f },
          },
          { // cs_srgb_rec709 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 0.99999994f },
            { 0.61309737f, 0.0701937526f, 0.0206156f },
            { 0.339523166f, 0.916353881f, 0.109569728f },
            { 0.0473794639f, 0.0134523977f, 0.869814634f },
            { 0.386902601f, 0.929806292f, 0.979384422f },
            { 0.660476804f, 0.0836461484f, 0.890430212f },
            { 0.952620566f, 0.986547589f, 0.130185321f },
            { 0.14918156f, 0.0618378855f, 0.0224687979f },
            { 0.295522213f, 0.261420667f, 4.33198261f },
            { 0.000137990544f, 0.000221485403f, 0.000242411203f },
            { 0.00306359748f, 0.00312346057f, 0.00316629f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G24_REC709,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_g24_rec709
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 1.0f },
            { 1.24898505f, -0.130256414f, -0.0240033772f },
            { -0.621792138f, 1.05642354f, -0.128968894f },
            { -0.0832589269f, -0.0105483122f, 1.0611037f },
            { -0.705051124f, 1.05234241f, 1.00993228f },
            { 1.22320139f, -0.140804693f, 1.05184269f },
            { 1.03388381f, 1.00438178f, -0.152972281f },
            { 0.855024159f, 0.53086251f, 0.382923275f },
            { -0.903676629f, 0.798014522f, 1.40132332f },
            { -0.000426754472f, 0.0919924229f, 0.0922295898f },
            { 0.255810589f, 0.263248861f, 0.264555901f },
          },
          { // cs_g24_rec709 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 0.99999994f },
            { 0.61309737f, 0.0701937526f, 0.0206156f },
            { 0.339523166f, 0.916353881f, 0.109569728f },
            { 0.0473794639f, 0.0134523977f, 0.869814634f },
            { 0.386902601f, 0.929806292f, 0.979384422f },
            { 0.660476804f, 0.0836461484f, 0.890430212f },
            { 0.952620566f, 0.986547589f, 0.130185321f },
            { 0.12867026f, 0.046284914f, 0.0137548912f },
            { 0.161123514f, 0.227070332f, 4.60651493f },
            { 0.000000386630063f, 0.000000825790949f, 0.000000992781679f },
            { 0.000430911634f, 0.000451058819f, 0.000465739897f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_g22_rec709
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 1.0f },
            { 1.2744863f, -0.130256414f, -0.0240033772f },
            { -0.621792138f, 1.06170809f, -0.128968894f },
            { -0.0832589269f, -0.0105483122f, 1.06684041f },
            { -0.705051124f, 1.05723453f, 1.01084006f },
            { 1.24581158f, -0.140804693f, 1.056687f },
            { 1.03702056f, 1.00478101f, -0.152972281f },
            { 0.842935979f, 0.501164615f, 0.350923806f },
            { -0.903676629f, 0.781812608f, 1.44497395f },
            { -0.000426754472f, 0.0740538612f, 0.0742621571f },
            { 0.225991935f, 0.233169943f, 0.234433159f },
          },
          { // cs_g22_rec709 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 0.99999994f },
            { 0.61309737f, 0.0701937526f, 0.0206156f },
            { 0.339523166f, 0.916353881f, 0.109569728f },
            { 0.0473794639f, 0.0134523977f, 0.869814634f },
            { 0.386902601f, 0.929806292f, 0.979384422f },
            { 0.660476804f, 0.0836461484f, 0.890430212f },
            { 0.952620566f, 0.986547589f, 0.130185321f },
            { 0.150003374f, 0.0588196255f, 0.0186432451f },
            { 0.138317466f, 0.243695647f, 4.01531124f },
            { 0.00000126396253f, 0.00000264195091f, 0.00000313704754f },
            { 0.000821905327f, 0.000857114559f, 0.00088265771f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_g18_rec709
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 1.0f },
            { 1.34506416f, -0.130256414f, -0.0240033772f },
            { -0.621792138f, 1.07593012f, -0.128968894f },
            { -0.0832589269f, -0.0105483122f, 1.08229041f },
            { -0.705051124f, 1.07039177f, 1.01326489f },
            { 1.30816936f, -0.140804693f, 1.06971419f },
            { 1.04543173f, 1.00584662f, -0.152972281f },
            { 0.811529875f, 0.429842532f, 0.278066695f },
            { -0.903676629f, 0.740197659f, 1.56813884f },
            { -0.000426754472f, 0.0415275171f, 0.0416703261f },
            { 0.162389502f, 0.168715626f, 0.169833437f },
          },
          { // cs_g18_rec709 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 0.99999994f },
            { 0.61309737f, 0.0701937526f, 0.0206156f },
            { 0.339523166f, 0.916353881f, 0.109569728f },
            { 0.0473794639f, 0.0134523977f, 0.869814634f },
            { 0.386902601f, 0.929806292f, 0.979384422f },
            { 0.660476804f, 0.0836461484f, 0.890430212f },
            { 0.952620566f, 0.986547589f, 0.130185321f },
            { 0.205188304f, 0.096047461f, 0.035556294f },
            { 0.109212995f, 0.292449057f, 3.05518198f },
            { 0.0000137367288f, 0.0000270701566f, 0.0000313328892f },
            { 0.00299025024f, 0.00309495744f, 0.00317024789f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_AP1,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_srgb_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999821f, 0.99999994f, 0.99999994f },
            { 0.999999821f, 0.00000044118292f, -0.00000000601784f },
            { -0.00000001203568f, 0.99999994f, 0.0f },
            { 0.0f, 0.0000000722140783f, 0.99999994f },
            { -0.000000770283521f, 0.99999994f, 0.99999994f },
            { 0.99999994f, 0.000000505498576f, 0.99999994f },
            { 0.99999994f, 0.99999994f, -0.00000000601784f },
            { 0.735356927f, 0.537098765f, 0.388572842f },
            { -3.23080325f, 0.735356927f, 1.35325599f },
            { 0.012923209f, 0.0387696438f, 0.0413233638f },
            { 0.218021005f, 0.22220546f, 0.223769784f },
          },
          { // cs_srgb_ap1 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 0.999999881f, 0.0000000341387931f, -0.000000000465661287f },
            { -0.000000000931322575f, 1.0f, 0.0f },
            { 0.0f, 0.00000000558793545f, 1.0f },
            { -0.0000000596046448f, 1.0f, 1.00000012f },
            { 1.0f, 0.0000000391155481f, 0.99999994f },
            { 0.99999994f, 1.00000012f, -0.000000000465661287f },
            { 0.214041144f, 0.0508760847f, 0.0143498778f },
            { -0.0193451643f, 0.214041114f, 4.95384741f },
            { 0.0000773801294f, 0.000232140403f, 0.000247616408f },
            { 0.00301782507f, 0.00313080684f, 0.00317427819f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_AP1,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_g22_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 1.0f },
            { 0.99999994f, 0.00040366585f, -0.000000000465661287f },
            { -0.000000000931322575f, 1.0f, 0.0f },
            { 0.0f, 0.000177317153f, 1.0f },
            { -0.0000000596046448f, 1.0f, 1.0f },
            { 1.0f, 0.000429423904f, 1.0f },
            { 1.0f, 1.0f, -0.000000000465661287f },
            { 0.729740083f, 0.532520592f, 0.388601571f },
            { -0.25f, 0.729740083f, 1.37035096f },
            { 0.0432876125f, 0.0713242143f, 0.0734475479f },
            { 0.228862628f, 0.232691854f, 0.23412469f },
          },
          { // cs_g22_ap1 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 0.999999881f, 0.0000000341387931f, -0.000000000465661287f },
            { -0.000000000931322575f, 1.0f, 0.0f },
            { 0.0f, 0.00000000558793545f, 1.0f },
            { -0.0000000596046448f, 1.0f, 1.00000012f },
            { 1.0f, 0.0000000391155481f, 0.99999994f },
            { 0.99999994f, 1.00000012f, -0.000000000465661287f },
            { 0.217637613f, 0.0473661497f, 0.010308654f },
            { -0.25f, 0.217637658f, 4.5947938f },
            { 0.000000251188737f, 0.00000281622033f, 0.00000324586017f },
            { 0.000794954132f, 0.000861431414f, 0.00088741025f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_P3D65,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_srgb_p3d65
            { 0.0f, 0.0f, 0.0f },
            { 0.999999821f, 0.99999994f, 0.99999994f },
            { 1.15123606f, -0.896027803f, -0.0279015284f },
            { -3.99151659f, 1.03534377f, -0.587480664f },
            { -0.909147918f, -0.167509034f, 1.0206486f },
            { -4.90066481f, 1.02988362f, 1.00094855f },
            { 1.1252079f, -1.063537f, 1.01972437f },
            { 1.03031266f, 1.00567639f, -0.615382195f },
            { 0.799864113f, 0.52129811f, 0.378824323f },
            { -8.27002335f, 0.756407022f, 1.37446284f },
            { 0.00294004893f, 0.0405169204f, 0.0414967462f },
            { 0.216296613f, 0.222472042f, 0.223852813f },
          },
          { // cs_srgb_p3d65 -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 0.999999881f, 1.0f, 1.0f },
            { 0.735798001f, 0.047179848f, 0.00356367277f },
            { 0.212166443f, 0.93804574f, 0.0411418974f },
            { 0.0520355701f, 0.0147744007f, 0.95529443f },
            { 0.264202029f, 0.952820241f, 0.996436357f },
            { 0.787833571f, 0.0619542636f, 0.958858073f },
            { 0.947964251f, 0.985225618f, 0.0447055697f },
            { 0.169031933f, 0.0580345504f, 0.0165642686f },
            { 0.288954616f, 0.273057908f, 4.74111986f },
            { 0.000119073447f, 0.000225067473f, 0.000246373063f },
            { 0.00304993708f, 0.00312611856f, 0.00317193242f },
          } },
        { IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_ADOBERGB,
          /*adapt_white_point*/ true,
          /*nonlinear*/ true,
          { // cs_lin_ap1 -> cs_g22_adobergb
            { 0.0f, 0.0f, 0.0f },
            { 0.99999994f, 1.0f, 1.0f },
            { 1.07908642f, -0.130256414f, -0.02837695f },
            { -0.119673386f, 1.06173074f, -0.0767026246f },
            { -0.0625454783f, -0.0105483122f, 1.04648101f },
            { -0.182218939f, 1.05725551f, 1.01280475f },
            { 1.0527426f, -0.140804693f, 1.0341754f },
            { 1.02796984f, 1.0047828f, -0.105079591f },
            { 0.764096916f, 0.501041651f, 0.358506024f },
            { -0.480482399f, 0.781744242f, 1.42494798f },
            { 0.0348697044f, 0.0739854053f, 0.0741850287f },
            { 0.227944657f, 0.233049363f, 0.234260544f },
          },
          { // cs_g22_adobergb -> cs_lin_ap1
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 1.0f, 1.0f },
            { 0.857328236f, 0.0981558338f, 0.0288279429f },
            { 0.0932583064f, 0.887814283f, 0.0640171841f },
            { 0.0494133979f, 0.0140298922f, 0.907154858f },
            { 0.142671674f, 0.901844203f, 0.971172094f },
            { 0.906741619f, 0.112185687f, 0.935982883f },
            { 0.950586557f, 0.985970259f, 0.092845127f },
            { 0.19162026f, 0.0636167452f, 0.0186797269f },
            { 0.0328968763f, 0.233217061f, 4.17266655f },
            { 0.000000641457518f, 0.00000258218756f, 0.00000314613044f },
            { 0.000807763136f, 0.000857418985f, 0.000885289977f },
          } },
    };

    for( const auto& reference: references) {

        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            image_module->create_color_space( reference.origin_identifier));
        MI_CHECK( color_space);

        mi::Float32 tolerance = reference.nonlinear ? TRANSFER_APPROXIMATION_TOLERANCE : 3.0e-5f;

        for( bool reverse: { false, true }) {

            const auto* source      = reverse ? color_space.get() : hub.get();
            const auto* destination = reverse ? hub.get() : color_space.get();
            const auto& expected    = reverse ? reference.to_hub : reference.from_hub;

            for( mi::Size stride: { 3, 4, 5 }) {
                for( bool scalar: { false, true }) {

                    // Context string for test failures.
                    std::string context = std::string( reference.origin_identifier)
                        + (reverse ? " -> cs_lin_ap1" : " <- cs_lin_ap1")
                        + (reference.adapt_white_point ? ", adapted" : ", unadapted")
                        + ", stride=" + std::to_string( stride)
                        + (scalar ? ", scalar" : ", simd");

                    // Prepare test data.
                    std::vector<mi::Float32> pixels( count * stride);
                    for( mi::Size pixel = 0; pixel < count; ++pixel) {
                        for( mi::Size channel = 0; channel < stride; ++channel)
                            pixels[pixel * stride + channel] = channel < 3
                                ? inputs[pixel][channel]
                                : mi::Float32( 100 + pixel * stride + channel);
                    }

                    if( scalar) {
                        // Transforming each pixel one by one disables SIMD path.
                        for( mi::Size pixel = 0; pixel < count; ++pixel)
                            MI_CHECK_EQUAL_MSG( image_module->convert_color_space(
                                pixels.data() + pixel * stride, 1, 3, stride, source, destination,
                                reference.adapt_white_point),
                                0, context + ", pixel=" + std::to_string( pixel));
                    } else {
                        // Stride 4 uses the SIMD transpose path, whereas strides 3 and 5 use the
                        // general gather/scatter path.
                        MI_CHECK_EQUAL_MSG( image_module->convert_color_space(
                            pixels.data(), count, 3, stride, source, destination,
                            reference.adapt_white_point), 0, context);
                    }

                    // Compare results against reference results.
                    for( mi::Size pixel = 0; pixel < count; ++pixel) {
                        for( mi::Size channel = 0; channel < stride; ++channel) {

                            mi::Float32 actual = pixels[pixel * stride + channel];
                            std::string location = context + ", pixel=" + std::to_string( pixel)
                                + ", channel=" + std::to_string( channel);

                            if( channel < 3) {
                                mi::Float32 value = expected[pixel][channel];
                                mi::Float32 bound = tolerance * std::max( 1.0f, std::abs( value));
                                MI_CHECK_MSG( std::abs( actual - value) <= bound,
                                    location + ", actual=" + std::to_string( actual)
                                    + ", expected=" + std::to_string( value)
                                    + ", tolerance=" + std::to_string( bound));
                            } else {
                                MI_CHECK_EQUAL_MSG( actual,
                                    mi::Float32( 100 + pixel * stride + channel), location);
                            }
                        }
                    }

                } // scalar
            } // stride
        } // reverse
    } // reference
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_independent_white_points )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());
    mi::base::Handle<mi::neuraylib::IColor_space> xyz_d65(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65));
    mi::base::Handle<mi::neuraylib::IColor_space> xyz_e(
        image_api.clone_color_space( xyz_d65.get()));
    xyz_e->set_origin_identifier( nullptr);
    xyz_e->set_adaptation_white_point( IMAGE::COLOR_SPACE_WHITE_POINT_E);

    const mi::Float32 d65_xyz[] = { 0.95045593f, 1.0f, 1.08905775f };
    for( mi::Size stride: { 3, 4 }) {
        for( bool adapt: { false, true }) {
            mi::Float32 pixels[16] = {};
            for( mi::Size i = 0; i < 4; ++i) {
                for( mi::Size c = 0; c < 3; ++c)
                    pixels[i * stride + c] = d65_xyz[c];
                if( stride == 4)
                    pixels[i * stride + 3] = 0.37f;
            }
            // Only adaptation differs: enabling it must bypass the transfer-only shortcut.
            MI_CHECK_EQUAL( image_module->convert_color_space(
                pixels, 4, 3, stride, xyz_d65.get(), xyz_e.get(), adapt), 0);
            for( mi::Size i = 0; i < 4; ++i) {
                for( mi::Size c = 0; c < 3; ++c)
                    MI_CHECK_CLOSE( pixels[i * stride + c], adapt ? 1.0f : d65_xyz[c], 3.0e-5f);
                if( stride == 4)
                    MI_CHECK_EQUAL( pixels[i * stride + 3], 0.37f);
            }
            MI_CHECK_EQUAL( image_module->convert_color_space(
                pixels, 4, 3, stride, xyz_e.get(), xyz_d65.get(), adapt), 0);
            for( mi::Size i = 0; i < 4; ++i)
                for( mi::Size c = 0; c < 3; ++c)
                    MI_CHECK_CLOSE( pixels[i * stride + c], d65_xyz[c], 3.0e-5f);
        }
    }

    // Only normalization differs: XYZ primaries must honor it without special handling.
    mi::base::Handle<mi::neuraylib::IColor_space> normalized_d65(
        image_api.clone_color_space( xyz_d65.get()));
    normalized_d65->set_origin_identifier( nullptr);
    normalized_d65->set_white_point( IMAGE::COLOR_SPACE_WHITE_POINT_D65);
    for( bool adapt: { false, true }) {
        mi::Float32 white[] = { 1.0f, 1.0f, 1.0f };
        MI_CHECK_EQUAL( image_module->convert_color_space(
            white, 1, 3, 3, normalized_d65.get(), xyz_d65.get(), adapt), 0);
        for( mi::Size c = 0; c < 3; ++c)
            MI_CHECK_CLOSE( white[c], d65_xyz[c], 3.0e-5f);
    }

    xyz_e->set_adaptation_white_point( { 0.3f, 0.0f });
    mi::Float32 unchanged[] = { 0.2f, 0.3f, 0.4f };
    MI_CHECK_EQUAL( image_module->convert_color_space(
        unchanged, 1, 3, 3, xyz_d65.get(), xyz_e.get(), true), -3);
    MI_CHECK_EQUAL( image_module->convert_color_space(
        unchanged, 1, 3, 3, xyz_d65.get(), xyz_e.get(), false), 0);
    MI_CHECK_EQUAL( unchanged[0], 0.2f);
    MI_CHECK_EQUAL( unchanged[1], 0.3f);
    MI_CHECK_EQUAL( unchanged[2], 0.4f);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_identity )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));

    // Origins do not affect equality. The maximal count verifies that the identity path does not
    // traverse the buffer.
    mi::base::Handle<mi::neuraylib::IColor_space> same_srgb(
        image_api.clone_color_space( srgb.get()));
    same_srgb->set_origin_identifier( "::test::different_origin");
    mi::Float32 identity_value = 0.37f;
    MI_CHECK_EQUAL(
        image_module->convert_color_space(
            &identity_value,
            std::numeric_limits<mi::Size>::max(),
            1,
            1,
            srgb.get(),
            same_srgb.get()),
        0);
    MI_CHECK_EQUAL( identity_value, 0.37f);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_validation )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_GAMMA_LINEAR));
    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));

    // Return-code and validation coverage. Predictable failures never modify the buffer.
    mi::Float32 untouched = 0.25f;
    MI_CHECK_EQUAL(
        image_module->convert_color_space( nullptr, 1, 1, 1, linear.get(), srgb.get()), -1);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, nullptr, srgb.get()), -1);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, linear.get(), nullptr), -1);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 0, 1, linear.get(), srgb.get()), -5);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 4, 4, linear.get(), srgb.get()), -5);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 2, 1, linear.get(), srgb.get()), -5);

    mi::base::Handle<mi::neuraylib::IColor_space> special(
        image_api.clone_color_space( linear.get()));
    special->set_gamma( IMAGE::COLOR_SPACE_GAMMA_DATA);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, special.get(), linear.get()), -2);
    special->set_gamma( IMAGE::COLOR_SPACE_GAMMA_METADATA);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, special.get(), linear.get()), -2);
    special->set_gamma( IMAGE::COLOR_SPACE_GAMMA_LEGACY);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, special.get(), linear.get()), -2);

    mi::base::Handle<mi::neuraylib::IColor_space> malformed(
        image_api.clone_color_space( linear.get()));
    malformed->set_gamma( std::numeric_limits<mi::Float32>::quiet_NaN());
    // Identical color spaces do not require a usable numerical transformation.
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, malformed.get(), malformed.get()),
        0);
    malformed->set_gamma( 1.0f);
    malformed->set_linear_bias( -0.1f);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, malformed.get(), linear.get()), -3);
    malformed->set_linear_bias( 0.0f);
    malformed->set_gamma( 0.8f);
    malformed->set_linear_bias( 0.1f);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, malformed.get(), linear.get()), -3);
    malformed->set_gamma( 1.0f);
    malformed->set_linear_bias( 0.0f);
    malformed->set_white_point( { 0.3127f, 0.0f });
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, malformed.get(), linear.get()), -3);
    malformed->set_white_point( IMAGE::COLOR_SPACE_WHITE_POINT_D65);
    malformed->set_green_primary( malformed->get_red_primary());
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &untouched, 1, 1, 1, malformed.get(), linear.get()), -3);
    MI_CHECK_EQUAL( untouched, 0.25f);
}

mi::Float32 decode_srgb_reference( mi::Float32 value)
{
    if( value <= 0.04045f)
        return value / 12.92f;
    return std::pow( (value + 0.055f) / 1.055f, 2.4f);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_tile )
{
    SYSTEM::Access_module<LOG::Log_module> log_module( false);
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709));
    MI_CHECK( srgb && linear);

    // The public tile overload owns pixel-type dispatch. Exercise every supported layout here,
    // rather than repeating that implementation coverage in prod/lib/neuray.
    struct Pixel_type_test {
        const char* name;
        mi::Size channels;
        bool has_alpha;
        mi::Float32 tolerance;
    };
    Pixel_type_test tests[] = {
        { "Sint8",      1, false, 1.0f / 255.0f },
        { "Float32",    1, false, 1.0e-6f },
        { "Float32<2>", 2, false, 1.0e-6f },
        { "Rgb",        3, false, 1.0f / 255.0f },
        { "Rgba",       3, true,  1.0f / 255.0f },
        { "Rgb_16",     3, false, 1.0f / 65535.0f },
        { "Rgba_16",    3, true,  1.0f / 65535.0f },
        { "Rgb_fp",     3, false, 1.0e-6f },
        { "Color",      3, true,  1.0e-6f },
        { "Sint32",     3, true,  1.0f / 255.0f },
        { "Float32<3>", 3, false, 1.0e-6f },
        { "Float32<4>", 3, true,  1.0e-6f },
        { "Rgbe",       3, false, 5.0e-3f },
        { "Rgbea",      3, true,  5.0e-3f }
    };
    mi::Float32 input[4] = { 0.5f, 0.25f, 0.75f, 0.4f };
    for( auto& test: tests) {
        mi::base::Handle<mi::neuraylib::ITile> tile(
            image_api.create_tile( test.name, 1, 1));
        MI_CHECK( tile);
        tile->set_pixel( 0, 0, input);

        mi::Float32 before[4];
        mi::Float32 actual[4];
        tile->get_pixel( 0, 0, before);
        MI_CHECK_EQUAL( image_api.convert_color_space(
            tile.get(), srgb.get(), linear.get()), 0);
        tile->get_pixel( 0, 0, actual);

        for( mi::Size i = 0; i < test.channels; ++i)
            MI_CHECK_CLOSE(
                actual[i],
                decode_srgb_reference( before[i]),
                std::max( test.tolerance, TRANSFER_APPROXIMATION_TOLERANCE));
        if( test.channels == 1) {
            MI_CHECK_CLOSE( actual[1], actual[0], test.tolerance);
            MI_CHECK_CLOSE( actual[2], actual[0], test.tolerance);
        } else if( test.channels == 2) {
            MI_CHECK_CLOSE( actual[2], 0.0f, test.tolerance);
        }
        if( test.has_alpha)
            MI_CHECK_CLOSE( actual[3], before[3], test.tolerance);
    }

    MI_CHECK_EQUAL( image_api.convert_color_space(
        static_cast<mi::neuraylib::ITile*>( nullptr), srgb.get(), linear.get()), -1);
    mi::base::Handle<mi::neuraylib::ITile> tile( image_api.create_tile( "Color", 1, 1));
    MI_CHECK_EQUAL( image_api.convert_color_space( tile.get(), nullptr, linear.get()), -1);
    MI_CHECK_EQUAL( image_api.convert_color_space( tile.get(), srgb.get(), nullptr), -1);
}

MI_TEST_AUTO_FUNCTION( test_convert_color_space_canvas )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709));
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709));

    // Cover both canvas calling conventions, all layers, alpha preservation, and metadata update.
    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        image_api.create_canvas( "Float32<4>", 1, 1, 2, false, nullptr));
    MI_CHECK( canvas);
    mi::Float32 layer_input[2][4] = {
        { 0.5f, 0.25f, 0.75f, 0.4f },
        { 0.1f, 0.3f, 0.8f, 0.6f }
    };
    for( mi::Uint32 z = 0; z < 2; ++z) {
        mi::base::Handle<mi::neuraylib::ITile> layer( canvas->get_tile( z));
        layer->set_pixel( 0, 0, layer_input[z]);
    }
    MI_CHECK_EQUAL( canvas->set_color_space( srgb.get()), 0);
    MI_CHECK_EQUAL( image_api.convert_color_space( canvas.get(), linear.get()), 0);
    mi::base::Handle<const mi::neuraylib::IColor_space> actual_color_space(
        canvas->get_color_space());
    MI_CHECK_EQUAL( actual_color_space.get(), linear.get());
    for( mi::Uint32 z = 0; z < 2; ++z) {
        mi::base::Handle<mi::neuraylib::ITile> layer( canvas->get_tile( z));
        mi::Float32 actual[4];
        layer->get_pixel( 0, 0, actual);
        for( mi::Size i = 0; i < 3; ++i)
            MI_CHECK_CLOSE(
                actual[i],
                decode_srgb_reference( layer_input[z][i]),
                TRANSFER_APPROXIMATION_TOLERANCE);
        MI_CHECK_EQUAL( actual[3], layer_input[z][3]);
    }

    MI_CHECK_EQUAL( image_api.convert_color_space( canvas.get(), linear.get(), srgb.get()), 0);
    actual_color_space = canvas->get_color_space();
    MI_CHECK_EQUAL( actual_color_space.get(), srgb.get());

    mi::base::Handle<mi::neuraylib::IColor_space> same(
        image_api.clone_color_space( srgb.get()));
    same->set_origin_identifier( "::test::same_values_other_origin");
    MI_CHECK_EQUAL( image_api.convert_color_space( canvas.get(), same.get()), 0);
    actual_color_space = canvas->get_color_space();
    MI_CHECK_EQUAL( actual_color_space.get(), same.get());
    MI_CHECK_EQUAL_CSTR(
        actual_color_space->get_origin_identifier(), "::test::same_values_other_origin");

    MI_CHECK_EQUAL( image_api.convert_color_space(
        static_cast<mi::neuraylib::ICanvas*>( nullptr), srgb.get(), linear.get()), -1);
    MI_CHECK_EQUAL( image_api.convert_color_space(
        static_cast<mi::neuraylib::ICanvas*>( nullptr), linear.get()), -1);
}

MI_TEST_AUTO_FUNCTION( test_mipmap_color_space_factory )
{
    SYSTEM::Access_module<LOG::Log_module> log_module( false);
    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    MI_CHECK( plug_module->load_library( plugin_path_openimageio));

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    IMAGE::Image_api_impl image_api( image_module.get());

    auto check_color_space = [&](
        IMAGE::IMipmap* mipmap, const mi::neuraylib::IColor_space* expected) {
        MI_CHECK( mipmap);
        mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( 0));
        mi::base::Handle<const mi::neuraylib::IColor_space> actual(
            canvas->get_color_space());
        MI_CHECK_EQUAL( image_api.compare_color_spaces( actual.get(), expected), 0);
        if( expected->get_origin_identifier())
            MI_CHECK_EQUAL_CSTR(
                actual->get_origin_identifier(), expected->get_origin_identifier());
        else
            MI_CHECK( !actual->get_origin_identifier());
    };

    mi::base::Handle<mi::neuraylib::IColor_space> color_space(
        image_api.create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.8f,
            0.09f,
            { 0.7f, 0.8f },
            "::mipmap_factory::test"));

    mi::base::Handle<IMAGE::IMipmap> mipmap(
        image_module->create_mipmap( IMAGE::PT_RGBA, 4, 4, 1, false, color_space.get()));
    check_color_space( mipmap.get(), color_space.get());
    MI_CHECK_EQUAL( mipmap->get_legacy_gamma(), 2.2f);

    mi::base::Handle<mi::neuraylib::IColor_space> expected_ldr(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709));
    mipmap = image_module->create_mipmap( IMAGE::PT_RGBA, 1, 1);
    check_color_space( mipmap.get(), expected_ldr.get());
    MI_CHECK_EQUAL( mipmap->get_legacy_gamma(), 2.2f);

    mi::base::Handle<mi::neuraylib::IColor_space> expected_hdr(
        image_api.create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709));
    mipmap = image_module->create_mipmap( IMAGE::PT_COLOR, 1, 1);
    check_color_space( mipmap.get(), expected_hdr.get());
    MI_CHECK_EQUAL( mipmap->get_legacy_gamma(), 1.0f);

    std::string filename = TEST::mi_src_path( "io/image/image/tests/test_pt_uint16.png");
    mi::Sint32 errors = 0;
    mipmap = image_module->create_mipmap(
        IMAGE::File_based(), filename, nullptr, true, &errors);
    MI_CHECK_EQUAL( errors, 0);
    MI_CHECK_EQUAL( mipmap->get_legacy_gamma(), 1.0f);

    mi::base::Handle<IMAGE::IMipmap> clone( image_module->clone_mipmap( mipmap.get()));
    MI_CHECK_EQUAL( clone->get_legacy_gamma(), 1.0f);

    SERIAL::Buffer_serializer serializer;
    image_module->serialize_mipmap( &serializer, mipmap.get());
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    mi::base::Handle<IMAGE::IMipmap> deserialized(
        image_module->deserialize_mipmap( &deserializer));
    MI_CHECK_EQUAL( deserialized->get_legacy_gamma(), 1.0f);
}

// Cross-validates the built-in color spaces against externally published reference data
// from the nanocolor library (https://github.com/meshula/Nanocolor) and OpenUSD's GfColorSpace
// test suite (pxr/base/gf/testenv/testGfColorCpp.cpp), which vendors nanocolor and defines the
// same named color spaces (lin_rec709_scene, lin_ap0_scene, lin_rec2020_scene,
// srgb_rec709_scene, ...) that the MDL ::color_space module aims to stay compatible with.
MI_TEST_AUTO_FUNCTION( test_color_space_nanocolor_reference )
{
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    // Chromaticity primaries/white point as published by nanocolor and OpenUSD (and by SMPTE
    // RP177/Rec.709/Rec.2020/ACES for the underlying standards) must match the values baked into
    // i_image.h exactly.
    struct Primaries_test {
        const char* origin_identifier;
        mi::Float32_2_struct red, green, blue, white;
    };
    Primaries_test primaries_tests[] = {
        { "::color_space::cs_lin_rec709",
          { 0.6400f, 0.3300f },
          { 0.3000f, 0.6000f },
          { 0.1500f, 0.0600f },
          { 0.3127f, 0.3290f } },
        { "::color_space::cs_lin_rec2020",
          { 0.7080f, 0.2920f },
          { 0.1700f, 0.7970f },
          { 0.1310f, 0.0460f },
          { 0.3127f, 0.3290f } },
        { "::color_space::cs_lin_ap0",
          { 0.7347f, 0.2653f },
          { 0.0000f, 1.0000f },
          { 0.0001f, -0.0770f },
          { 0.32168f, 0.33767f } },
    };
    for( const auto& test : primaries_tests) {
        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            image_module->create_color_space( test.origin_identifier));
        MI_CHECK( color_space);
        MI_CHECK_CLOSE( color_space->get_red_primary().x, test.red.x, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_red_primary().y, test.red.y, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_green_primary().x, test.green.x, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_green_primary().y, test.green.y, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_blue_primary().x, test.blue.x, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_blue_primary().y, test.blue.y, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_white_point().x, test.white.x, 1.0e-6f);
        MI_CHECK_CLOSE( color_space->get_white_point().y, test.white.y, 1.0e-6f);
    }

    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_module->create_color_space( "::color_space::cs_srgb_rec709"));
    mi::base::Handle<mi::neuraylib::IColor_space> lin_rec709(
        image_module->create_color_space( "::color_space::cs_lin_rec709"));
    MI_CHECK( srgb && lin_rec709);

    // IEC 61966-2-1 sRGB OETF reference values. This is the standardized curve with its
    // slightly discontinuous constants (breakpoint 0.04045, slope 12.92), whereas nanocolor's
    // and OpenUSD's srgb_rec709_scene derives a continuous toe from linear_bias == 0.055
    // (breakpoint 0.0392857, slope 12.92321). The two curves differ by less than 1e-5 in the
    // encoded domain, so the reference values below are the IEC ones. Covers points below and
    // above the linear-segment breakpoint, not just a single mid-range value.
    struct Srgb_test {
        mi::Float32 linear;
        mi::Float32 encoded;
    };
    Srgb_test srgb_tests[] = {
        { 0.0000000f, 0.000000f },
        { 0.0015000f, 0.019380f }, // below the 0.0031308 linear breakpoint
        { 0.0181310f, 0.143424f }, // above the breakpoint
        { 0.2000000f, 0.484529f },
        { 0.5000000f, 0.735357f },
        { 1.0000000f, 1.000000f },
    };
    for( const auto& test : srgb_tests) {
        mi::Float32 value = test.linear;
        MI_CHECK_EQUAL(
            image_module->convert_color_space( &value, 1, 1, 1, lin_rec709.get(), srgb.get()), 0);
        MI_CHECK_CLOSE( value, test.encoded, TRANSFER_APPROXIMATION_TOLERANCE);

        // Round-trip back to linear must recover the input, matching the round-trip pattern used
        // by OpenUSD's testGfColorCpp.cpp (basicColorTests()).
        MI_CHECK_EQUAL(
            image_module->convert_color_space( &value, 1, 1, 1, srgb.get(), lin_rec709.get()), 0);
        MI_CHECK_CLOSE( value, test.linear, TRANSFER_APPROXIMATION_TOLERANCE);
    }

    // Round-trip through the ACES AP0 gamut and back, mirroring testGfColorCpp.cpp's "round
    // tripping to Rec2020" check: carrying a color through a wide-gamut, differently
    // white-pointed space and back should reproduce the original value.
    mi::base::Handle<mi::neuraylib::IColor_space> lin_ap0(
        image_module->create_color_space( "::color_space::cs_lin_ap0"));
    MI_CHECK( lin_ap0);
    mi::Float32_3 mauve = { 0.5f, 0.25f, 0.125f };
    mi::Float32_3 expected = mauve;
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &mauve.x, 1, 3, 3, lin_rec709.get(), lin_ap0.get()), 0);
    MI_CHECK_EQUAL(
        image_module->convert_color_space( &mauve.x, 1, 3, 3, lin_ap0.get(), lin_rec709.get()), 0);
    MI_CHECK_CLOSE( mauve[0], expected[0], 1.0e-5f);
    MI_CHECK_CLOSE( mauve[1], expected[1], 1.0e-5f);
    MI_CHECK_CLOSE( mauve[2], expected[2], 1.0e-5f);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

