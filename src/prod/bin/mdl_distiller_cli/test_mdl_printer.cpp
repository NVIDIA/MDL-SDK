/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "MDL distiller printer test suite"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_case.h>
#include <base/system/test/i_test_auto_driver.h>
#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>

#include <sstream>
#include <string>

#include "mdl_printer.h"

namespace {

class Test_float_type final
  : public mi::base::Interface_implement<mi::neuraylib::IType_float>
{
public:
    Kind get_kind() const final { return TK_FLOAT; }
    mi::Uint32 get_all_type_modifiers() const final { return MK_NONE; }
    const mi::neuraylib::IType* skip_all_type_aliases() const final
    {
        retain();
        return this;
    }
    bool is_declarative() const final { return false; }
};

class Test_float final
  : public mi::base::Interface_implement<mi::neuraylib::IValue_float>
{
public:
    explicit Test_float(mi::Float32 value) : m_value(value) { }
    Kind get_kind() const final { return VK_FLOAT; }
    const mi::neuraylib::IType_float* get_type() const final { return new Test_float_type; }
    mi::Float32 get_value() const final { return m_value; }
    void set_value(mi::Float32 value) final { m_value = value; }

private:
    mi::Float32 m_value;
};

class Test_float2_type final
  : public mi::base::Interface_implement<mi::neuraylib::IType_vector>
{
public:
    Kind get_kind() const final { return TK_VECTOR; }
    mi::Uint32 get_all_type_modifiers() const final { return MK_NONE; }
    const mi::neuraylib::IType* skip_all_type_aliases() const final
    {
        retain();
        return this;
    }
    bool is_declarative() const final { return false; }
    const mi::neuraylib::IType* get_component_type(mi::Size index) const final
    {
        return index < 2 ? new Test_float_type : nullptr;
    }
    mi::Size get_size() const final { return 2; }
    const mi::neuraylib::IType_atomic* get_element_type() const final
    {
        return new Test_float_type;
    }
};

class Test_float2 final
  : public mi::base::Interface_implement<mi::neuraylib::IValue_vector>
{
public:
    Test_float2(mi::Float32 x, mi::Float32 y)
    {
        m_values[0] = new Test_float(x);
        m_values[1] = new Test_float(y);
    }
    Kind get_kind() const final { return VK_VECTOR; }
    const mi::neuraylib::IType_vector* get_type() const final { return new Test_float2_type; }
    mi::Size get_size() const final { return 2; }
    const mi::neuraylib::IValue_atomic* get_value(mi::Size index) const final
    {
        if (index >= 2)
            return nullptr;
        m_values[index]->retain();
        return m_values[index].get();
    }
    mi::neuraylib::IValue_atomic* get_value(mi::Size index) final
    {
        if (index >= 2)
            return nullptr;
        m_values[index]->retain();
        return m_values[index].get();
    }
    mi::Sint32 set_value(mi::Size, mi::neuraylib::IValue*) final { return -2; }

private:
    mi::base::Handle<Test_float> m_values[2];
};

class Test_struct_type final
  : public mi::base::Interface_implement<mi::neuraylib::IType_struct>
{
public:
    Kind get_kind() const final { return TK_STRUCT; }
    mi::Uint32 get_all_type_modifiers() const final { return MK_NONE; }
    const mi::neuraylib::IType* skip_all_type_aliases() const final
    {
        retain();
        return this;
    }
    bool is_declarative() const final { return false; }
    const mi::neuraylib::IType* get_component_type(mi::Size) const final { return nullptr; }
    mi::Size get_size() const final { return 7; }
    const char* get_symbol() const final { return "::color_space::color_space"; }
    const mi::neuraylib::IType* get_field_type(mi::Size) const final { return nullptr; }
    const char* get_field_name(mi::Size index) const final
    {
        const char* names[] = {
            "red_primary", "green_primary", "blue_primary", "white_point",
            "gamma", "linear_bias", "adaptation_white_point"
        };
        return index < 7 ? names[index] : nullptr;
    }
    mi::Size find_field(const char*) const final { return ~mi::Size(0); }
    Predefined_id get_predefined_id() const final { return SID_COLOR_SPACE; }
    const mi::neuraylib::IAnnotation_block* get_annotations() const final { return nullptr; }
    const mi::neuraylib::IAnnotation_block* get_field_annotations(mi::Size) const final
    {
        return nullptr;
    }
    const mi::neuraylib::IStruct_category* get_struct_category() const final { return nullptr; }
};

class Test_texture_type final
  : public mi::base::Interface_implement<mi::neuraylib::IType_texture>
{
public:
    explicit Test_texture_type(Shape shape) : m_shape(shape) { }

    Kind get_kind() const final { return TK_TEXTURE; }
    mi::Uint32 get_all_type_modifiers() const final { return MK_NONE; }
    const mi::neuraylib::IType* skip_all_type_aliases() const final
    {
        retain();
        return this;
    }
    bool is_declarative() const final { return false; }
    Shape get_shape() const final { return m_shape; }

private:
    Shape m_shape;
};

class Test_color_space final
  : public mi::base::Interface_implement<mi::neuraylib::IValue_struct>
{
public:
    explicit Test_color_space(const char* origin)
      : m_type(new Test_struct_type)
      , m_origin(origin ? origin : "")
    {
        // XYZ normalized to E with a D65 adaptation white point.
        m_fields[0] = new Test_float2(1.0f, 0.0f);
        m_fields[1] = new Test_float2(0.0f, 1.0f);
        m_fields[2] = new Test_float2(0.0f, 0.0f);
        m_fields[3] = new Test_float2(1.0f / 3.0f, 1.0f / 3.0f);
        m_fields[4] = new Test_float(1.0f);
        m_fields[5] = new Test_float(0.0f);
        m_fields[6] = new Test_float2(0.3127f, 0.3290f);
    }

    Kind get_kind() const final { return VK_STRUCT; }
    const mi::neuraylib::IType_struct* get_type() const final
    {
        m_type->retain();
        return m_type.get();
    }
    mi::Size get_size() const final { return 7; }
    const mi::neuraylib::IValue* get_value(mi::Size index) const final
    {
        if (index >= 7)
            return nullptr;
        m_fields[index]->retain();
        return m_fields[index].get();
    }
    mi::neuraylib::IValue* get_value(mi::Size index) final
    {
        if (index >= 7)
            return nullptr;
        m_fields[index]->retain();
        return m_fields[index].get();
    }
    mi::Sint32 set_value(mi::Size, mi::neuraylib::IValue*) final { return -2; }
    const mi::neuraylib::IValue* get_field(const char*) const final { return nullptr; }
    mi::neuraylib::IValue* get_field(const char*) final { return nullptr; }
    mi::Sint32 set_field(const char*, mi::neuraylib::IValue*) final { return -2; }
    const char* get_origin_identifier() const final
    {
        return m_origin.empty() ? nullptr : m_origin.c_str();
    }

private:
    mi::base::Handle<Test_struct_type> m_type;
    mi::base::Handle<mi::neuraylib::IValue> m_fields[7];
    std::string m_origin;
};

// The lightweight test does not have access to the real implementation.
//
// This mockup supplies the provided gamma value in project_to_gamma().
class Test_value_factory final
  : public mi::base::Interface_implement<mi::neuraylib::IValue_factory>
{
public:
    explicit Test_value_factory(mi::Float32 gamma) : m_gamma(gamma), m_projected(false) { }

    bool was_projected() const { return m_projected; }

    mi::neuraylib::IType_factory* get_type_factory() const final { return nullptr; }
    mi::neuraylib::IValue_bool* create_bool(bool) const final { return nullptr; }
    mi::neuraylib::IValue_int* create_int(mi::Sint32) const final { return nullptr; }
    mi::neuraylib::IValue_enum* create_enum(
        const mi::neuraylib::IType_enum*, mi::Size) const final { return nullptr; }
    mi::neuraylib::IValue_float* create_float(mi::Float32) const final { return nullptr; }
    mi::neuraylib::IValue_double* create_double(mi::Float64) const final { return nullptr; }
    mi::neuraylib::IValue_string* create_string(const char*) const final { return nullptr; }
    mi::neuraylib::IValue_vector* create_vector(
        const mi::neuraylib::IType_vector*) const final { return nullptr; }
    mi::neuraylib::IValue_matrix* create_matrix(
        const mi::neuraylib::IType_matrix*) const final { return nullptr; }
    mi::neuraylib::IValue_color* create_color(
        mi::Float32, mi::Float32, mi::Float32) const final { return nullptr; }
    mi::neuraylib::IValue_array* create_array(
        const mi::neuraylib::IType_array*) const final { return nullptr; }
    mi::neuraylib::IValue_struct* create_struct(
        const mi::neuraylib::IType_struct*) const final { return nullptr; }
    mi::neuraylib::IValue_texture* create_texture(
        const mi::neuraylib::IType_texture*, const char*) const final { return nullptr; }
    mi::neuraylib::IValue_light_profile* create_light_profile(
        const char*) const final { return nullptr; }
    mi::neuraylib::IValue_bsdf_measurement* create_bsdf_measurement(
        const char*) const final { return nullptr; }
    mi::neuraylib::IValue_invalid_df* create_invalid_df(
        const mi::neuraylib::IType_reference*) const final { return nullptr; }
    mi::neuraylib::IValue* create(const mi::neuraylib::IType*) const final { return nullptr; }
    mi::neuraylib::IValue* create(
        const mi::neuraylib::IAnnotation*) const final { return nullptr; }
    mi::neuraylib::IValue* create(
        const mi::neuraylib::IType*,
        const mi::neuraylib::IAnnotation_block*) const final { return nullptr; }
    mi::neuraylib::IValue_list* create_value_list() const final { return nullptr; }
    mi::neuraylib::IValue* clone(const mi::neuraylib::IValue*) const final { return nullptr; }
    mi::neuraylib::IValue_list* clone(
        const mi::neuraylib::IValue_list*) const final { return nullptr; }
    mi::Sint32 compare(
        const mi::neuraylib::IValue*, const mi::neuraylib::IValue*, mi::Float64) const final
    {
        return 0;
    }
    mi::Sint32 compare(
        const mi::neuraylib::IValue_list*,
        const mi::neuraylib::IValue_list*,
        mi::Float64) const final { return 0; }
    const mi::IString* dump(
        const mi::neuraylib::IValue*, const char*, mi::Size) const final { return nullptr; }
    const mi::IString* dump(
        const mi::neuraylib::IValue_list*, const char*, mi::Size) const final { return nullptr; }
    mi::neuraylib::IValue_struct* create_color_space(
        const mi::Float32_2_struct&,
        const mi::Float32_2_struct&,
        const mi::Float32_2_struct&,
        const mi::Float32_2_struct&,
        mi::Float32,
        mi::Float32,
        const mi::Float32_2_struct&,
        const char*) const final { return nullptr; }
    mi::neuraylib::IValue_struct* create_color_space(const char*) const final { return nullptr; }
    mi::neuraylib::IValue_struct* create_color_space(mi::Float32) const final { return nullptr; }
    mi::neuraylib::IValue_struct* convert_color_space(
        const mi::neuraylib::IColor_space*) const final { return nullptr; }
    mi::neuraylib::IColor_space* convert_color_space(
        const mi::neuraylib::IValue_struct*) const final { return nullptr; }
    mi::Float32 project_to_gamma(const mi::neuraylib::IValue_struct*) const final
    {
        m_projected = true;
        return m_gamma;
    }

private:
    mi::Float32 m_gamma;
    mutable bool m_projected;
};

class Test_texture final
  : public mi::base::Interface_implement<mi::neuraylib::IValue_texture>
{
public:
    Test_texture(
        mi::neuraylib::IValue_struct* color_space,
        float gamma,
        const char* file_path,
        const char* selector)
      : m_type(new Test_texture_type(mi::neuraylib::IType_texture::TS_2D))
      , m_color_space(color_space, mi::base::DUP_INTERFACE)
      , m_gamma(gamma)
      , m_file_path(file_path ? file_path : "")
      , m_selector(selector ? selector : "")
    {
    }

    Kind get_kind() const final { return VK_TEXTURE; }
    const mi::neuraylib::IType_texture* get_type() const final
    {
        m_type->retain();
        return m_type.get();
    }
    const char* get_value() const final { return "test_texture"; }
    mi::Sint32 set_value(const char*) final { return 0; }
    const char* get_file_path() const final { return m_file_path.c_str(); }
    const char* get_owner_module() const final { return nullptr; }
    const mi::neuraylib::IValue_struct* get_color_space() const final
    {
        m_color_space->retain();
        return m_color_space.get();
    }
    const char* get_selector() const final
    {
        return m_selector.empty() ? nullptr : m_selector.c_str();
    }
    bool is_loaded() const final { return true; }
    mi::Float32 deprecated_get_gamma() const final { return m_gamma; }

private:
    mi::base::Handle<Test_texture_type> m_type;
    mi::base::Handle<mi::neuraylib::IValue_struct> m_color_space;
    mi::Float32 m_gamma;
    std::string m_file_path;
    std::string m_selector;
};

Mdl_printer create_printer(std::ostream& output, const Options& options)
{
    return Mdl_printer(
        nullptr,
        nullptr,
        nullptr,
        output,
        &options,
        "diffuse",
        "::test::material",
        "material",
        nullptr,
        nullptr,
        false,
        nullptr);
}

} // anonymous namespace

class Mdl_printer_test
{
public:
    static void test_named_and_anonymous_color_spaces()
    {
        Options options;
        options.export_spec = mdl_spec_1_12;

        mi::base::Handle<Test_color_space> named(
            new Test_color_space("::color_space::cs_lin_ciexyzd65"));
        std::ostringstream named_output;
        Mdl_printer named_printer = create_printer(named_output, options);
        named_printer.print_value(named.get(), "");
        named_printer.analyze_value(named.get(), "");
        MI_CHECK_EQUAL(named_output.str(), "::color_space::cs_lin_ciexyzd65");
        MI_CHECK_EQUAL(named_printer.m_required_mdl_version, mdl_spec_1_12);
        MI_CHECK(named_printer.m_used_identifiers.count(
            "::color_space::cs_lin_ciexyzd65") == 1);

        mi::base::Handle<Test_color_space> anonymous(new Test_color_space(nullptr));
        std::ostringstream anonymous_output;
        Mdl_printer anonymous_printer = create_printer(anonymous_output, options);
        anonymous_printer.print_value(anonymous.get(), "");
        anonymous_printer.analyze_value(anonymous.get(), "");
        MI_CHECK_EQUAL(
            anonymous_output.str(),
            "::color_space::color_space(float2(1.0f,0.0f),float2(0.0f,1.0f),"
            "float2(0.0f,0.0f),float2(0.333333f,0.333333f),1.0f,0.0f,"
            "float2(0.3127f,0.329f))");
        MI_CHECK(anonymous_printer.m_used_identifiers.count(
            "::color_space::color_space") == 1);
    }

    static void test_texture_color_space_and_legacy_output()
    {
        mi::base::Handle<Test_color_space> color_space(
            new Test_color_space("::color_space::cs_lin_ciexyzd65"));
        mi::base::Handle<Test_texture> texture(
            new Test_texture(color_space.get(), 2.2f, "/textures/test.png", "B"));

        Options options_1_12;
        std::ostringstream output_1_12;
        Mdl_printer printer_1_12 = create_printer(output_1_12, options_1_12);
        printer_1_12.print_value(texture.get(), "texture");
        printer_1_12.analyze_value(texture.get(), "texture");
        MI_CHECK_EQUAL(
            output_1_12.str(),
            "texture_2d(\"/textures/test.png\", color_space: "
            "::color_space::cs_lin_ciexyzd65, selector: \"B\")");
        MI_CHECK_EQUAL(printer_1_12.m_required_mdl_version, mdl_spec_1_12);
        MI_CHECK(printer_1_12.m_used_identifiers.count(
            "::color_space::cs_lin_ciexyzd65") == 1);
        MI_CHECK(printer_1_12.m_used_identifiers.count("::tex::gamma_linear") == 0);

        Options options_1_11;
        options_1_11.export_spec = mdl_spec_1_11;
        std::ostringstream output_1_11;
        mi::base::Handle<Test_value_factory> value_factory(new Test_value_factory(2.2f));
        Mdl_printer printer_1_11 = create_printer(output_1_11, options_1_11);
        printer_1_11.m_value_factory = value_factory;
        printer_1_11.print_value(texture.get(), "texture");
        printer_1_11.analyze_value(texture.get(), "texture");
        MI_CHECK_EQUAL(
            output_1_11.str(),
            "texture_2d(\"/textures/test.png\", gamma: ::tex::gamma_srgb, selector: \"B\")");
        MI_CHECK(printer_1_11.m_used_identifiers.count("::tex::gamma_linear") == 1);
        MI_CHECK(printer_1_11.m_used_identifiers.count(
            "::color_space::cs_lin_ciexyzd65") == 0);
        MI_CHECK(value_factory->was_projected());
    }
};

MI_TEST_AUTO_FUNCTION(test_named_and_anonymous_color_spaces)
{
    Mdl_printer_test::test_named_and_anonymous_color_spaces();
}

MI_TEST_AUTO_FUNCTION(test_texture_color_space_and_legacy_output)
{
    Mdl_printer_test::test_texture_color_space_and_legacy_output();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
