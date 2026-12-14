/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/** \file
 ** \brief Tests for MDL core color space support.
 **/

#include "pch.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <base/system/test/i_test_auto_driver.h>

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>

#include <mi/mdl/mdl.h>
#include <mi/mdl/mdl_module_transformer.h>

#ifdef MI_PLATFORM_WINDOWS
#include <mi/base/miwindows.h>
#include <tchar.h>
#else
#include <dlfcn.h>
#endif

namespace mi { namespace base { class IAllocator; } }

namespace {

class MDL_search_path : public mi::base::Interface_implement_singleton<mi::mdl::IMDL_search_path>
{
public:
    size_t get_search_path_count(Path_set set) const override
    {
        return set == mi::mdl::IMDL_search_path::MDL_SEARCH_PATH ? m_roots.size() : 0;
    }

    char const *get_search_path(Path_set set, size_t i) const override
    {
        if (set != mi::mdl::IMDL_search_path::MDL_SEARCH_PATH)
            return NULL;

        return m_roots[i].c_str();
    }

    void add_path(char const *path)
    {
        m_roots.push_back(path);
    }

private:
    std::vector<std::string> m_roots;
};

class Scope_search_path
{
public:
    Scope_search_path(mi::mdl::IMDL *mdl, mi::mdl::IMDL_search_path &search_path)
    : m_mdl(mdl)
    {
        m_mdl->install_search_path(&search_path);
    }

    ~Scope_search_path()
    {
        m_mdl->install_search_path(NULL);
    }

private:
    mi::mdl::IMDL *m_mdl;
};

class String_stream : public mi::base::Interface_implement<mi::mdl::IOutput_stream>
{
public:
    void write_char(char c) override { m_string.append(1, c); }
    void write(char const *string) override { m_string.append(string); }
    void flush() override {}
    bool unput(char c) override { return false; }

    std::string get()
    {
        std::string result;
        result.swap(m_string);
        return result;
    }

private:
    std::string m_string;
};

class Test_serializer : public mi::mdl::ISerializer
{
public:
    explicit Test_serializer(std::vector<Byte> &buf)
    : m_buf(buf)
    {
    }

    void write(Byte b) override { m_buf.push_back(b); }

    void write_int(int v) override
    {
        size_t code = v < 0 ? ~(unsigned(v) << 1) : unsigned(v) << 1;
        write_encoded_tag(code);
    }

    void write_float(float v) override
    {
        union { float f; Byte bytes[4]; } u;
        u.f = v;
        for (size_t i = 0; i < 4; ++i) {
            write(u.bytes[i]);
        }
    }

    void write_double(double v) override
    {
        union { double f; Byte bytes[8]; } u;
        u.f = v;
        for (size_t i = 0; i < 8; ++i) {
            write(u.bytes[i]);
        }
    }

    void write_section_tag(unsigned tag) override
    {
        write(Byte(tag)); tag >>= 8;
        write(Byte(tag)); tag >>= 8;
        write(Byte(tag)); tag >>= 8;
        write(Byte(tag));
    }

    void write_encoded_tag(size_t tag) override
    {
        if (tag < 0x80) {
            write(Byte(tag));
            return;
        }
        if (tag < 0x4000) {
            write(Byte(0x80 | (tag >> 8)));
            write(Byte(tag));
            return;
        }
        if (tag < 0x20000000) {
            write(Byte(0xC0 | (tag >> 24)));
            write(Byte(tag >> 16));
            write(Byte(tag >> 8));
            write(Byte(tag));
            return;
        }
        write(Byte(0xE0));
        write(Byte(tag >> 56));
        write(Byte(tag >> 48));
        write(Byte(tag >> 40));
        write(Byte(tag >> 32));
        write(Byte(tag >> 24));
        write(Byte(tag >> 16));
        write(Byte(tag >> 8));
        write(Byte(tag));
    }

    void write_cstring(char const *s) override
    {
        if (s == NULL) {
            write_encoded_tag(0);
            return;
        }
        size_t len = strlen(s);
        write_encoded_tag(len + 1);
        for (size_t i = 0; i < len; ++i) {
            write(Byte(s[i]));
        }
    }

    void write_db_tag(unsigned tag) override { write_int(tag); }

private:
    std::vector<Byte> &m_buf;
};

class Test_deserializer : public mi::mdl::IDeserializer
{
public:
    explicit Test_deserializer(std::vector<Byte> const &buf)
    : m_buf(buf)
    , m_pos(0)
    {
    }

    Byte read() override
    {
        if (m_pos < m_buf.size()) {
            return m_buf[m_pos++];
        }
        return 0xff;
    }

    int read_int() override
    {
        size_t code = read_encoded_tag();
        return int(code & 1 ? ~(code >> 1) : code >> 1);
    }

    float read_float() override
    {
        union { float f; Byte bytes[4]; } u;
        for (size_t i = 0; i < 4; ++i) {
            u.bytes[i] = read();
        }
        return u.f;
    }

    double read_double() override
    {
        union { double f; Byte bytes[8]; } u;
        for (size_t i = 0; i < 8; ++i) {
            u.bytes[i] = read();
        }
        return u.f;
    }

    mi::mdl::Serializer::Serializer_tags read_section_tag() override
    {
        uint32_t v = read();
        v |= read() << 8;
        v |= read() << 16;
        v |= read() << 24;
        return mi::mdl::Serializer::Serializer_tags(v);
    }

    size_t read_encoded_tag() override
    {
        Byte b = read();
        if (b < 0x80) {
            return b;
        }

        size_t tag = 0;
        if (b < 0xC0) {
            tag = (b & ~0x80) << 8;
            tag |= read();
            return tag;
        }
        if (b < 0xE0) {
            tag = (b & ~0xC0) << 24;
            tag |= read() << 16;
            tag |= read() << 8;
            tag |= read();
            return tag;
        }

        tag = size_t(read()) << 56;
        tag |= size_t(read()) << 48;
        tag |= size_t(read()) << 40;
        tag |= size_t(read()) << 32;
        tag |= size_t(read()) << 24;
        tag |= size_t(read()) << 16;
        tag |= size_t(read()) << 8;
        tag |= size_t(read());
        return tag;
    }

    char const *read_cstring() override
    {
        size_t len = read_encoded_tag();
        if (len == 0) {
            return NULL;
        }

        m_string_buf.resize(len);
        --len;
        m_string_buf[len] = '\0';
        for (size_t i = 0; i < len; ++i) {
            m_string_buf[i] = char(read());
        }
        return m_string_buf.c_str();
    }

    unsigned read_db_tag() override { return read_int(); }

private:
    std::vector<Byte> m_buf;
    size_t m_pos;
    std::string m_string_buf;
};

} // namespace

class MDL_color_space_test_suite : public MI::TEST::Test_suite
{
public:
    MDL_color_space_test_suite()
    : MI::TEST::Test_suite("MDL core color space Test Suite")
    , m_dso_handle(NULL)
    , m_factory(NULL)
    {
        MI_REQUIRE(load_mdl_compiler());
        MI_REQUIRE(m_factory != NULL);

        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_load_color_space_simple));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_color_space_white_points));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_constructors_color_space));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_constructors_require_color_space));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_constructors_legacy_gamma_1_11));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_constructors_legacy_gamma_removed_1_12));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_module_transformer_texture_imports));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_dag_texture_color_space_imports));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_values_preserve_color_space));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_bsdf_data_texture_color_space));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_texture_resource_color_space_identity));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_legacy_gamma_projection));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_module_serialization_color_space));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_origin_identifier_named_constants));
        add(MI_TEST_METHOD(
            MDL_color_space_test_suite, test_origin_identifier_ignored_by_value_identity));
        add(MI_TEST_METHOD(
            MDL_color_space_test_suite, test_origin_identifier_custom_constant_and_texture));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_origin_identifier_absent_cases));
        add(MI_TEST_METHOD(MDL_color_space_test_suite, test_origin_identifier_serialization));
    }

    ~MDL_color_space_test_suite()
    {
        if (!unload())
            abort();
    }

    void test_load_color_space_simple()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);

        std::string const dirname = MI::TEST::mi_src_path("prod/lib/mdl_core/tests");
        search_path.add_path(dirname.c_str());

        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, "::color_space_simple", /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(mod->is_valid());

        mi::mdl::Messages const *msgs = &mod->access_messages();
        MI_CHECK(msgs != NULL);
        MI_CHECK(msgs->get_error_message_count() == 0);

        bool found_simple_material = false;
        for (size_t i = 0, n = mod->get_exported_definition_count(); i < n; ++i) {
            mi::mdl::IDefinition const *def = mod->get_exported_definition(i);
            MI_CHECK(def != NULL);

            if (def->get_kind() != mi::mdl::IDefinition::DK_FUNCTION)
                continue;

            mi::mdl::ISymbol const *symbol = def->get_symbol();
            MI_CHECK(symbol != NULL);

            if (strcmp(symbol->get_name(), "simple_material") == 0) {
                found_simple_material = true;
                break;
            }
        }

        MI_CHECK(found_simple_material);
    }

    void test_color_space_white_points()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());
        char const *source =
            "mdl 1.12;\n"
            "import ::color_space::*;\n"
            "export const color_space::color_space defaulted = color_space::color_space(\n"
            "    float2(0.64, 0.33), float2(0.30, 0.60), float2(0.15, 0.06),\n"
            "    float2(0.4, 0.35), 1.0, 0.0);\n"
            "export const color_space::color_space positional = color_space::color_space(\n"
            "    float2(0.64, 0.33), float2(0.30, 0.60), float2(0.15, 0.06),\n"
            "    float2(0.4, 0.35), 1.0, 0.0, float2(0.3457, 0.3585));\n"
            "export const color_space::color_space named = color_space::color_space(\n"
            "    float2(0.64, 0.33), float2(0.30, 0.60), float2(0.15, 0.06),\n"
            "    float2(0.4, 0.35), 1.0, 0.0, adaptation_white_point: float2(0.3457, 0.3585));\n"
            "export const color_space::color_space xyz = color_space::cs_lin_ciexyzd65;\n";
        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_white_points", source));
        MI_CHECK(mod.is_valid_interface());
        dump_messages(mod.get());
        MI_CHECK(mod->is_valid());

        auto check_white_points = [](mi::mdl::IModule const *module) {
            struct Expected {
                char const *name;
                float normalization[2];
                float adaptation[2];
            };
            Expected const cases[] = {
                { "defaulted", { 0.4f, 0.35f }, { 0.4f, 0.35f } },
                { "positional", { 0.4f, 0.35f }, { 0.3457f, 0.3585f } },
                { "named", { 0.4f, 0.35f }, { 0.3457f, 0.3585f } },
                { "xyz", { 1.0f / 3.0f, 1.0f / 3.0f }, { 0.3127f, 0.3290f } }
            };
            for (Expected const &expected : cases) {
                mi::mdl::IDefinition const *def = find_exported_definition(
                    module, expected.name, mi::mdl::IDefinition::DK_CONSTANT);
                MI_CHECK(def != NULL);
                mi::mdl::IValue_struct const *value =
                    mi::mdl::as<mi::mdl::IValue_struct>(def->get_constant_value());
                MI_CHECK(value != NULL);
                MI_CHECK(value->get_component_count() == 7);
                mi::mdl::Resource_texture_color_space snapshot;
                MI_CHECK(mi::mdl::Resource_texture_color_space::for_lookup(value, snapshot));
                for (size_t component = 0; component < 2; ++component) {
                    MI_CHECK_EQUAL(snapshot.white_point[component], expected.normalization[component]);
                    MI_CHECK_EQUAL(
                        snapshot.adaptation_white_point[component], expected.adaptation[component]);
                }
            }
        };
        check_white_points(mod.get());
        for (bool include_dependencies : { false, true }) {
            mi::base::Handle<mi::mdl::IModule const> restored(
                serialize_deserialize_module(mdl.get(), mod.get(), include_dependencies));
            MI_CHECK(restored.is_valid_interface());
            MI_CHECK(restored->is_valid());
            check_white_points(restored.get());

            std::string const exported = export_module(mdl.get(), restored.get());
            mi::base::Handle<mi::mdl::IMDL> reloader(mi_mdl_factory());
            mi::base::Handle<mi::mdl::IModule const> reloaded(load_string_module(
                reloader.get(), "::color_space_white_points_reloaded", exported.c_str()));
            MI_CHECK(reloaded.is_valid_interface());
            dump_messages(reloaded.get());
            MI_CHECK(reloaded->is_valid());
            check_white_points(reloaded.get());
        }

        // Generated DAGs serialize resource color spaces separately from module values.
        mi::base::Handle<mi::mdl::ICode_generator> generator(mdl->load_code_generator("dag"));
        MI_CHECK(generator.is_valid_interface());
        mi::base::Handle<mi::mdl::ICode_generator_dag> dag_generator(
            generator->get_interface<mi::mdl::ICode_generator_dag>());
        MI_CHECK(dag_generator.is_valid_interface());
        mi::base::Handle<mi::mdl::IGenerated_code_dag> dag(dag_generator->compile(mod.get()));
        MI_CHECK(dag.is_valid_interface());
        MI_CHECK(dag->access_messages().get_error_message_count() == 0);
        char const *names[] = { "defaulted", "positional" };
        for (size_t i = 0; i < 2; ++i) {
            mi::mdl::IDefinition const *def = find_exported_definition(
                mod.get(), names[i], mi::mdl::IDefinition::DK_CONSTANT);
            mi::mdl::IValue_struct const *color_space =
                mi::mdl::as<mi::mdl::IValue_struct>(def->get_constant_value());
            mi::mdl::IValue_texture const *texture = mod->get_value_factory()->create_texture(
                mod->get_type_factory()->create_texture(mi::mdl::IType_texture::TS_2D),
                "/same.png", color_space, "", 0, 0);
            dag->set_resource_tag(texture, int(i + 1));
        }
        MI_CHECK(dag->get_resource_tag_map_entries_count() == 2);
        std::vector<mi::mdl::ISerializer::Byte> buffer;
        Test_serializer serializer(buffer);
        mdl->serialize_code_dag(dag.get(), &serializer);
        Test_deserializer deserializer(buffer);
        mi::base::Handle<mi::mdl::IGenerated_code_dag const> restored_dag(
            mdl->deserialize_code_dag(&deserializer));
        MI_CHECK(restored_dag.is_valid_interface());
        MI_CHECK(restored_dag->get_resource_tag_map_entries_count() == 2);
        for (size_t i = 0; i < 2; ++i) {
            mi::mdl::Resource_tag_tuple const *expected = dag->get_resource_tag_map_entry(i);
            mi::mdl::Resource_tag_tuple const *actual = restored_dag->get_resource_tag_map_entry(i);
            MI_CHECK(actual->m_color_space == expected->m_color_space);
            MI_CHECK_EQUAL(actual->m_tag, expected->m_tag);
            MI_CHECK_EQUAL_CSTR(
                actual->m_color_space.origin_identifier, expected->m_color_space.origin_identifier);
        }
    }

    void test_texture_constructors_color_space()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        std::string const mdl_root = texture_mdl_root();
        search_path.add_path(mdl_root.c_str());

        std::string const tex = texture_path();
        std::string const source =
            "mdl 1.12;\n"
            "import ::color_space::*;\n"
            "export texture_2d make_2d() = texture_2d(\"" + tex +
                "\", color_space::cs_srgb_rec709, \"\");\n"
            "export texture_3d make_3d() = texture_3d(\"" + tex +
                "\", color_space::cs_lin_rec709, \"\");\n"
            "export texture_cube make_cube() = texture_cube(\"" + tex +
                "\", color_space::cs_lin_rec709);\n"
            "export texture_ptex make_ptex() = texture_ptex(\"" + tex +
                "\", color_space::cs_data);\n";

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_texture_constructors", source.c_str()));
        MI_CHECK(mod.is_valid_interface());
        dump_messages(mod.get());
        MI_CHECK(mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() == 0);
    }

    void test_texture_constructors_require_color_space()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        char const *source =
            "mdl 1.12;\n"
            "export texture_2d make_2d() = texture_2d(\"\");\n"
            "export texture_3d make_3d() = texture_3d(\"\");\n"
            "export texture_cube make_cube() = texture_cube(\"\");\n"
            "export texture_ptex make_ptex() = texture_ptex(\"\");\n";

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_texture_requires_arg", source));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(!mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() > 0);

        std::string const messages = collect_messages(mod.get());
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_2d(string)' matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_3d(string)' matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_cube(string)' matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_ptex(string)' matches calling parameters"));
    }

    void test_texture_constructors_legacy_gamma_1_11()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        std::string const mdl_root = texture_mdl_root();
        search_path.add_path(mdl_root.c_str());

        std::string const tex = texture_path();
        std::string const source =
            "mdl 1.11;\n"
            "import ::tex::*;\n"
            "export texture_2d make_2d() = texture_2d(\"" + tex + "\", tex::gamma_srgb, \"\");\n"
            "export texture_3d make_3d() = texture_3d(\"" + tex + "\", tex::gamma_linear, \"\");\n"
            "export texture_cube make_cube() = texture_cube(\"" + tex + "\", tex::gamma_default);\n"
            "export texture_ptex make_ptex() = texture_ptex(\"" + tex + "\", tex::gamma_default);\n"
            "export const texture_2d cs_srgb = texture_2d(\"" + tex
                + "\", tex::gamma_srgb, \"\");\n"
            "export const texture_3d cs_linear = texture_3d(\"" + tex
                + "\", tex::gamma_linear, \"\");\n"
            "export const texture_cube cs_default = texture_cube(\"" + tex
                + "\", tex::gamma_default);\n"
            "export const texture_ptex cs_ptex_default = texture_ptex(\"" + tex
                + "\", tex::gamma_default);\n";

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_texture_legacy_gamma_1_11", source.c_str()));
        MI_CHECK(mod.is_valid_interface());
        dump_messages(mod.get());
        MI_CHECK(mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() == 0);

        check_texture_color_space_origin(
            mod.get(), "cs_srgb", "::color_space::cs_srgb_rec709");
        mi::mdl::IDefinition const *srgb_def = find_exported_definition(
            mod.get(), "cs_srgb", mi::mdl::IDefinition::DK_CONSTANT);
        mi::mdl::IValue_struct const *srgb_color_space =
            mi::mdl::as<mi::mdl::IValue_texture>(srgb_def->get_constant_value())->get_color_space();
        MI_CHECK_EQUAL(
            mi::mdl::as<mi::mdl::IValue_float>(srgb_color_space->get_field("gamma"))->get_value(),
            2.4f);
        MI_CHECK_EQUAL(
            mi::mdl::as<mi::mdl::IValue_float>(srgb_color_space->get_field("linear_bias"))->get_value(),
            0.055f);
        check_texture_color_space_origin(
            mod.get(), "cs_linear", "::color_space::cs_lin_rec709");
        check_texture_color_space_origin(mod.get(), "cs_default", "::color_space::cs_legacy");
        check_texture_color_space_origin(
            mod.get(), "cs_ptex_default", "::color_space::cs_legacy");
    }

    void test_texture_constructors_legacy_gamma_removed_1_12()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        char const *source =
            "mdl 1.12;\n"
            "import ::tex::*;\n"
            "export texture_2d make_2d() = texture_2d(\"\", tex::gamma_srgb, \"\");\n"
            "export texture_3d make_3d() = texture_3d(\"\", tex::gamma_linear, \"\");\n"
            "export texture_cube make_cube() = texture_cube(\"\", tex::gamma_default);\n"
            "export texture_ptex make_ptex() = texture_ptex(\"\", tex::gamma_default);\n";

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_texture_legacy_gamma_1_12", source));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(!mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() > 0);

        std::string const messages = collect_messages(mod.get());
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_2d(string, ::tex::gamma_mode, string)' "
            "matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_3d(string, ::tex::gamma_mode, string)' "
            "matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_cube(string, ::tex::gamma_mode)' "
            "matches calling parameters"));
        MI_CHECK(messages_contain(
            messages,
            "no overloaded version of function 'texture_ptex(string, ::tex::gamma_mode)' "
            "matches calling parameters"));
    }

    void test_dag_texture_color_space_imports()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        std::string const mdl_root = texture_mdl_root();
        search_path.add_path(mdl_root.c_str());

        struct Case {
            char const *name;
            char const *source;
            bool needs_color_space;
        };
        Case const cases[] = {
            { "::dag_legacy_texture",
                "mdl 1.10; export uniform texture_2d missing() = "
                "texture_2d(\"/resources/example.png\");", true },
            { "::dag_legacy_texture_constant",
                "mdl 1.10; export const texture_2d t = "
                "texture_2d(\"/resources/example.png\");", true },
            { "::dag_legacy_texture_default",
                "mdl 1.11; export uniform texture_2d f(uniform texture_2d t = "
                "texture_2d(\"/resources/example.png\")) = t;", true },
            { "::dag_legacy_texture_array",
                "mdl 1.10; export struct S { texture_2d[1] textures; }; "
                "export S f() = S(texture_2d[1](texture_2d(\"/resources/example.png\")));",
                true },
            { "::dag_legacy_texture_3d",
                "mdl 1.10; export uniform texture_3d f() = "
                "texture_3d(\"/resources/example.png\");", true },
            { "::dag_legacy_texture_gamma",
                "mdl 1.10; import ::tex::*; "
                "export uniform texture_2d f(uniform tex::gamma_mode g = tex::gamma_default) = "
                "texture_2d(\"/resources/example.png\", g);", true },
            { "::dag_modern_texture",
                "mdl 1.12; import ::color_space::*; export uniform texture_2d f() = "
                "texture_2d(\"/resources/example.png\", color_space::cs_legacy);", true },
            { "::dag_invalid_texture",
                "mdl 1.10; export uniform texture_2d f() = texture_2d();", false },
            { "::dag_no_texture",
                "mdl 1.10; export float3 f() = float3(1.0);", false },
            { "::color_space", NULL, false }
        };

        mi::base::Handle<mi::mdl::ICode_generator> generator(mdl->load_code_generator("dag"));
        MI_CHECK(generator.is_valid_interface());
        mi::base::Handle<mi::mdl::ICode_generator_dag> dag_generator(
            generator->get_interface<mi::mdl::ICode_generator_dag>());
        MI_CHECK(dag_generator.is_valid_interface());
        for (Case const &test : cases) {
            mi::base::Handle<mi::mdl::IModule const> mod(
                test.source != NULL
                    ? load_string_module(mdl.get(), test.name, test.source)
                    : mdl->load_module(/*thread_context=*/NULL, test.name, /*cache=*/NULL));
            MI_CHECK(mod.is_valid_interface());
            dump_messages(mod.get());
            MI_CHECK(mod->is_valid());

            // Legacy source modules must keep their original language-level dependencies.
            int major, minor;
            mod->get_version(major, minor);
            if (major == 1 && minor < 12) {
                for (size_t i = 0, n = mod->get_import_count(); i < n; ++i) {
                    mi::base::Handle<mi::mdl::IModule const> import(mod->get_import(i));
                    MI_CHECK(strcmp(import->get_name(), "::color_space") != 0);
                }
            }

            mi::base::Handle<mi::mdl::IGenerated_code_dag> dag(dag_generator->compile(mod.get()));
            MI_CHECK(dag.is_valid_interface());
            MI_CHECK_EQUAL(dag->access_messages().get_error_message_count(), 0);
            size_t color_space_imports = 0;
            bool has_tex_import = false;
            for (size_t i = 0, n = dag->get_import_count(); i < n; ++i) {
                color_space_imports += strcmp(dag->get_import(i), "::color_space") == 0;
                has_tex_import |= strcmp(dag->get_import(i), "::tex") == 0;
            }
            MI_CHECK_EQUAL(color_space_imports, test.needs_color_space ? 1 : 0);
            if (strcmp(test.name, "::dag_legacy_texture_gamma") == 0) {
                MI_CHECK(has_tex_import);
            }

            mi::base::Handle<String_stream> stream(new String_stream);
            mi::base::Handle<mi::mdl::IPrinter> printer(mdl->create_printer(stream.get()));
            printer->print(dag.get());
            std::string const printed = stream->get();
            MI_CHECK_EQUAL(
                printed.find("import \"::color_space\";") != std::string::npos,
                test.needs_color_space);
        }
    }

    void test_module_transformer_texture_imports()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);

        std::string const dirname = MI::TEST::mi_src_path("prod/lib/mdl_core/tests");
        search_path.add_path(dirname.c_str());

        check_transformed_texture_import(
            mdl.get(),
            "::color_space_transformer_root_1_12",
            "import ::color_space::color_space;",
            "import ::tex::gamma_mode;");
        check_transformed_texture_import(
            mdl.get(),
            "::color_space_transformer_root_1_11",
            "import ::tex::gamma_mode;",
            "import ::color_space::color_space;");
        check_transformed_texture_origin_imports(
            mdl.get(), "::color_space_serialize_texture_constructor");
    }

    void test_module_serialization_color_space()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);

        std::string const test_dir = MI::TEST::mi_src_path("prod/lib/mdl_core/tests");
        search_path.add_path(test_dir.c_str());

        std::string const mdl_root = texture_mdl_root();
        search_path.add_path(mdl_root.c_str());

        check_serialized_color_space_simple(mdl.get(), /*include_dependencies=*/false);
        check_serialized_color_space_simple(mdl.get(), /*include_dependencies=*/true);
        check_serialized_texture_constructors(mdl.get(), /*include_dependencies=*/false);
        check_serialized_texture_constructors(mdl.get(), /*include_dependencies=*/true);
    }

    void test_texture_values_preserve_color_space()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        search_path.add_path(MI::TEST::mi_src_path("prod/lib/mdl_core/tests").c_str());
        search_path.add_path(texture_mdl_root().c_str());

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_valid_module(mdl.get(), "::color_space_serialize_texture_constructor"));
        check_custom_texture_values(mod.get());
    }

    void test_bsdf_data_texture_color_space()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, "::color_space", /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(mod->is_valid());

        mi::mdl::IValue_factory *vf = mod->get_value_factory();
        MI_CHECK(vf != NULL);

        mi::mdl::IValue_struct const *color_space = vf->get_cs_lin_rec709();
        MI_CHECK(color_space != NULL);
        MI_CHECK(vf->get_cs_lin_rec709() == color_space);
        MI_CHECK(
            color_space->get_type()->get_predefined_id() ==
            mi::mdl::IType_struct::SID_COLOR_SPACE);
        MI_CHECK(color_space->get_origin_identifier() != NULL);
        MI_CHECK(
            strcmp(color_space->get_origin_identifier(), "::color_space::cs_lin_rec709") == 0);
        MI_CHECK(
            mi::mdl::get_texture_gamma_mode(color_space) ==
            mi::mdl::IValue_texture::gamma_linear);

        mi::mdl::IValue_texture::Bsdf_data_kind const kinds[] = {
            mi::mdl::IValue_texture::BDK_SIMPLE_GLOSSY_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_BACKSCATTERING_GLOSSY_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_BECKMANN_SMITH_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_GGX_SMITH_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_BECKMANN_VC_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_GGX_VC_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_WARD_GEISLER_MORODER_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_SHEEN_MULTISCATTER,
            mi::mdl::IValue_texture::BDK_MICROFLAKE_SHEEN_GENERAL,
            mi::mdl::IValue_texture::BDK_MICROFLAKE_SHEEN_MULTISCATTER
        };

        for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); ++i) {
            mi::mdl::IValue_texture const *texture =
                vf->create_bsdf_data_texture(kinds[i], 0, 0);
            MI_CHECK(texture != NULL);
            MI_CHECK(texture->get_type()->get_shape() == mi::mdl::IType_texture::TS_BSDF_DATA);
            MI_CHECK(texture->get_bsdf_data_kind() == kinds[i]);
            MI_CHECK(texture->get_color_space() == color_space);
            MI_CHECK(
                mi::mdl::get_texture_gamma_mode(texture) ==
                mi::mdl::IValue_texture::gamma_linear);

            mi::mdl::Resource_texture_color_space snapshot;
            MI_CHECK(mi::mdl::Resource_texture_color_space::for_lookup(
                texture->get_color_space(), snapshot));
            MI_CHECK(snapshot.get_gamma_mode() == mi::mdl::IValue_texture::gamma_linear);
        }
    }

    void test_legacy_gamma_projection()
    {
        mi::mdl::Resource_texture_color_space invalid_snapshot;
        MI_CHECK(!mi::mdl::Resource_texture_color_space::for_lookup(NULL, invalid_snapshot));

        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, "::color_space", /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(mod->is_valid());

        struct Test_case {
            char const *name;
            mi::mdl::IValue_texture::gamma_mode expected;
        };
        Test_case const cases[] = {
            { "cs_lin_rec709", mi::mdl::IValue_texture::gamma_linear },
            { "cs_srgb_rec709", mi::mdl::IValue_texture::gamma_srgb },
            { "cs_legacy", mi::mdl::IValue_texture::gamma_default },
            { "cs_data", mi::mdl::IValue_texture::gamma_linear },
            { "cs_metadata", mi::mdl::IValue_texture::gamma_default },
            { "cs_g22_rec709", mi::mdl::IValue_texture::gamma_srgb }
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            mi::mdl::IDefinition const *def = find_exported_definition(
                mod.get(), cases[i].name, mi::mdl::IDefinition::DK_CONSTANT);
            MI_CHECK(def != NULL);
            mi::mdl::IValue_struct const *color_space =
                mi::mdl::as<mi::mdl::IValue_struct>(def->get_constant_value());
            MI_CHECK(color_space != NULL);
            MI_CHECK(mi::mdl::get_texture_gamma_mode(color_space) == cases[i].expected);
            mi::mdl::Resource_texture_color_space snapshot;
            MI_CHECK(mi::mdl::Resource_texture_color_space::for_lookup(color_space, snapshot));
            MI_CHECK(snapshot.get_gamma_mode() == cases[i].expected);
        }

        mi::mdl::Resource_texture_color_space data;
        MI_CHECK(data.get_gamma_mode() == mi::mdl::IValue_texture::gamma_linear);

        mi::mdl::Resource_texture_color_space explicit_color_space;
        explicit_color_space.gamma = 2.2f;
        mi::mdl::Resource_tag_tuple texture(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE,
            "/texture.png",
            "",
            1,
            explicit_color_space);
        MI_CHECK(mi::mdl::Resource_tag_tuple::has_color_space(texture.m_kind));
        MI_CHECK(texture.m_color_space == explicit_color_space);

        mi::mdl::Resource_tag_tuple bsdf_data(
            mi::mdl::Resource_tag_tuple::RK_GGX_SMITH_MULTISCATTER,
            "",
            "",
            2,
            explicit_color_space);
        MI_CHECK(!mi::mdl::Resource_tag_tuple::has_color_space(bsdf_data.m_kind));
        MI_CHECK(bsdf_data.m_color_space == data);
    }

    void test_texture_resource_color_space_identity()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        search_path.add_path(MI::TEST::mi_src_path("prod/lib/mdl_core/tests").c_str());
        search_path.add_path(texture_mdl_root().c_str());

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_valid_module(mdl.get(), "::color_space_serialize_texture_constructor"));
        mi::mdl::IDefinition const *def_a = find_exported_definition(
            mod.get(), "custom_texture_a", mi::mdl::IDefinition::DK_CONSTANT);
        mi::mdl::IDefinition const *def_b = find_exported_definition(
            mod.get(), "custom_texture_b", mi::mdl::IDefinition::DK_CONSTANT);
        MI_CHECK(def_a != NULL);
        MI_CHECK(def_b != NULL);

        mi::mdl::IValue_texture const *texture_a =
            mi::mdl::as<mi::mdl::IValue_texture>(def_a->get_constant_value());
        mi::mdl::IValue_texture const *texture_b =
            mi::mdl::as<mi::mdl::IValue_texture>(def_b->get_constant_value());
        MI_CHECK(texture_a != NULL);
        MI_CHECK(texture_b != NULL);

        mi::mdl::Resource_texture_color_space color_space_a;
        mi::mdl::Resource_texture_color_space color_space_b;
        MI_CHECK(mi::mdl::Resource_texture_color_space::for_lookup(
            texture_a->get_color_space(), color_space_a));
        MI_CHECK(mi::mdl::Resource_texture_color_space::for_lookup(
            texture_b->get_color_space(), color_space_b));
        color_space_a.origin_identifier = texture_a->get_color_space()->get_origin_identifier();
        color_space_b.origin_identifier = texture_b->get_color_space()->get_origin_identifier();
        MI_CHECK_EQUAL_CSTR(
            color_space_a.origin_identifier,
            "::color_space::cs_g22_rec709");
        MI_CHECK_EQUAL_CSTR(
            color_space_b.origin_identifier,
            "::color_space_serialize_texture_constructor::custom_b");
        MI_CHECK(!(color_space_a == color_space_b));
        MI_CHECK(color_space_a.hash() != color_space_b.hash());
        MI_CHECK(color_space_a.gamma == color_space_b.gamma);
        MI_CHECK(color_space_a.linear_bias == color_space_b.linear_bias);

        mi::mdl::Resource_texture_color_space color_space_other_origin(color_space_a);
        color_space_other_origin.origin_identifier = "::test::same_numeric_definition";
        MI_CHECK(color_space_a == color_space_other_origin);
        MI_CHECK_EQUAL(color_space_a.hash(), color_space_other_origin.hash());

        mi::base::Handle<mi::mdl::ILambda_function> lambda(
            mdl->create_lambda_function(mi::mdl::ILambda_function::LEC_CORE));
        MI_CHECK(lambda.is_valid_interface());
        {
            std::string temporary_origin(color_space_a.origin_identifier);
            mi::mdl::Resource_texture_color_space temporary_color_space(color_space_a);
            temporary_color_space.origin_identifier = temporary_origin.c_str();
            lambda->set_resource_tag(
                mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
                mi::mdl::IType_texture::TS_2D, temporary_color_space, 1);
        }
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_other_origin, 1);
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_b, 2);
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_a, 1);
        mi::mdl::Resource_texture_color_space color_space_gamma(color_space_a);
        color_space_gamma.gamma = 1.8f;
        mi::mdl::Resource_texture_color_space color_space_bias(color_space_a);
        color_space_bias.linear_bias = 0.1f;
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_gamma, 3);
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_bias, 4);
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_CUBE, color_space_a, 5);
        mi::mdl::Resource_texture_color_space color_space_adaptation(color_space_a);
        color_space_adaptation.adaptation_white_point[0] = 0.3457f;
        color_space_adaptation.adaptation_white_point[1] = 0.3585f;
        MI_CHECK(!(color_space_a == color_space_adaptation));
        MI_CHECK(color_space_a.hash() != color_space_adaptation.hash());
        lambda->set_resource_tag(
            mi::mdl::Resource_tag_tuple::RK_TEXTURE, "/same.png", "",
            mi::mdl::IType_texture::TS_2D, color_space_adaptation, 6);
        MI_CHECK(lambda->get_resource_entries_count() == 6);
        MI_CHECK_EQUAL_CSTR(
            lambda->get_resource_entry(0)->m_color_space.origin_identifier,
            "::color_space::cs_g22_rec709");
        MI_CHECK(lambda->get_resource_entry(0)->m_color_space == color_space_a);
        MI_CHECK(lambda->get_resource_entry(1)->m_color_space == color_space_b);
        MI_CHECK(lambda->get_resource_entry(2)->m_color_space == color_space_gamma);
        MI_CHECK(lambda->get_resource_entry(3)->m_color_space == color_space_bias);
        MI_CHECK(lambda->get_resource_entry(4)->m_color_space == color_space_a);
        MI_CHECK(lambda->get_resource_entry(5)->m_color_space == color_space_adaptation);
        MI_CHECK(
            lambda->get_resource_entry(0)->m_tex_shape == mi::mdl::IType_texture::TS_2D);
        MI_CHECK(
            lambda->get_resource_entry(4)->m_tex_shape == mi::mdl::IType_texture::TS_CUBE);

        // Compare mappings that differ only in one adaptation coordinate. Keep the origin and
        // resource index identical so they cannot hide a missing coordinate in the serializer.
        mi::base::Handle<mi::mdl::ILambda_function> original_lambda(
            mdl->create_lambda_function(mi::mdl::ILambda_function::LEC_CORE));
        original_lambda->map_tex_resource(
            mi::mdl::IValue::VK_TEXTURE,
            "/same.png",
            "",
            texture_a->get_color_space(),
            mi::mdl::IValue_texture::BDK_NONE,
            mi::mdl::IType_texture::TS_2D,
            1,
            1,
            true,
            1,
            1,
            1);
        std::vector<mi::mdl::ISerializer::Byte> original_buffer;
        Test_serializer original_serializer(original_buffer);
        mdl->serialize_lambda(original_lambda.get(), &original_serializer);

        mi::mdl::IValue_factory *vf = mod->get_value_factory();
        mi::mdl::IValue_struct const *base = texture_a->get_color_space();
        std::vector<mi::mdl::IValue const *> fields(base->get_component_count());
        for (size_t i = 0; i < fields.size(); ++i)
            fields[i] = base->get_value(i);
        for (size_t component = 0; component < 2; ++component) {
            float const adaptation[] = { 0.3457f, 0.3585f };
            mi::mdl::IValue_vector const *base_white =
                mi::mdl::as<mi::mdl::IValue_vector>(base->get_value(6));
            mi::mdl::IValue const *white_components[] = {
                base_white->get_value(0), base_white->get_value(1) };
            white_components[component] = vf->create_float(adaptation[component]);
            fields[6] = vf->create_vector(base_white->get_type(), white_components, 2);
            mi::mdl::IValue_struct const *adapted = vf->create_struct(
                base->get_type(), fields.data(), fields.size(), base->get_origin_identifier());
            MI_CHECK(adapted != base);
            mi::base::Handle<mi::mdl::ILambda_function> adapted_lambda(
                mdl->create_lambda_function(mi::mdl::ILambda_function::LEC_CORE));
            adapted_lambda->map_tex_resource(
                mi::mdl::IValue::VK_TEXTURE, "/same.png", "", adapted,
                mi::mdl::IValue_texture::BDK_NONE, mi::mdl::IType_texture::TS_2D,
                1, 1, true, 1, 1, 1);

            std::vector<mi::mdl::ISerializer::Byte> buffer;
            Test_serializer serializer(buffer);
            mdl->serialize_lambda(adapted_lambda.get(), &serializer);
            MI_CHECK(buffer != original_buffer);
            const char* expected_origin = base->get_origin_identifier();
            MI_CHECK(
                std::search(buffer.begin(), buffer.end(),
                    expected_origin, expected_origin + strlen(expected_origin)) != buffer.end());
            Test_deserializer deserializer(buffer);
            mi::base::Handle<mi::mdl::ILambda_function> deserialized_lambda(
                mdl->deserialize_lambda(&deserializer));
            MI_CHECK(deserialized_lambda.is_valid_interface());
            std::vector<mi::mdl::ISerializer::Byte> roundtrip_buffer;
            Test_serializer roundtrip_serializer(roundtrip_buffer);
            mdl->serialize_lambda(deserialized_lambda.get(), &roundtrip_serializer);
            MI_CHECK(buffer == roundtrip_buffer);
        }
    }

    void test_origin_identifier_named_constants()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        // the builtin ::color_space module is always available
        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, "::color_space", /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(mod->is_valid());

        // each named top-level color space constant carries its own fully-qualified name
        check_struct_origin(mod.get(), "cs_lin_rec709", "::color_space::cs_lin_rec709");
        check_struct_origin(mod.get(), "cs_srgb_rec709", "::color_space::cs_srgb_rec709");
        check_struct_origin(mod.get(), "cs_data", "::color_space::cs_data");
    }

    void test_origin_identifier_ignored_by_value_identity()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, "::color_space", /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        MI_CHECK(mod->is_valid());

        mi::mdl::IValue_factory *vf = mod->get_value_factory();
        mi::mdl::IType_factory *tf = mod->get_type_factory();
        MI_CHECK(vf != NULL);
        MI_CHECK(tf != NULL);

        mi::mdl::IValue_struct const *base = vf->get_cs_lin_rec709();
        MI_CHECK(base != NULL);
        size_t const count = base->get_component_count();
        std::vector<mi::mdl::IValue const *> fields(count);
        for (size_t i = 0; i < count; ++i)
            fields[i] = base->get_value(i);
        fields[4] = vf->create_float(1.2345f);

        mi::mdl::IValue_struct const *color_space_a = vf->create_struct(
            base->get_type(), fields.data(), fields.size(), "::test::origin_a");
        mi::mdl::IValue_struct const *color_space_b = vf->create_struct(
            base->get_type(), fields.data(), fields.size(), "::test::origin_b");

        // Factory interning exercises both IValue_struct equality and hashing.
        MI_CHECK(color_space_a == color_space_b);
        MI_CHECK_EQUAL_CSTR(color_space_a->get_origin_identifier(), "::test::origin_a");

        fields[4] = vf->create_float(1.3456f);
        mi::mdl::IValue_struct const *anonymous_color_space = vf->create_struct(
            base->get_type(), fields.data(), fields.size());
        MI_CHECK(anonymous_color_space->get_origin_identifier() == NULL);
        mi::mdl::IValue_struct const *later_named_color_space = vf->create_struct(
            base->get_type(), fields.data(), fields.size(), "::test::later_origin");
        MI_CHECK(anonymous_color_space == later_named_color_space);
        MI_CHECK(anonymous_color_space->get_origin_identifier() == NULL);

        mi::mdl::IType_texture const *texture_type =
            tf->create_texture(mi::mdl::IType_texture::TS_2D);
        mi::mdl::IValue_texture const *texture_a = vf->create_texture(
            texture_type, "/same.png", color_space_a, "", 17, 3);
        mi::mdl::IValue_texture const *texture_b = vf->create_texture(
            texture_type, "/same.png", color_space_b, "", 17, 3);

        // Texture interning must likewise be independent of color-space origin metadata.
        MI_CHECK(texture_a == texture_b);
    }

    void test_origin_identifier_custom_constant_and_texture()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        search_path.add_path(MI::TEST::mi_src_path("prod/lib/mdl_core/tests").c_str());
        search_path.add_path(texture_mdl_root().c_str());

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_valid_module(mdl.get(), "::color_space_serialize_texture_constructor"));

        // A custom constant with the same numeric value as a built-in color space is
        // indistinguishable from that built-in. A numerically distinct custom value retains its
        // own origin.
        check_struct_origin(
            mod.get(), "custom_a", "::color_space::cs_g22_rec709");
        check_struct_origin(
            mod.get(), "custom_b", "::color_space_serialize_texture_constructor::custom_b");

        // the origin propagates into the color space of a texture referencing the constant
        check_texture_color_space_origin(
            mod.get(), "custom_texture_a",
            "::color_space::cs_g22_rec709");
        check_texture_color_space_origin(
            mod.get(), "custom_texture_b",
            "::color_space_serialize_texture_constructor::custom_b");
    }

    void test_origin_identifier_absent_cases()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        search_path.add_path(texture_mdl_root().c_str());

        std::string const tex = texture_path();
        std::string const source =
            "mdl 1.12;\n"
            "import ::color_space::*;\n"
            "export struct my_struct { int a; float b; };\n"
            "export const my_struct plain = my_struct(1, 2.0);\n"
            "export const texture_2d inline_cs = texture_2d(\"" + tex + "\",\n"
            "    color_space::color_space(\n"
            "        float2(0.64, 0.33), float2(0.30, 0.60), float2(0.15, 0.06),\n"
            "        float2(0.3127, 0.3290), 2.2, 0.0),\n"
            "    \"\");\n";

        mi::base::Handle<mi::mdl::IModule const> mod(
            load_string_module(mdl.get(), "::color_space_origin_absent", source.c_str()));
        MI_CHECK(mod.is_valid_interface());
        dump_messages(mod.get());
        MI_CHECK(mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() == 0);

        // a struct that is not a color space never has an origin
        check_struct_origin(mod.get(), "plain", /*expected_origin=*/NULL);

        // The anonymous numeric value matches the built-in gamma 2.2 Rec. 709 color space and is
        // therefore indistinguishable from it.
        check_texture_color_space_origin(
            mod.get(), "inline_cs", "::color_space::cs_g22_rec709");
    }

    void test_origin_identifier_serialization()
    {
        mi::base::Handle<mi::mdl::IMDL> mdl(mi_mdl_factory());
        MI_CHECK(mdl.is_valid_interface());

        MDL_search_path search_path;
        Scope_search_path scope(mdl.get(), search_path);
        search_path.add_path(MI::TEST::mi_src_path("prod/lib/mdl_core/tests").c_str());
        search_path.add_path(texture_mdl_root().c_str());

        // the origin identifier survives a serialize/deserialize round-trip
        for (int deps = 0; deps < 2; ++deps) {
            mi::base::Handle<mi::mdl::IModule const> loaded(
                roundtrip_valid_module(
                    mdl.get(), "::color_space_serialize_texture_constructor", deps != 0));

            check_struct_origin(
                loaded.get(), "custom_a",
                "::color_space::cs_g22_rec709");
            check_texture_color_space_origin(
                loaded.get(), "custom_texture_a",
                "::color_space::cs_g22_rec709");
        }
    }

private:
    mi::mdl::IModule const *load_string_module(
        mi::mdl::IMDL *mdl,
        char const    *module_name,
        char const    *source)
    {
        return mdl->load_module_from_string(
            /*thread_context=*/NULL,
            /*cache=*/NULL,
            module_name,
            source,
            strlen(source));
    }

    static void dump_messages(mi::mdl::IModule const *mod)
    {
        if (mod == NULL || mod->is_valid()) {
            return;
        }
        mi::mdl::Messages const &msgs = mod->access_messages();
        for (size_t i = 0, n = msgs.get_message_count(); i < n; ++i) {
            mi::mdl::IMessage const *msg = msgs.get_message(i);
            printf("%s\n", msg->get_string());
        }
    }

    static std::string collect_messages(mi::mdl::IModule const *mod)
    {
        std::string result;
        if (mod == NULL) {
            return result;
        }

        mi::mdl::Messages const &msgs = mod->access_messages();
        for (size_t i = 0, n = msgs.get_message_count(); i < n; ++i) {
            mi::mdl::IMessage const *msg = msgs.get_message(i);
            result += msg->get_string();
            result += '\n';
        }
        return result;
    }

    static bool messages_contain(std::string const &messages, char const *expected)
    {
        if (messages.find(expected) != std::string::npos) {
            return true;
        }

        printf("Expected diagnostic not found:\n%s\nActual diagnostics:\n%s", expected, messages.c_str());
        return false;
    }

    static void check_transformed_texture_import(
        mi::mdl::IMDL *mdl,
        char const    *module_name,
        char const    *expected_import,
        char const    *forbidden_import)
    {
        mi::base::Handle<mi::mdl::IModule const> mod(
            mdl->load_module(/*thread_context=*/NULL, module_name, /*cache=*/NULL));
        MI_CHECK(mod.is_valid_interface());
        dump_messages(mod.get());
        MI_CHECK(mod->is_valid());
        MI_CHECK(mod->access_messages().get_error_message_count() == 0);

        mi::base::Handle<mi::mdl::IMDL_module_transformer> transformer(
            mdl->create_module_transformer());
        MI_CHECK(transformer.is_valid_interface());

        mi::base::Handle<mi::mdl::IModule const> transformed(
            transformer->inline_imports(mod.get()));
        MI_CHECK(transformed.is_valid_interface());
        MI_CHECK(transformer->access_messages().get_error_message_count() == 0);
        dump_messages(transformed.get());
        MI_CHECK(transformed->is_valid());
        MI_CHECK(transformed->access_messages().get_error_message_count() == 0);

        mi::base::Handle<String_stream> stream(new String_stream);
        mi::base::Handle<mi::mdl::IMDL_exporter> exporter(mdl->create_exporter());
        MI_CHECK(exporter.is_valid_interface());

        exporter->export_module(stream.get(), transformed.get(), /*resource_cb=*/NULL);
        std::string const exported = stream->get();

        MI_CHECK(exported.find(expected_import) != std::string::npos);
        MI_CHECK(exported.find(forbidden_import) == std::string::npos);
    }

    // Verify the following behaviors of color_space value exports:
    // - custom_a has the same numeric value as ::color_space::cs_g22_rec709 and uses that
    //   built-in origin, while the numerically distinct custom_b uses its local name.
    // - Standard color_spaces retain fully qualified origin identifiers such as
    //   ::color_space::cs_lin_rec709.
    // - Their individual imports are merged into import ::color_space::*;.
    // - The numerically distinct custom color_space initializer remains expanded, preventing a
    //   custom_b = custom_b self-reference.
    static void check_transformed_texture_origin_imports(
        mi::mdl::IMDL *mdl,
        char const    *module_name)
    {
        mi::base::Handle<mi::mdl::IModule const> mod(load_valid_module(mdl, module_name));

        mi::base::Handle<mi::mdl::IMDL_module_transformer> transformer(
            mdl->create_module_transformer());
        MI_CHECK(transformer.is_valid_interface());

        mi::base::Handle<mi::mdl::IModule const> transformed(
            transformer->inline_imports(mod.get()));
        MI_CHECK(transformed.is_valid_interface());
        dump_messages(transformed.get());
        MI_CHECK(transformed->is_valid());
        MI_CHECK(transformed->access_messages().get_error_message_count() == 0);

        std::string const exported = export_module(mdl, transformed.get());
        MI_CHECK(exported.find("import ::color_space::*;") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_srgb_rec709") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_lin_rec709") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_data") != std::string::npos);
        MI_CHECK(exported.find("custom_a = ::color_space::cs_g22_rec709") != std::string::npos);
        MI_CHECK(
            exported.find("custom_b = color_space::color_space(") != std::string::npos);
        MI_CHECK(exported.find("custom_b = custom_b") == std::string::npos);
        MI_CHECK(
            exported.find("import ::color_space_serialize_texture_constructor::custom_a;") ==
            std::string::npos);
        MI_CHECK(
            exported.find("import ::color_space_serialize_texture_constructor::custom_b;") ==
            std::string::npos);
    }

    static mi::mdl::IModule const *serialize_deserialize_module(
        mi::mdl::IMDL         *mdl,
        mi::mdl::IModule const *mod,
        bool                   include_dependencies)
    {
        std::vector<mi::mdl::ISerializer::Byte> buf;
        Test_serializer serializer(buf);
        mdl->serialize_module(mod, &serializer, include_dependencies);

        Test_deserializer deserializer(buf);
        return mdl->deserialize_module(&deserializer);
    }

    static std::string export_module(mi::mdl::IMDL *mdl, mi::mdl::IModule const *mod)
    {
        mi::base::Handle<String_stream> stream(new String_stream);
        mi::base::Handle<mi::mdl::IMDL_exporter> exporter(mdl->create_exporter());
        MI_CHECK(exporter.is_valid_interface());

        exporter->export_module(stream.get(), mod, /*resource_cb=*/NULL);
        return stream->get();
    }

    static mi::mdl::IDefinition const *find_exported_definition(
        mi::mdl::IModule const      *mod,
        char const                  *name,
        mi::mdl::IDefinition::Kind  kind)
    {
        for (size_t i = 0, n = mod->get_exported_definition_count(); i < n; ++i) {
            mi::mdl::IDefinition const *def = mod->get_exported_definition(i);
            if (def == NULL || def->get_kind() != kind) {
                continue;
            }

            mi::mdl::ISymbol const *symbol = def->get_symbol();
            if (symbol != NULL && strcmp(symbol->get_name(), name) == 0) {
                return def;
            }
        }
        return NULL;
    }

    /// Check the origin identifier of a top-level struct constant.
    ///
    /// \param expected_origin  the expected fully-qualified origin, or NULL if there should be none
    static void check_struct_origin(
        mi::mdl::IModule const *mod,
        char const             *const_name,
        char const             *expected_origin)
    {
        mi::mdl::IDefinition const *def = find_exported_definition(
            mod, const_name, mi::mdl::IDefinition::DK_CONSTANT);
        MI_CHECK(def != NULL);

        mi::mdl::IValue_struct const *s =
            mi::mdl::as<mi::mdl::IValue_struct>(def->get_constant_value());
        MI_CHECK(s != NULL);

        char const *origin = s->get_origin_identifier();
        if (expected_origin == NULL) {
            MI_CHECK(origin == NULL);
        } else {
            MI_CHECK(origin != NULL);
            MI_CHECK(strcmp(origin, expected_origin) == 0);
        }
    }

    /// Check the origin identifier of the color space of a top-level texture constant.
    ///
    /// \param expected_origin  the expected fully-qualified origin, or NULL if there should be none
    static void check_texture_color_space_origin(
        mi::mdl::IModule const *mod,
        char const             *const_name,
        char const             *expected_origin)
    {
        mi::mdl::IDefinition const *def = find_exported_definition(
            mod, const_name, mi::mdl::IDefinition::DK_CONSTANT);
        MI_CHECK(def != NULL);

        mi::mdl::IValue_texture const *tex =
            mi::mdl::as<mi::mdl::IValue_texture>(def->get_constant_value());
        MI_CHECK(tex != NULL);

        mi::mdl::IValue_struct const *cs = tex->get_color_space();
        MI_CHECK(cs != NULL);

        char const *origin = cs->get_origin_identifier();
        if (expected_origin == NULL) {
            MI_CHECK(origin == NULL);
        } else {
            MI_CHECK(origin != NULL);
            MI_CHECK(strcmp(origin, expected_origin) == 0);
        }
    }

    static mi::mdl::IModule const *load_valid_module(mi::mdl::IMDL *mdl, char const *module_name)
    {
        mi::mdl::IModule const *module =
            mdl->load_module(/*thread_context=*/NULL, module_name, /*cache=*/NULL);
        mi::base::Handle<mi::mdl::IModule const> guard(module);
        MI_CHECK(guard.is_valid_interface());
        dump_messages(guard.get());
        MI_CHECK(guard->is_valid());
        MI_CHECK(guard->access_messages().get_error_message_count() == 0);
        guard->retain();
        return guard.get();
    }

    static mi::mdl::IModule const *roundtrip_valid_module(
        mi::mdl::IMDL *mdl,
        char const    *module_name,
        bool           include_dependencies)
    {
        mi::base::Handle<mi::mdl::IModule const> mod(load_valid_module(mdl, module_name));
        mi::base::Handle<mi::mdl::IModule const> loaded(
            serialize_deserialize_module(mdl, mod.get(), include_dependencies));

        MI_CHECK(loaded.is_valid_interface());
        dump_messages(loaded.get());
        MI_CHECK(loaded->is_valid());
        MI_CHECK(loaded->access_messages().get_error_message_count() == 0);
        loaded->retain();
        return loaded.get();
    }

    static void check_serialized_color_space_simple(
        mi::mdl::IMDL *mdl,
        bool           include_dependencies)
    {
        mi::base::Handle<mi::mdl::IModule const> loaded(
            roundtrip_valid_module(mdl, "::color_space_simple", include_dependencies));

        mi::mdl::IDefinition const *def = find_exported_definition(
            loaded.get(), "test_color_space", mi::mdl::IDefinition::DK_CONSTANT);
        MI_CHECK(def != NULL);

        mi::mdl::IValue const *value = def->get_constant_value();
        MI_CHECK(value != NULL);
        MI_CHECK(value->get_kind() == mi::mdl::IValue::VK_STRUCT);

        mi::mdl::IValue_struct const *struct_value =
            static_cast<mi::mdl::IValue_struct const *>(value);
        MI_CHECK(
            struct_value->get_type()->get_predefined_id() ==
            mi::mdl::IType_struct::SID_COLOR_SPACE);

        std::string const exported = export_module(mdl, loaded.get());
        MI_CHECK(exported.find("color_space") != std::string::npos);
        MI_CHECK(exported.find("test_color_space") != std::string::npos);
    }

    void check_serialized_texture_constructors(
        mi::mdl::IMDL *mdl,
        bool           include_dependencies)
    {
        mi::base::Handle<mi::mdl::IModule const> loaded(
            roundtrip_valid_module(
                mdl, "::color_space_serialize_texture_constructor", include_dependencies));

        MI_CHECK(find_exported_definition(
            loaded.get(), "make_2d", mi::mdl::IDefinition::DK_FUNCTION) != NULL);
        MI_CHECK(find_exported_definition(
            loaded.get(), "make_3d", mi::mdl::IDefinition::DK_FUNCTION) != NULL);
        MI_CHECK(find_exported_definition(
            loaded.get(), "make_cube", mi::mdl::IDefinition::DK_FUNCTION) != NULL);
        MI_CHECK(find_exported_definition(
            loaded.get(), "make_ptex", mi::mdl::IDefinition::DK_FUNCTION) != NULL);

        check_custom_texture_values(loaded.get());

        std::string const exported = export_module(mdl, loaded.get());
        MI_CHECK(exported.find("color_space") != std::string::npos);
        MI_CHECK(exported.find("red_primary:") != std::string::npos);
        MI_CHECK(exported.find("linear_bias:") != std::string::npos);
        MI_CHECK(exported.find("gamma_mode") == std::string::npos);
        MI_CHECK(exported.find(", ::color_space::cs_g22_rec709, \"\")") != std::string::npos);
        MI_CHECK(exported.find(", custom_b, \"\")") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_srgb_rec709") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_lin_rec709") != std::string::npos);
        MI_CHECK(exported.find("::color_space::cs_data") != std::string::npos);

        // The imports already present for the named constants are retained, and the initializer
        // of a top-level color space constant is expanded instead of referring to itself.
        mi::base::Handle<mi::mdl::IMDL> reloader(mi_mdl_factory());
        MI_CHECK(reloader.is_valid_interface());
        MDL_search_path search_path;
        Scope_search_path scope(reloader.get(), search_path);
        search_path.add_path(texture_mdl_root().c_str());

        mi::base::Handle<mi::mdl::IModule const> reloaded(
            load_string_module(
                reloader.get(),
                "::color_space_export_reload",
                exported.c_str()));
        MI_CHECK(reloaded.is_valid_interface());
        dump_messages(reloaded.get());
        MI_CHECK(reloaded->is_valid());
        MI_CHECK(reloaded->access_messages().get_error_message_count() == 0);
    }

    static void check_custom_texture_values(mi::mdl::IModule const *module)
    {
        mi::mdl::IDefinition const *def_a = find_exported_definition(
            module, "custom_texture_a", mi::mdl::IDefinition::DK_CONSTANT);
        mi::mdl::IDefinition const *def_b = find_exported_definition(
            module, "custom_texture_b", mi::mdl::IDefinition::DK_CONSTANT);
        MI_CHECK(def_a != NULL);
        MI_CHECK(def_b != NULL);

        mi::mdl::IValue_texture const *texture_a =
            mi::mdl::as<mi::mdl::IValue_texture>(def_a->get_constant_value());
        mi::mdl::IValue_texture const *texture_b =
            mi::mdl::as<mi::mdl::IValue_texture>(def_b->get_constant_value());
        MI_CHECK(texture_a != NULL);
        MI_CHECK(texture_b != NULL);
        MI_CHECK(texture_a != texture_b);

        mi::mdl::IValue_struct const *color_space_a = texture_a->get_color_space();
        mi::mdl::IValue_struct const *color_space_b = texture_b->get_color_space();
        MI_CHECK(color_space_a != NULL);
        MI_CHECK(color_space_b != NULL);
        MI_CHECK(color_space_a != color_space_b);
        MI_CHECK(color_space_a->get_type()->get_predefined_id() ==
            mi::mdl::IType_struct::SID_COLOR_SPACE);

        float const expected_a[6][2] = {
            { 0.64f, 0.33f }, { 0.30f, 0.60f }, { 0.15f, 0.06f },
            { 0.3127f, 0.3290f }, { 2.2f, 0.0f }, { 0.0f, 0.0f }
        };
        for (size_t i = 0; i < 4; ++i) {
            mi::mdl::IValue_vector const *v =
                mi::mdl::as<mi::mdl::IValue_vector>(color_space_a->get_value(i));
            MI_CHECK(v != NULL);
            for (size_t j = 0; j < 2; ++j) {
                mi::mdl::IValue_float const *f =
                    mi::mdl::as<mi::mdl::IValue_float>(v->get_value(j));
                MI_CHECK(f != NULL);
                MI_CHECK(f->get_value() == expected_a[i][j]);
            }
        }
        for (size_t i = 4; i < 6; ++i) {
            mi::mdl::IValue_float const *f =
                mi::mdl::as<mi::mdl::IValue_float>(color_space_a->get_value(i));
            MI_CHECK(f != NULL);
            MI_CHECK(f->get_value() == expected_a[i][0]);
        }

        MI_CHECK(color_space_a->get_component_count() == 7);
        mi::mdl::IValue_vector const *adaptation_white =
            mi::mdl::as<mi::mdl::IValue_vector>(color_space_a->get_value(6));
        MI_CHECK(adaptation_white != NULL);
        for (size_t j = 0; j < 2; ++j) {
            mi::mdl::IValue_float const *component =
                mi::mdl::as<mi::mdl::IValue_float>(adaptation_white->get_value(j));
            MI_CHECK(component != NULL);
            MI_CHECK(component->get_value() == expected_a[3][j]);
        }

        mi::mdl::IValue_vector const *red_b =
            mi::mdl::as<mi::mdl::IValue_vector>(color_space_b->get_value(0));
        MI_CHECK(red_b != NULL);
        mi::mdl::IValue_float const *red_b_x =
            mi::mdl::as<mi::mdl::IValue_float>(red_b->get_value(0));
        MI_CHECK(red_b_x != NULL);
        MI_CHECK(red_b_x->get_value() == 0.65f);
    }

    static std::string texture_path()
    {
        return "/resources/example.png";
    }

    static std::string texture_mdl_root()
    {
        return MI::TEST::mi_src_path("prod/lib/mdl_core/tests");
    }

    /// Get a compiler interface.
    mi::mdl::IMDL *mi_mdl_factory()
    {
        return m_factory != NULL ? m_factory(true, NULL) : NULL;
    }

    /// Loads the mdl compiler library.
    bool load_mdl_compiler()
    {
#ifdef MI_PLATFORM_WINDOWS
        HMODULE handle = LoadLibrary(_T("libmdl_core.dll"));
        if (handle == NULL) {
            LPTSTR buffer   = NULL;
            LPCTSTR message = _T("unknown failure");
            DWORD error_code = GetLastError();

            if (FormatMessage(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                FORMAT_MESSAGE_IGNORE_INSERTS, 0, error_code,
                MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPTSTR)&buffer, 0, 0))
                message = buffer;
            _tprintf(_T("Failed to load library (%lu): %s\n"), error_code, message);
            if (buffer != NULL)
                LocalFree(buffer);
            return false;
        }
        void *symbol = GetProcAddress(handle, "mi_mdl_factory");
        if (symbol == NULL) {
            LPTSTR buffer   = NULL;
            LPCTSTR message = TEXT("unknown failure");
            DWORD error_code = GetLastError();

            if (FormatMessage(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                FORMAT_MESSAGE_IGNORE_INSERTS, 0, error_code,
                MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPTSTR)&buffer, 0, 0))
                message = buffer;
            _tprintf(_T("GetProcAddress error (%lu): %s\n"), error_code, message);
            if (buffer != NULL)
                LocalFree(buffer);
            return false;
        }
#else // MI_PLATFORM_WINDOWS
        void *handle = dlopen("libmdl_core.so", RTLD_LAZY);
        if (handle == NULL) {
            printf("%s\n", dlerror());
            return false;
        }
        void *symbol = dlsym(handle, "mi_mdl_factory");
        if (symbol == NULL) {
            printf("%s\n", dlerror());
            return false;
        }
#endif // MI_PLATFORM_WINDOWS
        m_dso_handle = handle;

        m_factory = (IMDL_factory *)symbol;

        return true;
    }

    /// Unloads the MDL library.
    bool unload()
    {
#ifdef MI_PLATFORM_WINDOWS
        BOOL result = FreeLibrary((HMODULE)m_dso_handle);
        if (!result) {
            LPTSTR buffer   = NULL;
            LPCTSTR message = _T("unknown failure");
            DWORD error_code = GetLastError();

            if (FormatMessage(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                FORMAT_MESSAGE_IGNORE_INSERTS, 0, error_code,
                MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPTSTR)&buffer, 0, 0))
                message = buffer;
            _tprintf(_T("Failed to unload library (%lu): %s\n"), error_code, message);
            if (buffer != NULL)
                LocalFree(buffer);
            return false;
        }
        return true;
#else
        int result = dlclose(m_dso_handle);
        if (result != 0) {
            printf("%s\n", dlerror());
            return false;
        }
        return true;
#endif
    }

private:
    /// Pointer to the DSO handle.
    void *m_dso_handle;

    typedef mi::mdl::IMDL *(IMDL_factory)(bool mat_ior_is_varying, mi::base::IAllocator *);

    /// The factory function, once the compiler is loaded.
    IMDL_factory *m_factory;
};

MI_TEST_AUTO_CASE(new MDL_color_space_test_suite);
