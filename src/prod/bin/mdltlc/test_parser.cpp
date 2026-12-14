/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Parser Test Suite prod/bin/mdltlc"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>
#include <mi/mdl/mdl_mdl.h>

#include <mdl/compiler/compilercore/compilercore_mdl.h>

#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "mdltlc_compiler.h"
#include "mdltlc_parser_rd.h"
#include "mdltlc_values.h"

static bool parse_rd_for_test(
    char const  *source,
    std::string &error_message,
    unsigned    &error_line,
    unsigned    &error_column)
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::IAllocator *allocator = imdl->get_mdl_allocator();
    mi::mdl::Allocator_builder builder(allocator);

    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<rd-test>");

    return mdltlc_parse_rd(
        *unit.get(),
        source,
        strlen(source),
        error_message,
        error_line,
        error_column);
}

MI_TEST_AUTO_FUNCTION( test_recursive_descent_parser_focused_constructs )
{
    char const *source =
        "rules Focus bottomup {\n"
        "  import ::Custom::Module;\n"
        "  /* outer /* nested */ comment */\n"
        "  matched ~ bsdf_mix_2(_ [[ x ~ diffuse_reflection_bsdf(_, _) ]], _, _, bsdf())\n"
        "    --> option(global_float_ior@float)\n"
        "    repeat_rules if (a <= b) && (c >= d) || (e == f) || (g != h)\n"
        "    where\n"
        "      q = ((1 << 2) + (4 >> 1) + (8 >>> 1))\n"
        "      r = (++pre + post-- + (+u) + (-v) + (~w) + (!flag))\n"
        "      s = math::foo(0x10, 077, .5, 1., 2.0e+3, \"str\\n\")\n"
        "    debug_name \"focused\"\n"
        "    debug_print(matched, q, r)\n"
        "    deadrule;\n"
        "  bsdf() --> bsdf() [[ assigned = color(1.0), patterned ~ diffuse_reflection_bsdf(_, _) ]]\n"
        "    skip_recursion maybe true; // line comment\n"
        "  postcond nonode(bsdf) || match(diffuse_reflection_bsdf(_, _));\n"
        "}\n";

    std::string error_message;
    unsigned error_line = 0;
    unsigned error_column = 0;
    bool parsed = parse_rd_for_test(source, error_message, error_line, error_column);
    if (!parsed) {
        std::cout << "recursive descent parser error at "
                  << error_line << ":" << error_column << ": "
                  << error_message << "\n";
    }
    MI_CHECK(parsed);
}

MI_TEST_AUTO_FUNCTION( test_utf8_locations_and_optional_bom )
{
    char const *sources[] = {
        "",
        "rules R bottomup { bsdf() --> bsdf(); }",
        u8"/* \u00E9 */ rules R bottomup { bsdf() --> bsdf(); }",
        u8"/* \u20AC */ rules R bottomup { bsdf() --> bsdf(); }",
        u8"/* \U0001F600 */ rules R bottomup { bsdf() --> bsdf(); }",
        u8"rules R bottomup { bsdf() --> bsdf() [[ text = \"\u00E9 \u20AC \U0001F600\" ]]; }",
        "rules R bottomup { bsdf() --> bsdf() [[ text = \""
            "\xC2\x80\xDF\xBF\xE0\xA0\x80\xED\x9F\xBF\xEE\x80\x80\xEF\xBF\xBF"
            "\xF0\x90\x80\x80\xF4\x8F\xBF\xBF\" ]]; }",
        u8"rules R bottomup { bsdf() --> bsdf() [[ text = \"\\\u00E9\" ]]; }",
        u8"/* \u00E9 /* \u20AC */ \U0001F600 */\trules R bottomup { bsdf() --> bsdf(); }",
        u8"// \u00E9\r\nrules R bottomup {\r\n /* \U0001F600 */ bsdf() --> bsdf();\r\n}",
        u8"// \u20AC\rrules R bottomup { bsdf() --> bsdf(); }"
    };
    // Locations count Unicode characters, skip the BOM, and treat CRLF/CR as newlines.
    struct { unsigned ruleset_line, ruleset_column, rule_line, rule_column; } locations[] = {
        {0, 0, 0, 0}, {1, 9, 1, 27}, {1, 17, 1, 35}, {1, 17, 1, 35},
        {1, 17, 1, 35}, {1, 9, 1, 27}, {1, 9, 1, 27}, {1, 9, 1, 27},
        {1, 27, 1, 45}, {2, 9, 3, 17}, {2, 9, 2, 27}
    };
    static_assert(sizeof(sources) / sizeof(sources[0]) == sizeof(locations) / sizeof(locations[0]));
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    for (size_t i = 0; i < sizeof(sources) / sizeof(sources[0]); ++i) {
        for (bool bom : { false, true }) {
            std::string source = bom ? "\xEF\xBB\xBF" : "";
            source += sources[i];
            mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<utf8>");
            std::string message;
            unsigned line = 0, column = 0;
            bool parsed = mdltlc_parse_rd(*unit.get(), source.data(), source.size(),
                                          message, line, column);
            if (!parsed)
                std::cout << "UTF-8 input rejected at " << line << ":" << column
                          << ": " << message << "\n";
            MI_CHECK(parsed);
            if (i == 0) {
                MI_CHECK(unit->get_rulesets().empty());
                continue;
            }
            MI_CHECK_EQUAL(unit->get_rulesets().size(), 1u);
            Ruleset const *ruleset = unit->get_rulesets().front();
            MI_CHECK_EQUAL(std::string(ruleset->get_name()), std::string("R"));
            MI_CHECK_EQUAL(ruleset->get_location().get_line(), locations[i].ruleset_line);
            MI_CHECK_EQUAL(ruleset->get_location().get_column(), locations[i].ruleset_column);
            MI_CHECK_EQUAL(ruleset->get_rules().size(), 1u);
            Rule const *rule = ruleset->get_rules().front();
            MI_CHECK_EQUAL(rule->get_location().get_line(), locations[i].rule_line);
            MI_CHECK_EQUAL(rule->get_location().get_column(), locations[i].rule_column);
        }
    }
}

MI_TEST_AUTO_FUNCTION( test_utf8_error_columns )
{
    struct { char const *source; unsigned column; } cases[] = {
        { u8"/* \u00E9 \u20AC \U0001F600 */ rules R bottomup { bsdf() --> ; }", 43 },
        { u8"rules R bottomup { bsdf() --> bsdf() [[ text = \"\u00E9\" ]] }", 55 }
    };
    for (auto const &test : cases) {
        for (bool bom : { false, true }) {
            std::string source = bom ? "\xEF\xBB\xBF" : "";
            source += test.source;
            std::string message;
            unsigned line = 0, column = 0;
            MI_CHECK(!parse_rd_for_test(source.c_str(), message, line, column));
            MI_CHECK(!message.empty());
            MI_CHECK_EQUAL(line, 1u);
            MI_CHECK_EQUAL(column, test.column);
        }
    }
}

MI_TEST_AUTO_FUNCTION( test_bom_is_skipped_only_when_complete_and_at_start )
{
    struct {
        char const *source;
        char const *message;
    } cases[] = {
        { "\xEF", "invalid UTF-8 sequence" },
        { "\xEF\xBB", "invalid UTF-8 sequence" },
        { "\xEF\xBB" "rules R bottomup {}", "invalid UTF-8 sequence" },
        { "\xEF\xBB\xBF\xEF\xBB\xBF" "rules R bottomup {}",
          "non-ASCII character outside string or comment" },
        { "rules R bottomup {\xEF\xBB\xBF}",
          "non-ASCII character outside string or comment" }
    };
    for (auto const &test : cases) {
        std::string message;
        unsigned line = 0, column = 0;
        MI_CHECK(!parse_rd_for_test(test.source, message, line, column));
        MI_CHECK_EQUAL(message, std::string(test.message));
    }
}

MI_TEST_AUTO_FUNCTION( test_malformed_utf8_is_rejected_in_strings_and_comments )
{
    char const *invalid[] = {
        "\x80", "\xBF",                         // stray continuation bytes
        "\xC0\x80", "\xC1\xBF",                 // overlong two-byte sequences
        "\xE0\x80\x80", "\xE0\x9F\xBF",         // overlong three-byte sequences
        "\xF0\x80\x80\x80", "\xF0\x81\x80\x80", // overlong four-byte sequences
        "\xF0\x8F\xBF\xBF",                     // overlong encoding of U+FFFF
        "\xED\xA0\x80", "\xED\xBF\xBF",         // surrogate code points
        "\xF4\x90\x80\x80", "\xF5\x80\x80\x80", // above U+10FFFF
        "\xF8\x88\x80\x80\x80", "\xFE", "\xFF", // unsupported leading bytes
        "\xC2", "\xE0", "\xE0\xA0", "\xF0", "\xF0\x90", "\xF0\x90\x80",
        "\xC2x", "\xE1\x80x", "\xF1\x80\x80x" // invalid continuation bytes
    };
    struct {
        char const *prefix;
        char const *suffix;
        bool escaped;
    } contexts[] = {
        { "    bsdf() --> bsdf() [[ text = \"", "\" ]];\n}", false },
        { "    bsdf() --> bsdf() [[ text = \"", "\" ]];\n}", true },
        { "    // ", "\n}", false },
        { "    /* ", " */\n}", false },
        { "    /* outer /* ", " */ */\n}", false },
        { "    // ", "", false } // truncated sequences at physical EOF
    };
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    for (char const *bytes : invalid) {
        for (auto const &context : contexts) {
            for (bool bom : { false, true }) {
                std::string source = bom ? "\xEF\xBB\xBF" : "";
                source += "rules R bottomup {\r\n";
                source += context.prefix;
                source += u8"\u00E9"; // the error column must count this as one character
                if (context.escaped)
                    source += '\\';
                source += bytes;
                source += context.suffix;
                mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<invalid-utf8>");
                std::string message;
                unsigned line = 0, column = 0;
                MI_CHECK(!mdltlc_parse_rd(*unit.get(), source.data(), source.size(),
                                         message, line, column));
                MI_CHECK_EQUAL(message, std::string("invalid UTF-8 sequence"));
                MI_CHECK_EQUAL(line, 2u);
                MI_CHECK_EQUAL(column, unsigned(std::strlen(context.prefix) + 2 + context.escaped));
            }
        }
        // Malformed input outside a string/comment must also be an encoding
        // error, rather than being discarded or misdiagnosed as punctuation.
        std::string message;
        unsigned line = 0, column = 0;
        MI_CHECK(!parse_rd_for_test(bytes, message, line, column));
        MI_CHECK_EQUAL(message, std::string("invalid UTF-8 sequence"));
        MI_CHECK_EQUAL(line, 1u);
        MI_CHECK_EQUAL(column, 1u);
    }
}

MI_TEST_AUTO_FUNCTION( test_non_ascii_is_forbidden_outside_strings_and_comments )
{
    char const *sources[] = {
        u8"rules Caf\u00E9 bottomup {}",
        u8"rules R bottomup { \u20AC() --> bsdf(); }",
        u8"\u00A0rules R bottomup {}",
        u8"\U0001F600",
        "rules R bottomup {\xEF\xBB\xBF}"
    };
    for (char const *source : sources) {
        std::string message;
        unsigned line = 0, column = 0;
        MI_CHECK(!parse_rd_for_test(source, message, line, column));
        MI_CHECK_EQUAL(message, std::string("non-ASCII character outside string or comment"));
    }
}

// Check decoded values against their expected bytes and after pretty-printing.
static void check_string_literal_value(char const *literal, char const *expected)
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    std::string token = literal;
    // Also parse the pretty-printed value to check quoting and escaping.
    for (unsigned pass = 0; pass < 2; ++pass) {
        mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<string-value>");
        std::string source = "rules R bottomup { node() --> " + token + "; }";
        std::string message;
        unsigned line = 0, column = 0;
        MI_CHECK(mdltlc_parse_rd(*unit.get(), source.data(), source.size(), message, line, column));
        MI_CHECK_EQUAL(unit->get_rulesets().size(), 1u);
        Rule const *rule = unit->get_rulesets().front()->get_rules().front();
        MI_CHECK(rule != nullptr);
        Expr_literal const *expr = as<Expr_literal>(rule->get_rhs());
        MI_CHECK(expr != nullptr);
        Value_string const *value = as<Value_string>(expr->get_value());
        MI_CHECK(value != nullptr);
        MI_CHECK_EQUAL(std::string(value->get_value()), std::string(expected));
        mi::mdl::Memory_arena arena(imdl->get_mdl_allocator());
        std::ostringstream text;
        pp::Pretty_print printer(arena, text, pp::Pretty_print::LARGE_LINE_WIDTH);
        expr->pp(printer);
        token = text.str();
        MI_CHECK(token.find_first_of("\a\b\f\r\n\t") == std::string::npos);
    }
}

MI_TEST_AUTO_FUNCTION( test_string_literal_excludes_delimiters )
{
    check_string_literal_value("\"hello\"", "hello");
}

MI_TEST_AUTO_FUNCTION( test_empty_string_literal_value )
{
    check_string_literal_value("\"\"", "");
}

MI_TEST_AUTO_FUNCTION( test_string_literal_decodes_escapes )
{
    check_string_literal_value(R"mdl("hello\nworld\t\"quoted\"\\\a\b\f\r\'")mdl",
                               "hello\nworld\t\"quoted\"\\\a\b\f\r'");
}

MI_TEST_AUTO_FUNCTION( test_string_literal_preserves_utf8_value )
{
    check_string_literal_value(u8"\"\u00E9 \u20AC \U0001F600\"",
                               u8"\u00E9 \u20AC \U0001F600");
}

MI_TEST_AUTO_FUNCTION( test_string_literal_preserves_unknown_escapes )
{
    check_string_literal_value(R"mdl("unknown\q")mdl", "unknown\\q");
    check_string_literal_value(R"mdl("literal\0")mdl", "literal\\0");
    check_string_literal_value(u8"\"\\\u00E9\"", u8"\\\u00E9");
}

MI_TEST_AUTO_FUNCTION( test_debug_name_decodes_string_literal )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    char const *source =
        R"mdl(rules R bottomup { bsdf() --> bsdf() debug_name "line\n\"quoted\"\\"; })mdl";
    mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<debug-name>");
    std::string message;
    unsigned line = 0, column = 0;
    MI_CHECK(mdltlc_parse_rd(*unit.get(), source, std::strlen(source), message, line, column));
    Rule const *rule = unit->get_rulesets().front()->get_rules().front();
    MI_CHECK(rule != nullptr);
    MI_CHECK_EQUAL(std::string(rule->get_rule_name()), std::string("line\n\"quoted\"\\"));
}

MI_TEST_AUTO_FUNCTION( test_cpp_string_encoding_preserves_utf8_bytes )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Memory_arena arena(imdl->get_mdl_allocator());
    std::ostringstream text;
    pp::Pretty_print printer(arena, text);
    printer.escaped_string(u8"\u00E97 \u20ACa \U0001F600F\n\"\\");
    MI_CHECK_EQUAL(text.str(),
        std::string("\\303\\2517 \\342\\202\\254a \\360\\237\\230\\200F\\n\\\"\\\\"));

    // This is the emitted C++ spelling. The compiler must produce exactly the
    // original UTF-8 bytes, including ASCII digits/hex digits after an escape.
    char const emitted[] = "\303\2517 \342\202\254a \360\237\230\200F\n\"\\";
    unsigned char const expected[] = {
        0xc3, 0xa9, '7', ' ', 0xe2, 0x82, 0xac, 'a', ' ',
        0xf0, 0x9f, 0x98, 0x80, 'F', '\n', '"', '\\', 0
    };
    MI_CHECK_EQUAL(sizeof(emitted), sizeof(expected));
    MI_CHECK(std::memcmp(emitted, expected, sizeof(expected)) == 0);
}

static void check_embedded_nul_rejected(char const *prefix, char const *suffix)
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<embedded-nul>");
    std::string source = "rules R bottomup {\n";
    source += prefix;
    source.push_back('\0');
    source += suffix;
    source += "\n}\n";
    std::string message;
    unsigned line = 0, column = 0;
    // Pass the byte length explicitly; strlen would hide the offending input.
    MI_CHECK(!mdltlc_parse_rd(*unit.get(), source.data(), source.size(), message, line, column));
    MI_CHECK(message.find("NUL") != std::string::npos);
    MI_CHECK_EQUAL(line, 2u);
    MI_CHECK_EQUAL(column, unsigned(std::strlen(prefix) + 1));
}

MI_TEST_AUTO_FUNCTION( test_string_literal_rejects_embedded_nul )
{
    check_embedded_nul_rejected("    bsdf() --> bsdf() [[ text = \"before", "after\" ]];");
}

MI_TEST_AUTO_FUNCTION( test_debug_name_rejects_embedded_nul )
{
    check_embedded_nul_rejected("    bsdf() --> bsdf() debug_name \"before", "after\";");
}

MI_TEST_AUTO_FUNCTION( test_escaped_string_literal_rejects_embedded_nul )
{
    check_embedded_nul_rejected("    bsdf() --> bsdf() [[ text = \"before\\", "after\" ]];");
}

MI_TEST_AUTO_FUNCTION( test_comments_reject_embedded_nul )
{
    check_embedded_nul_rejected("    // before", "after");
    check_embedded_nul_rejected("    /* before", "after */");
}

MI_TEST_AUTO_FUNCTION( test_source_rejects_embedded_nul_outside_string )
{
    check_embedded_nul_rejected("    ", "bsdf() --> bsdf();");
}

// Source locations and redundant parentheses may change in a round trip, but
// the operator tree must retain its grouping and prefix/postfix operators.
static void check_operator_tree(Expr const *expected, Expr const *actual)
{
    MI_CHECK_EQUAL(expected->get_kind(), actual->get_kind());
    if (auto unary = as<Expr_unary>(expected))
        MI_CHECK_EQUAL(unary->get_operator(), as<Expr_unary>(actual)->get_operator());
    if (auto binary = as<Expr_binary>(expected))
        MI_CHECK_EQUAL(binary->get_operator(), as<Expr_binary>(actual)->get_operator());
    MI_CHECK_EQUAL(expected->get_sub_expression_count(), actual->get_sub_expression_count());
    for (size_t i = 0; i < expected->get_sub_expression_count(); ++i)
        check_operator_tree(expected->get_sub_expression(i), actual->get_sub_expression(i));
}

static void check_expression_printing(char const *expression, char const *expected)
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<expression-printing>");
    std::string source = std::string("rules R bottomup { node() --> ") + expression + "; }";
    std::string message;
    unsigned line = 0, column = 0;
    MI_CHECK(mdltlc_parse_rd(*unit.get(), source.data(), source.size(), message, line, column));
    Rule const *rule = unit->get_rulesets().front()->get_rules().front();
    MI_CHECK(rule != nullptr);
    mi::mdl::Memory_arena arena(imdl->get_mdl_allocator());
    std::ostringstream text;
    pp::Pretty_print printer(arena, text, pp::Pretty_print::LARGE_LINE_WIDTH);
    rule->get_rhs()->pp(printer);
    MI_CHECK_EQUAL(text.str(), std::string(expected));

    source = "rules R bottomup { node() --> " + text.str() + "; }";
    mi::base::Handle<Compilation_unit> reparsed = compiler->create_unit("<reparsed-expression>");
    MI_CHECK(mdltlc_parse_rd(*reparsed.get(), source.data(), source.size(), message, line, column));
    check_operator_tree(rule->get_rhs(),
        reparsed->get_rulesets().front()->get_rules().front()->get_rhs());
}

MI_TEST_AUTO_FUNCTION( test_unary_printing_preserves_operand_grouping )
{
    check_expression_printing("-(1 + 2)", "-(1 + 2)");
    check_expression_printing("!(a && b)", "!(a && b)");
    check_expression_printing("~(a | b)", "~(a | b)");
    check_expression_printing("-(-a)", "-(-a)");
    check_expression_printing("+(+a)", "+(+a)");
    check_expression_printing("-(--a)", "-(--a)");
    check_expression_printing("(-a)++", "(-a)++");
    check_expression_printing("(-a).field", "(-a).field");
    check_expression_printing("(-a)[0]", "(-a)[0]");
}

MI_TEST_AUTO_FUNCTION( test_conditional_printing_preserves_precedence )
{
    check_expression_printing("(true ? 1 : 2) == 1", "(true ? 1 : 2) == 1");
    check_expression_printing("1 + (a ? 2 : 3)", "1 + (a ? 2 : 3)");
    check_expression_printing("-(a ? 1 : 2)", "-(a ? 1 : 2)");
    check_expression_printing("(a ? b : c) ? d : e", "(a ? b : c) ? d : e");
    check_expression_printing("a ? (b ? c : d) : e", "a ? b ? c : d : e");
    check_expression_printing("a ? b : (c ? d : e)", "a ? b : c ? d : e");
    check_expression_printing("(a ? b : c)[0]", "(a ? b : c)[0]");
}

MI_TEST_AUTO_FUNCTION( test_distinct_guard_groupings_have_distinct_rule_ids )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::IAllocator *allocator = imdl->get_mdl_allocator();
    mi::mdl::Allocator_builder builder(allocator);
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    mi::base::Handle<Compilation_unit> unit = compiler->create_unit("<rule-ids>");
    char const *source =
        "rules R bottomup {\n"
        "    bsdf() --> bsdf() if -(1 + 2) == -3;\n"
        "    bsdf() --> bsdf() if -1 + 2 == -3;\n"
        "}\n";
    std::string message;
    unsigned line = 0, column = 0;
    MI_CHECK(mdltlc_parse_rd(*unit.get(), source, std::strlen(source), message, line, column));
    // The public accessor is const, but calc_hash caches the ID on each rule.
    Ruleset *ruleset = const_cast<Ruleset *>(unit->get_rulesets().front());
    MI_CHECK_EQUAL(ruleset->get_rules().size(), 2u);
    Rule_list::iterator it(ruleset->get_rules().begin());
    unsigned first = it->calc_hash(allocator, ruleset->get_name());
    ++it;
    unsigned second = it->calc_hash(allocator, ruleset->get_name());
    MI_CHECK(first != second);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
