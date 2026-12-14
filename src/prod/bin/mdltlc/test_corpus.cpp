/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Corpus Test Suite prod/bin/mdltlc"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>
#include <mdl/compiler/compilercore/compilercore_mdl.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "test_corpus_utils.h"
#include "mdltlc_compiler.h"
#include "mdltlc_parser_rd.h"

namespace fs = std::filesystem;

namespace {

using mdltlc_test::filter_nvidia_df_rules;
using mdltlc_test::prepare_corpus_file;

struct Expected_diagnostic {
    unsigned line;
    std::string severity;
    std::string text;
    bool matched;
};

std::vector<fs::path> corpus_files(char const *phase, bool valid)
{
    fs::path dir = fs::path(MI::TEST::mi_src_path("prod/bin/mdltlc")) /
        "tests" / "corpus" / phase / (valid ? "valid" : "invalid");
    MI_CHECK(fs::is_directory(dir));
    std::vector<fs::path> files;
    for (auto const &entry : fs::recursive_directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".mdltl")
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    MI_CHECK(!files.empty());
    return files;
}

std::string read_source(fs::path const &path, std::vector<Expected_diagnostic> &expected)
{
    std::ifstream input(path, std::ios::binary);
    MI_CHECK(input.good());
    std::ostringstream buffer;
    buffer << input.rdbuf();
    MI_CHECK(!input.bad());
    std::string source = buffer.str();
    std::istringstream lines(source);
    std::string line;
    unsigned line_number = 0;
    std::regex const annotation(
        "// expect-(error|warning|hint|info)(-next-line|@([0-9]+))?: (.+)");
    while (std::getline(lines, line)) {
        ++line_number;
        std::smatch match;
        if (!std::regex_search(line, match, annotation))
            continue;
        unsigned error_line = line_number;
        if (match[2] == "-next-line")
            error_line = line_number + 1;
        else if (match[3].matched)
            error_line = unsigned(std::stoul(match[3].str()));
        MI_CHECK(error_line > 0);
        std::string text = match[4].str();
        size_t end = text.find_last_not_of(" \t\r");
        MI_CHECK(end != std::string::npos);
        text.erase(end + 1);
        expected.push_back({error_line, match[1].str(), text, false});
    }
    return source;
}

// Parse syntax-only fixtures without requiring their names to resolve.
void check_parsing(Compiler &compiler, fs::path const &path,
                   std::string const &source, bool valid)
{
    mi::base::Handle<Compilation_unit> unit = compiler.create_unit(path.string().c_str());
    std::string message;
    unsigned line = 0, column = 0;
    bool parsed = mdltlc_parse_rd(*unit.get(), source.data(), source.size(),
                                 message, line, column);
    if (parsed != valid)
        std::cout << path.string() << ":" << line << ":" << column << ": " << message << "\n";
    MI_CHECK_EQUAL(parsed, valid);
    if (!parsed) {
        MI_CHECK(!message.empty());
        MI_CHECK(line > 0 && column > 0);
    }
}

void check_compilation(Compiler &compiler, fs::path const &path,
                       std::string const &source,
                       std::vector<Expected_diagnostic> &expected,
                       bool normalize, bool lint)
{
    Compiler_options &options = compiler.get_compiler_options();
    options.set_silent(true);
    options.set_all_errors(true);
    options.set_generate(false);
    options.set_normalize_mixers(normalize);
    options.set_warn_non_normalized_mixers(normalize);
    options.set_warn_overlapping_patterns(lint);
    options.add_mdl_path(MI::TEST::mi_src_path("shaders/mdl").c_str());
    options.add_mdl_path(MI::TEST::mi_src_path("prod/bin/mdltlc/tests/corpus/modules").c_str());
    options.add_filename(path.string().c_str());
    unsigned error_count = 0;
    compiler.run(error_count);

    unsigned diagnostic_count = 0;
    bool check_all = source.find("// check-all-diagnostics") != std::string::npos;
    size_t expected_errors = std::count_if(expected.begin(), expected.end(),
        [](Expected_diagnostic const &d) { return d.severity == "error"; });
    for (Message const *message : compiler.get_messages()) {
        if (!check_all && message->get_severity() != Message::SEV_ERROR &&
            std::none_of(expected.begin(), expected.end(),
                [message](Expected_diagnostic const &d) {
                    return d.severity == message->get_severity_str();
                }))
            continue;
        ++diagnostic_count;
        auto match = std::find_if(expected.begin(), expected.end(),
            [message](Expected_diagnostic const &error) {
                return !error.matched && error.line == unsigned(message->get_line()) &&
                    error.severity == message->get_severity_str() &&
                    std::string(message->get_message()).find(error.text) != std::string::npos;
            });
        if (match == expected.end())
            std::cout << path.string() << ":" << message->get_line() << ":"
                      << message->get_column() << ": unexpected "
                      << message->get_severity_str() << ": "
                      << message->get_message() << "\n";
        MI_CHECK(match != expected.end());
        if (match != expected.end())
            match->matched = true;
        MI_CHECK_EQUAL(std::string(message->get_filename()), path.string());
        MI_CHECK(message->get_column() > 0);
        MI_CHECK(message->has_source_excerpt());
        std::string underline(message->get_source_underline());
        MI_CHECK_EQUAL(underline.find('^'), size_t(message->get_column() - 1));
        std::ifstream input(path);
        MI_CHECK(input.good());
        std::string source_line;
        for (int line = 0; line < message->get_line(); ++line)
            MI_CHECK(bool(std::getline(input, source_line)));
        if (!source_line.empty() && source_line.back() == '\r')
            source_line.pop_back();
        MI_CHECK_EQUAL(std::string(message->get_source_line()), source_line);
    }
    for (Expected_diagnostic const &error : expected) {
        if (!error.matched)
            std::cout << path.string() << ":" << error.line
                      << ": missing " << error.severity << ": " << error.text << "\n";
        MI_CHECK(error.matched);
    }
    MI_CHECK_EQUAL(error_count, expected_errors);
    MI_CHECK_EQUAL(diagnostic_count, expected.size());
}

void run_corpus(char const *phase, bool valid, bool parsing_only,
                bool normalize = false, bool lint = false)
{
    for (fs::path const &fixture : corpus_files(phase, valid)) {
        std::cout << "Corpus: " << fixture.string() << "\n";
        fs::path path = prepare_corpus_file(fixture);
        std::vector<Expected_diagnostic> expected;
        std::string source = read_source(path, expected);
        bool has_errors = std::any_of(expected.begin(), expected.end(),
            [](Expected_diagnostic const &d) { return d.severity == "error"; });
        MI_CHECK_EQUAL(has_errors, !valid);
        mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
        mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
        mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
        // Semantic failures must first pass parsing. Parsing failures must
        // be rejected, then produce the annotated compiler diagnostic.
        check_parsing(*compiler.get(), path, source, !parsing_only || valid);
        if (!parsing_only || !valid)
            check_compilation(*compiler.get(), path, source, expected, normalize, lint);
    }
}

} // anonymous namespace

MI_TEST_AUTO_FUNCTION( test_nvidia_df_filter_removes_excluded_lines )
{
    std::string source =
        "before\n"
        "// nvidia::df rules start\n"
        "excluded\n"
        "// nvidia::df rules end\n"
        "between\n"
        "// nvidia::df rules start\n"
        "excluded again\n"
        "// nvidia::df rules end\n"
        "after\n";
    MI_CHECK_EQUAL(filter_nvidia_df_rules(source), std::string("before\nbetween\nafter\n"));
}

MI_TEST_AUTO_FUNCTION( test_parsing_valid_corpus )
{
    run_corpus("parsing", true, true);
}

MI_TEST_AUTO_FUNCTION( test_parsing_invalid_corpus )
{
    run_corpus("parsing", false, true);
}

MI_TEST_AUTO_FUNCTION( test_type_checking_valid_corpus )
{
    run_corpus("type_checking", true, false);
}

MI_TEST_AUTO_FUNCTION( test_type_checking_invalid_corpus )
{
    run_corpus("type_checking", false, false);
}

MI_TEST_AUTO_FUNCTION( test_normalization_valid_corpus )
{
    run_corpus("normalization", true, false, true);
}

MI_TEST_AUTO_FUNCTION( test_linting_invalid_corpus )
{
    run_corpus("linting", false, false, true, true);
}

// Retain the shared-compiler regression formerly in test_basics, using the
// independent semantic corpus rather than the golden-test input list.
MI_TEST_AUTO_FUNCTION( test_multiple_compilation_units )
{
    mi::base::Handle<mi::mdl::IMDL> imdl(mi::mdl::initialize(true));
    mi::mdl::Allocator_builder builder(imdl->get_mdl_allocator());
    mi::base::Handle<Compiler> compiler(builder.create<Compiler>(imdl.get()));
    Compiler_options &options = compiler->get_compiler_options();
    options.set_silent(true);
    options.set_generate(false);
    options.add_mdl_path(MI::TEST::mi_src_path("shaders/mdl").c_str());
    options.add_mdl_path(MI::TEST::mi_src_path("prod/bin/mdltlc/tests/corpus/modules").c_str());
    for (fs::path const &path : corpus_files("type_checking", true))
        options.add_filename(prepare_corpus_file(path).string().c_str());
    unsigned errors = 0;
    compiler->run(errors);
    MI_CHECK_EQUAL(errors, 0);
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
