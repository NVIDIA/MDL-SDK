/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDLTLC_TEST_CORPUS_UTILS_H
#define MDLTLC_TEST_CORPUS_UTILS_H

#include <base/system/test/i_test_auto_case.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace mdltlc_test {
namespace fs = std::filesystem;

// Remove excluded lines, matching the open source release's strip_mdltl_file.py.
// Markers must form complete, separate pairs.
inline std::string filter_nvidia_df_rules(std::string const &source)
{
    std::istringstream input(source);
    std::ostringstream output;
    std::string line;
    bool skipping = false;
    while (std::getline(input, line)) {
        if (line.find("nvidia::df rules start") != std::string::npos) {
            MI_CHECK(!skipping);
            skipping = true;
        } else if (line.find("nvidia::df rules end") != std::string::npos) {
            MI_CHECK(skipping);
            skipping = false;
        } else if (!skipping) {
            output << line << '\n';
        }
    }
    MI_CHECK(!skipping);
    return output.str();
}

// Materialize filtered input only when needed. Both parser preflight and the
// compiler (including the shared-compiler test) must see the same source.
inline fs::path prepare_corpus_file(fs::path const &path,
    char const *filtered_directory = "corpus_filtered")
{
    std::ifstream input(path, std::ios::binary);
    MI_CHECK(input.good());
    std::ostringstream buffer;
    buffer << input.rdbuf();
    MI_CHECK(!input.bad());
    std::string source = buffer.str();
    if (source.find("nvidia::df rules start") == std::string::npos &&
        source.find("nvidia::df rules end") == std::string::npos)
        return path;

    std::string filtered = filter_nvidia_df_rules(source);
    fs::path root = fs::path(MI::TEST::mi_src_path("prod/bin/mdltlc")) / "tests" / "corpus";
    fs::path output_path = fs::current_path() / filtered_directory / fs::relative(path, root);
    fs::create_directories(output_path.parent_path());
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    MI_CHECK(output.good());
    output << filtered;
    output.close();
    MI_CHECK(output.good());
    return output_path;
}

} // namespace mdltlc_test

#endif
