/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief command line options

#ifndef MDL_SDK_EXAMPLES_MDL_BROWSER_COMMAND_LINE_OPTIONS_H 
#define MDL_SDK_EXAMPLES_MDL_BROWSER_COMMAND_LINE_OPTIONS_H

#include "example_shared.h"
#include <iostream>

// Command line options structure.
struct Mdl_browser_command_line_options
{
    // search paths
    std::vector<std::string> search_paths;
    bool cache_rebuild;
    bool keep_open;
    bool no_qt_mode;
    std::string locale;

    // The constructor.
    Mdl_browser_command_line_options(int argc, const char* const* argv)
        : search_paths()
        , cache_rebuild(false)
        , keep_open(false)
        , no_qt_mode(false)
        , locale("")
        , prog_name(argv[0])
    {
        for (int i = 1; i < argc; ++i)
        {
            char const *opt = argv[i];
            if (opt[0] == '-')
            {
                // options without argument
                if (strcmp(opt, "-h") == 0 || strcmp(opt, "--help") == 0)
                    print_usage(EXIT_SUCCESS);

                else if (strcmp(opt, "-c") == 0 || strcmp(opt, "--cache_rebuild") == 0)
                    cache_rebuild = true;

                else if (strcmp(opt, "-k") == 0 || strcmp(opt, "--keep_open") == 0)
                    keep_open = true;

                else if (strcmp(opt, "--no_qt_mode") == 0)
                    no_qt_mode = true;

                // options with one argument
                else if (strcmp(opt, "-p") == 0 || strcmp(opt, "--mdl_path") == 0)
                {
                    if (i == argc - 1)
                    {
                        std::cerr << "Argument for " << opt << " missing." << std::endl;
                        print_usage();
                    }
                    search_paths.emplace_back(argv[++i]);
                }
                else if (strcmp(opt, "-l") == 0 || strcmp(opt, "--locale") == 0)
                {
                    if (i == argc - 1)
                    {
                        std::cerr << "Argument for " << opt << " missing." << std::endl;
                        print_usage();
                    }
                    locale = argv[++i];
                }
                else
                {
                    std::cerr << "Unknown option: \"" << opt << "\"." << std::endl;
                    print_usage();
                    exit(EXIT_FAILURE);
                }


            }
            else
            {
                std::cerr << "Invalid parameter." << std::endl;
                print_usage();
                exit(EXIT_FAILURE);
            }
        }
    }

    // print print_usage to help specifying the options correctly
    void print_usage(int exit_code = EXIT_FAILURE)
    {
        std::cout
            << "Usage: " << prog_name.c_str() << " [options] [<value>]\n"
            << "Options:\n"
            << "  -h|--help                     prints these usage instructions\n"
            << "  -c|--cache_rebuild            force a rebuild of the cache file\n"
            << "  -k|--keep_open                reopens the browser until the console is closed.\n"
            << "  -p|--mdl_path <path>          mdl search path, can occur multiple times.\n"
            << "  -l|--locale <val>             localization code (see ISO 639-1 standard).\n"
            << "  --no_qt_mode                  show the standalone use-case.\n"
            << std::endl;
        exit(exit_code);
    }

private:
    std::string prog_name;
};

#endif
