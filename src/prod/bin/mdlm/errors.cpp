/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#include "errors.h"
#include "application.h"
#include <iostream>
using namespace mdlm;
using std::vector;
using std::string;
using std::map;
using std::cerr;
using std::endl;

map<Errors::MDLM_ERROR_CODE, string> Errors::the_error_table =
{
      { ERR_UNKNOW, "Unknown failure" }
    , { ERR_PARSING_ARGUMENTS, "Failed to parse command line arguments" }
    , { ERR_INIT_FAILURE, "Failed to initialize application" }
    , { ERR_MODULE_PATH_FAILURE, "Failed to modify MDL module search path" }
    , { ERR_UNIT_TEST, "Unit test error" }
    , { ERR_ARCHIVE_FAILURE, "Archive failure" }
};

void Errors::ouput_error(MDLM_ERROR_CODE code, const std::string & extra_optional_error_string)
{
    map<Errors::MDLM_ERROR_CODE, string>::iterator it = the_error_table.find(code);
    if (it == the_error_table.end())
    {
        code = ERR_UNKNOW;
    }
    cerr << Application::theApp().name() << ": " << the_error_table[code];
    if (!extra_optional_error_string.empty())
    {
        cerr << " (" << extra_optional_error_string << ")";
    }
    cerr << endl;
}
