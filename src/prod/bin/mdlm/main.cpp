/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include <utils/main_utf8.h>

#include "application.h"
#include "errors.h"
#include "util.h"
#include "command.h"

#if defined(DEBUG)
#include "version_helper.h"
#include "util.h"
#include "options.h"
#include "archive.h"
#endif

using namespace mdlm;

int MAIN_UTF8(int argc, char* argv[])
{
    check_success2(Application::theApp().initialize(argc, argv) == 0, Errors::ERR_INIT_FAILURE);
    Util::log_info("Application started");

#if defined(DEBUG)
    Version::Test();
    MDLM_option_parser::Test();
    Archive::Test();
#endif

    Command * command = Application::theApp().get_command();

    if (!command)
    {
        Util::log_error("Unknown command, missing command or invalid number of parameters");
        return -1;
    }

    int rtn_code = command->execute();

    Application::theApp().shutdown();

    return rtn_code;
}

// Converts a command line arguments to UTF8 on Windows
COMMANDLINE_TO_UTF8
