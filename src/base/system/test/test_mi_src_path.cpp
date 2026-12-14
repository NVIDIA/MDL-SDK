/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>
#include <fstream>

MI_TEST_AUTO_FUNCTION( verify_that_misrc_is_available_and_works )
{
    std::string const path( MI::TEST::mi_src_path("base/system/test/test_mi_src_path.cpp") );
    std::ifstream file( path.c_str() );
    MI_CHECK_MSG(file.good(), path);
}
