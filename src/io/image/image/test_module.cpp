/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/image/image"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include "i_image.h"

#include <base/lib/log/i_log_module.h>
#include <base/lib/plug/i_plug.h>
#include <base/system/main/access_module.h>

#include <prod/lib/neuray/test_shared.h>

using namespace MI;

MI_TEST_AUTO_FUNCTION( test_module )
{
    SYSTEM::Access_module<LOG::Log_module> log_module( false);

    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    MI_CHECK( plug_module->load_library( plugin_path_dds));
    MI_CHECK( plug_module->load_library( plugin_path_openimageio));

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    image_module->dump();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

