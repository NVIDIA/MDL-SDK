/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef IO_IMAGE_IMAGE_TEST_SHARED_H
#define IO_IMAGE_IMAGE_TEST_SHARED_H

#include <cstdlib>
#include <filesystem>
#include <string>

#include <base/system/test/i_test_case.h>

void MI_CHECK_IMG_DIFF(
    const char* image1, const char* image2, bool strict = true, bool approve_failed = false)
{

    // The path containing idiff is provided by the CTest environment.
#ifdef MI_PLATFORM_WINDOWS
    std::string command = "idiff.exe";
#else
    std::string command = "idiff";
#endif


#if defined( MI_ARCH_ARM_64) && (defined( MI_PLATFORM_MACOSX) || (defined( MI_PLATFORM_LINUX) && defined( NDEBUG)))
    command += strict ? " -fail 0.00071" : " -fail 0.01 -failpercent 0.01";
#else
    command += strict ? " -fail 0.000016" : " -fail 0.01 -failpercent 0.01";
#endif
    command += " -a ";
    command += image1;
    command += " ";
    command += image2;
    std::cout << std::flush;
    int result = system( command.c_str());
#ifdef MI_PLATFORM_WINDOWS
    bool failed = result != 0;
#else
    int exitcode = WEXITSTATUS( result);
    MI_CHECK_MSG( exitcode != 127, "failed to execute idiff");
    bool failed = exitcode != 0;
#endif
    if( failed && approve_failed) {
        std::cout << "Approving reference image \"" << image2 << "\"." << std::endl;
        std::filesystem::copy_file(
            image1, image2, std::filesystem::copy_options::overwrite_existing);
        return;
    }
    MI_CHECK_MSG( !failed, "image comparison failed");
}

void MI_CHECK_IMG_DIFF(
    const std::string& image1,
    const std::string& image2,
    bool strict = true,
    bool approve_failed = false)
{
    MI_CHECK_IMG_DIFF( image1.c_str(), image2.c_str(), strict, approve_failed);
}

#endif // IO_IMAGE_IMAGE_TEST_SHARED_H

