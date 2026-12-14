/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/shared/utils/main_utf8.h
//
// Methods to deal with UTF8-encoded command-line arguments.
//
// Be carefule with additional dependencies. This file is also used standalone without linking
// the entire shared project.

#ifndef EXAMPLE_SHARED_UTILS_MAIN_UTF8_H
#define EXAMPLE_SHARED_UTILS_MAIN_UTF8_H

#include <mi/base.h>

#include <cassert>

#ifdef MI_PLATFORM_WINDOWS

// Use main_utf8(int,char*[]) as entry point.
#define MAIN_UTF8 main_utf8

// Define wmain() to translate command-line arguments to UTF8 and pass them to main_utf().
// Set console output page to UTF8.
#define COMMANDLINE_TO_UTF8 \
    int wmain( int argc, wchar_t* argv[]) { \
        char** argv_utf8 = new char*[argc]; \
        for( int i = 0; i < argc; i++) { \
            LPWSTR warg = argv[i]; \
            DWORD size = WideCharToMultiByte( CP_UTF8, 0, warg, -1, NULL, 0, NULL, NULL); \
            assert( size > 0); \
            argv_utf8[i] = new char[size]; \
            DWORD result = WideCharToMultiByte( \
                CP_UTF8, 0, warg, -1, argv_utf8[i], size, NULL, NULL); \
            assert( result > 0); \
        } \
        SetConsoleOutputCP( CP_UTF8); \
        int result = main_utf8( argc, argv_utf8); \
        for( int i = 0; i < argc; i++) \
            delete[] argv_utf8[i]; \
        delete[] argv_utf8; \
        return result; \
    }

#else // MI_PLATFORM_WINDOWS

// Use main(int,char*[]) as entry point.
#define MAIN_UTF8 main

// No conversion/code page changes needed.
#define COMMANDLINE_TO_UTF8

#endif // MI_PLATFORM_WINDOWS

#endif // EXAMPLE_SHARED_UTILS_MAIN_UTF8_H
