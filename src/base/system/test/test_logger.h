/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure

#ifndef BASE_SYSTEM_TEST_LOGGER_H
#define BASE_SYSTEM_TEST_LOGGER_H

#include "i_test_case.h"
#include <base/lib/log/i_log_logger.h>
#include <cstdio>
#include <cstdarg>
#include <sstream>

namespace MI { namespace TEST {

struct Mod_log : public LOG::ILogger
{
    typedef MI::SYSTEM::Module_id       Module_id;
    typedef MI::LOG::Mod_log::Category  Category;
    typedef MI::LOG::Mod_log::Prefix    Prefix;

    void fatal(Module_id mid, Category cid, int errcode, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, errcode, 0, fmt, args);
        va_end(args);
    }
    void error(Module_id mid, Category cid, int errcode, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, errcode, 1, fmt, args);
        va_end(args);
    }
    void warning(Module_id mid, Category cid, int errcode, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, errcode, 2, fmt, args);
        va_end(args);
    }
    void stat(Module_id mid, Category cid, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, 0, 3, fmt, args);
        va_end(args);
    }
    void vstat(Module_id mid, Category cid, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, 0, 4, fmt, args);
        va_end(args);
    }
    void progress(Module_id mid, Category cid, int errcode, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, errcode, 5, fmt, args);
        va_end(args);
    }
    void info(Module_id mid, Category cid, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, 0, 6, fmt, args);
        va_end(args);
    }
    void debug(Module_id mid, Category cid, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, 0, 7, fmt, args);
        va_end(args);
    }
    void vdebug(Module_id mid, Category cid, char const * fmt, ...)
    {
        va_list args;
        va_start(args, fmt);
        message(mid, cid, 0, 8, fmt, args);
        va_end(args);
    }
    void assertfailed(Module_id mid, char const * str, char const * file, int line)
    {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s:%d", file, line);
        MI::TEST::Test_suite_failure err(str, "", buf);
        throw err;
    }
    void message(Module_id mid, Category cid, int errcode, int severity, const char * fmt, va_list ap)
    {
        char buf[4096];
        vsnprintf(buf, sizeof(buf), fmt, ap);
        if (severity <= 1)          // abort on fatal() and error()
        {
            std::ostringstream os;
            os << "module "    << mid
               << ":category " << cid
               << ":errcode "  << errcode
               << ":severity " << severity;
            Test_suite_failure err(buf, "", os.str());
            throw err;
        }
#ifndef NDEBUG
        else
            printf("%s\n", buf);
#endif
    }
};

}} // MI::TEST

#endif // BASE_SYSTEM_TEST_LOGGER_H
