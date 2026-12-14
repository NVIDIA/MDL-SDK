/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>
#include <string>
#include <map>

#if defined(DEBUG)
/// Helper macro. Checks whether the expression is true and if not prints a message and exits.
#define check_success3(expr, error_code /* See I18N_ERROR_CODE */, extra_optional_error_string) \
do { \
        if( !(expr)) { \
                fprintf( \
            stderr, \
            "Error in file %s, line %u: \"%s\".\n", \
            __FILE__, __LINE__, #expr); \
        i18n::Errors::ouput_error(error_code, extra_optional_error_string);\
                exit( EXIT_FAILURE); \
        } \
} while( false)
#else
#define check_success3(expr, error_code /* See I18N_ERROR_CODE */, extra_optional_error_string) \
do { \
        if( !(expr)) { \
        i18n::Errors::ouput_error(error_code, extra_optional_error_string);\
                exit( EXIT_FAILURE); \
        } \
} while( false)
#endif

#define check_success2(expr1, expr2) check_success3(expr1, expr2, "")
#define check_success(expr1) check_success2(expr1, i18n::Errors::ERR_UNKNOW)

namespace i18n
{
    /// Wrapper for handling application errors
    ///
    class Errors
    {
    public:
        typedef enum {
              ERR_UNKNOW = 0
            , ERR_PARSING_ARGUMENTS
            , ERR_INIT_FAILURE
            , ERR_MODULE_PATH_FAILURE
            , ERR_UNIT_TEST
            , ERR_ARCHIVE_FAILURE

        } I18N_ERROR_CODE;

    private:
        static std::map<I18N_ERROR_CODE, std::string> the_error_table;

    public:
        static void ouput_error(
              I18N_ERROR_CODE code
            , const std::string & extra_optional_error_string="");
    };

} // namespace i18n
