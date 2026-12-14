/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <string>
#include <vector>
#include "command.h"

namespace mi
{
    namespace neuraylib
    {
        class IMdl_module_info;
        class IMdl_package_info;
    }
}
namespace i18n
{
    class Create_xliff_command : public Command
    {
        std::string m_locale;
        std::vector<std::string> m_modules;
        std::vector<std::string> m_packages;
        bool m_recursive = true; // Traverse sub-packages if set to true
        bool m_output_context = true; // Output group/context information
        bool m_dry_run = false; // If true, do not create XLIFF but report what would be done
        bool m_force = false; // If true, force overwriting XLIFF files
    private:
        int handle_module(const std::string & module);
        int handle_package(const std::string & package);
        int handle_modules(
            const std::vector<std::string> & modules, const std::string & filename
            , const std::string & qualified_name);

        // Log information about the current settings.
        void log_settings() const;
        bool check_file(const std::string & filename) const;
        
        // Build the filename corresponding to the given module
        // in the current locale.
        bool build_filename(
            const mi::neuraylib::IMdl_module_info * module
            , std::string & filename
        ) const;
        
        // Build the filename corresponding to the given package
        // and the given search path in the current locale.
        // Search path is necessary when a package lives in multiple search path.
        // e.g. ::nvidia is usually both in USER and SYSTEM
        bool build_filename(
              const mi::neuraylib::IMdl_package_info * module
            , const std::string & search_path
            , std::string & filename
        ) const;
    public:
        Create_xliff_command();
        void add_module(const std::string & module)
        {
            m_modules.push_back(module);
        }
        void add_package(const std::string & package)
        {
            m_packages.push_back(package);
        }
        void set_locale(const std::string & locale)
        {
            m_locale = locale;
        }
        void set_recursive(bool recursive)
        {
            m_recursive = recursive;
        }
        void set_output_context(bool output_context)
        {
            m_output_context = output_context;
        }
        void set_dry_run(bool dry_run)
        {
            m_dry_run = dry_run;
        }
        void set_force(bool force)
        {
            m_force = force;
        }
        int execute();
    public:
        typedef enum {
              UNSPECIFIED_FAILURE = -1
            , MISSING_LOCALE = -2
            , MISSING_PACKAGE_OR_MODULE = -3
            , ONLY_ONE_PACKAGE_OR_MODULE = -4
            , PACKAGE_NOT_FOUND = -5
            , ARCHIVE_NOT_SUPPORTED = -6
            , PACKAGE_IN_MANY_SEARCH_PATH = -7
            , MODULE_NOT_FOUND = -8
            , FILE_ALREADY_EXISTS = -9
            , FAILED_TO_CREATE_XLIFF_FILE = -10
            , SUCCESS = 0

        } RETURN_CODE;
    };

} // namespace i18n
