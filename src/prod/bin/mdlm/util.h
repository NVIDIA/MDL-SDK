/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>

#include <string>
#include <vector>

namespace mdlm
{
    /// Some utility routines
    class Util
    {
    public:
        /// Utility routines for logging messages
        /// These levels are controlled by the verbosity
        static void log_fatal(const std::string & msg);
        static void log_error(const std::string & msg);
        static void log_warning(const std::string & msg);
        static void log_info(const std::string & msg);
        static void log_verbose(const std::string & msg);
        static void log_debug(const std::string & msg);
        static void log(const std::string & msg, mi::base::Message_severity severity);
        static void log(const mi::neuraylib::IMdl_execution_context* context);

        /// Utility routines for logging messages
        /// This is not controlled by verbosity
        static void log_report(const std::string & msg);

        /// string basename (Unix-like)
        static std::string basename(const std::string& path);

        /// string extension
        static std::string extension(const std::string& path);

        /// Get programe name from path, remove path and .exe extension if needed
        static std::string get_program_name(const std::string & path);

        /// File exists and is readable?
        static bool file_is_readable(const std::string & path);

        /// The input directory exists and is writable with current permissions
        static bool directory_is_writable(const std::string & path);

        /// Create an empty directory
        static bool create_directory(const std::string & new_directory);

        /// Delete a directory
        static bool delete_file_or_directory(const std::string & directory, bool recursive = false);

        /// Return true if string ends with another string
        static bool has_ending(std::string const &fullString, std::string const &ending);

        /// Normalize path, see MI::HAL::Ospath::normpath()
        static std::string normalize(const std::string & path);

        /// Remove directories which are duplicates in the input list of directories.
        /// Implemented using boost Path and boost::filesystem::equivalent
        static bool remove_duplicate_directories(std::vector<std::string> & directories);

        /// Copy file
        static bool copy_file(std::string const & source, std::string const & destination);

        /// Array of char * to vector of strings
        ///
        static void array_to_vector(int ac, char *av[], std::vector<std::string> & v);

        /// Valid MDL identifier
        static bool is_valid_archive_name(const std::string & identifier);

        static bool equivalent(const std::string & file1, const std::string & file2);
        static std::string path_appends(const std::string & path, const std::string & end);
        static std::string stem(const std::string & path);

        static std::vector<std::string> split(const std::string &s, char delim);
    };

    template<class T> std::string to_string(const T & value)
    {
        std::stringstream str;
        str << value;
        return str.str();
    }

    template<typename Out>
    void split(const std::string &s, char delim, Out result)
    {
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, delim)) {
            *(result++) = item;
        }
    }

} // namespace mdlm
