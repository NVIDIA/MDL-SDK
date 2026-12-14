/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>
#include "options.h"

namespace mdlm
{
    class Command;

    /// Wrapper for the MDL SDK based application.
    ///
    class Application
    {
    public:
        /// Options class
        class Options
        {
        public:
            std::vector<std::string> m_paths;   ///< MDL search paths
            std::vector<std::string> m_command; ///< Command and arguments
            int m_verbosity;                    ///< log level: 0 = off, 3 = show errs and warns
            bool m_nostdpath;
            bool m_quiet; /// Quiet mode, see Application::report()

        public:
            /// Create options with default settings.
            Options()
                : m_verbosity(3), m_nostdpath(false), m_quiet(false)
            {}
        };
    private:
        Options m_options;
        Command * m_command;
        mi::base::Handle<mi::base::ILogger> m_logger;
        mi::base::Handle<mi::neuraylib::INeuray> m_neuray;
        std::string m_name;
        bool m_openimageio_loaded;

        Application(const Application&);//prevent copy ctor
        // Setup the application options from the command line arguments
        mi::Sint32 setup_options(int argc, char *argv[]);

    public:
        /// Singleton
        static Application & theApp();

    public:
        /// Member initialization
        Application();

        /// Shutdown neuray
        ~Application();

        /// Parse command line, setup neuray, start neuray
        ///
        /// \param  argc    The argument count.
        /// \param  argv    The argument values.
        /// \return
        ///             -  0: Success
        ///             -  -?: See INeuray->start()
        mi::Sint32 initialize(int argc, char *argv[]);

        /// Shutdown neuray
        void shutdown();

        /// Access neuray
        mi::neuraylib::INeuray * neuray();

        /// Access logger
        const mi::base::Handle<mi::base::ILogger> & logger();

        /// Return the command which the program should invoke
        Command * get_command();

        /// Name of the application without extension and without directory
        const std::string & name() { return m_name; }

        /// Utility routines for logging messages
        /// This can be disabled using option quiet mode
        void report(const std::string & msg) const;

        // Check if openimageio is available
        bool openimageio_available() const { return m_openimageio_loaded; }
    };

} // namespace mdlm
