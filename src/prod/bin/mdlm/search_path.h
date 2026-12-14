/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>
#include <string>
#include <vector>

namespace mdlm
{
    // Search_path
    //
    // Helper to:
    // - take a snapshot of the search paths and restore them
    // - clear all search paths
    // - add search path
    //
    // Usage:
    // - snapshot()
    // - mess around with search paths... Add/Remove...
    // - restore_snapshot()
    //
    class Search_path
    {
        mi::base::Handle<mi::neuraylib::IMdl_configuration> m_mdl_config;

        std::vector<std::string> m_paths;

    public:
        // Initialize
        Search_path(const mi::neuraylib::INeuray * neuray);

        ~Search_path();

        // Take a snapshot of the current search paths
        mi::Sint32 snapshot();

        // Restore search path since last snapshot
        // If no snapshot was ever taken, nothing to restore 
        mi::Sint32 restore_snapshot() const;

        // Clear current snapshot list of paths
        mi::Sint32 clear_snapshot();

        // Add to module path
        mi::Sint32 add_module_path(const std::string & directory);

        // Is input directory in the list of searhc path
        bool find_module_path(const std::string & directory) const;

        // Remove all module paths
        mi::Sint32 clear_module_paths();

        // Get the list of MDL path
        // Require to invoke snapshot() before
        const std::vector<std::string> & paths() const { return m_paths; }

        // log_debug each path in the m_paths list
        void log_debug() const;
    };
}
