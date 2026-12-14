/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief MDL core plugin API

#ifndef MDL_COMPILER_COMPILERCORE_PLUGIN_H
#define MDL_COMPILER_COMPILERCORE_PLUGIN_H

#include <mi/base/interface_declare.h>
#include <mi/base/plugin.h>
#include <mi/base/types.h>

namespace mi {

namespace neuraylib { class IPlugin_api; }

namespace mdl {

class IMDL;

/// Type of MDL core plugins
#define MI_MDL_CORE_PLUGIN_TYPE "mdl_core v1"

/// Abstract interface for MDL core plugins.
class IMdl_plugin : public base::Plugin
{
public:
    /// Returns the name of the plugin.
    ///
    /// \note This method from #mi::base::Plugin is repeated here only for documentation purposes.
    virtual const char* get_name() const = 0;

    /// Initializes the plugin.
    ///
    /// \param mdl   Provides access to the IMDL instance.
    /// \return      \c true in case of success, and \c false otherwise.
    virtual bool init( neuraylib::IPlugin_api* plugin_api, IMDL* mdl) = 0;

    /// De-initializes the plugin.
    ///
    /// \param mdl   Provides access to the IMDL instance.
    /// \return      \c true in case of success, and \c false otherwise.
    virtual bool exit( neuraylib::IPlugin_api* plugin_api, IMDL* mdl) = 0;
};

} // namespace mdl

} // namespace mi

#endif // MDL_COMPILER_COMPILERCORE_PLUGIN_H
