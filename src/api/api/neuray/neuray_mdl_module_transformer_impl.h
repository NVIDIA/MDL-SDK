/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IMdl_module_transformer implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_MDL_MODULE_TRANSFORMER_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_MODULE_TRANSFORMER_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdl_module_transformer.h>

#include <memory>
#include <string>

#include <mi/base/handle.h>
#include <boost/core/noncopyable.hpp>

namespace mi {
namespace mdl { class IModule; }
namespace neuraylib { class ITransaction; }
}

namespace MI {

namespace MDL { class Mdl_module_transformer; }

namespace NEURAY {

class Mdl_module_transformer_impl
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_module_transformer>,
    public boost::noncopyable
{
public:
    Mdl_module_transformer_impl(
        mi::neuraylib::ITransaction* transaction,
        const char* module_name,
        const mi::mdl::IModule* mdl_module);

    // public API methods

    mi::Sint32 upgrade_mdl_version(
        mi::neuraylib::Mdl_version version, mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 use_absolute_import_declarations(
        const char* include_filter,
        const char* exclude_filter,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 use_relative_import_declarations(
        const char* include_filter,
        const char* exclude_filter,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 use_absolute_resource_file_paths(
        const char* include_filter,
        const char* exclude_filter,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 use_relative_resource_file_paths(
        const char* include_filter,
        const char* exclude_filter,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 inline_imported_modules(
        const char* include_filter,
        const char* exclude_filter,
        bool omit_anno_origin,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 export_module(
        const char* filename, mi::neuraylib::IMdl_execution_context* context) final;

    mi::Sint32 export_module_to_string(
        mi::IString* exported_module, mi::neuraylib::IMdl_execution_context* context) final;

private:
    mi::base::Handle<mi::neuraylib::ITransaction> m_transaction;

    std::string m_db_module_name;

    std::unique_ptr<MDL::Mdl_module_transformer> m_impl;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_MODULE_TRANSFORMER_IMPL_H
