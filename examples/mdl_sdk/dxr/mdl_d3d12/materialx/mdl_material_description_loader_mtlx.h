/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/dxr/mdl_d3d12/materialx/mdl_material_description_loader_mtlx.h

#ifndef MATERIALX_MDL_MATERIAL_DESCRIPTION_LOADER_MTLX_H
#define MATERIALX_MDL_MATERIAL_DESCRIPTION_LOADER_MTLX_H

#include "../common.h"
#include "../mdl_material_description.h"

namespace mi {namespace examples { namespace mdl_d3d12 { namespace materialx
{
    /// loader to generate MDL from MaterialX
    /// see IMdl_material_description_loader for documentation
    class Mdl_material_description_loader_mtlx : public IMdl_material_description_loader
    {
    public:
        explicit Mdl_material_description_loader_mtlx(const Base_options& options);
        ~Mdl_material_description_loader_mtlx() = default;

        const Base_options& get_options() const final { return m_options; }

        bool match_gltf_name(const std::string& gltf_name) const final;

        bool generate_mdl_source_code(
            Mdl_sdk& mdl_sdk,
            const std::string& gltf_name,
            const std::string& scene_directory,
            std::string& out_generated_mdl_code,
            std::string& out_generated_mdl_name) const final;

        std::string get_scene_name_prefix() const final { return "[MTLX]"; }

        bool supports_reload() const final { return true; }

        size_t get_file_type_count() const final;
        std::string get_file_type_extension(size_t index) const final;
        std::string get_file_type_description(size_t index) const final;

    private:
        const Base_options& m_options;
        std::vector<std::string> m_paths;
        bool m_add_mtlx_std_path;
        std::vector<std::string> m_libraries;
        std::string m_mdl_version;
        bool m_materialxtest_mode;
    };

}}}}
#endif
