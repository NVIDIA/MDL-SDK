/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the ICompiled_material implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_COMPILED_MATERIAL_IMPL_H
#define API_API_NEURAY_NEURAY_COMPILED_MATERIAL_IMPL_H

#include <mi/neuraylib/icompiled_material.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

namespace mi { namespace neuraylib { class INeuray; } }

namespace MI {

namespace MDL { class Mdl_compiled_material; }

namespace NEURAY {

/// This class implements compiled MDL material instances.
///
class Compiled_material_impl
    : public Attribute_set_impl<Db_element_impl<mi::neuraylib::ICompiled_material,
                                                MDL::Mdl_compiled_material> >
{
public:

    static DB::Element_base* create_db_element(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    static mi::base::IInterface* create_api_class(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    // public API methods

    mi::neuraylib::Element_type get_element_type() const final;

    const mi::neuraylib::IExpression_direct_call* get_body() const final;

    mi::Size get_temporary_count() const final;

    const mi::neuraylib::IExpression* get_temporary( mi::Size index) const final;

    const mi::neuraylib::IExpression* lookup_sub_expression( const char* path) const final;

    bool is_valid( mi::neuraylib::IMdl_execution_context* context) const final;

    mi::Size get_parameter_count() const final;

    const char* get_parameter_name( mi::Size index) const final;

    const mi::neuraylib::IValue* get_argument( mi::Size index) const final;

    const mi::IString* get_connected_function_db_name(
        const char* material_instance_name,
        mi::Size parameter_index,
        mi::Sint32* errors) const final;

    mi::Size get_resources_count() const final;

    const mi::neuraylib::IValue_resource* get_resource( mi::Size index) const final;

    mi::Float32 get_mdl_meters_per_scene_unit() const final;

    mi::Float32 get_mdl_wavelength_min() const final;

    mi::Float32 get_mdl_wavelength_max() const final;

    mi::neuraylib::Material_opacity get_opacity() const final;

    mi::neuraylib::Material_opacity get_surface_opacity() const final;

    bool get_cutout_opacity( mi::Float32* cutout_opacity) const final;

    mi::Size get_referenced_scene_data_count() const final;

    const char* get_referenced_scene_data_name( mi::Size index) const final;

    bool depends_on_state_transform() const final;

    bool depends_on_state_object_id() const final;

    bool depends_on_global_distribution() const final;

    bool depends_on_uniform_scene_data() const final;

    mi::base::Uuid get_hash() const final;

    mi::base::Uuid get_slot_hash( mi::neuraylib::Material_slot slot) const final;

    mi::base::Uuid get_sub_expression_hash( const char* path) const final;

    // own methods

    /// Swaps the internal DB class with \p rhs.
    void swap( MDL::Mdl_compiled_material& rhs);
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_COMPILED_MATERIAL_IMPL_H
