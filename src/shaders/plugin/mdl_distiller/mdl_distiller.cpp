/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdl_distiller.h"

#include <string>

#include <mi/base/ilogger.h>
#include <mi/neuraylib/ilogging_configuration.h>
#include <base/system/version/i_version.h>

#include <mi/mdl/mdl_distiller_plugin_api.h>

#include <iostream>

#include "dist_rules.h"
#include "dist_rules_ue.h"
#include "dist_rules_transmissive_pbr.h"
#include "dist_rules_ovrtx.h"
#include "dist_rules_ovrtx2.h"

namespace MI {
namespace DIST {

// Supported distilling targets in this plugin
// Note: these need to match the switch( target_index) statement below
static const char* s_targets[] = {
    "_dbg_simple",
    "diffuse",
    "specular_glossy",
    "ue4",
    "transmissive_pbr",
    "ovrtx",
    "ovrtx2"
};

/// Returns the dimension of an array.
template<typename T, size_t n>
inline size_t dimension_of(T (&c)[n]) { return n; }


// Global logger
mi::base::Handle<mi::base::ILogger> g_logger;

// Support function to log messages. Skips if no logger is available
void log( mi::base::Message_severity severity, const char* message)
{
    if( g_logger.is_valid_interface())
        g_logger->message( severity, "DISTILLER:COMPILER", message);
}

static bool uses_ternary_df(
    const mi::mdl::IMaterial_instance* material_instance)
{
    return 0 != (material_instance->get_properties()
        & mi::mdl::IMaterial_instance::IP_USES_TERNARY_OPERATOR_ON_DF);
}

static bool selected_microflake_sheen(
    const mi::mdl::IMaterial_instance* material_instance)
{
    if (!material_instance)
        return false;

    const mi::mdl::DAG_call* material = material_instance->get_constructor();
    if (!material)
        return false;

    const mi::mdl::DAG_call* surface = mi::mdl::as<mi::mdl::DAG_call>(
        material->get_argument("surface"));
    if (!surface)
        return false;

    const mi::mdl::DAG_call* scattering = mi::mdl::as<mi::mdl::DAG_call>(
        surface->get_argument("scattering"));
    return scattering && scattering->get_semantic()
        == mi::mdl::IDefinition::DS_INTRINSIC_DF_MICROFLAKE_SHEEN_BSDF;
}

bool Mdl_distiller::init( mi::base::ILogger* logger) {
    g_logger = mi::base::make_handle_dup(logger);

    std::string message = "Plugin \"";
    message += MI_DISTILLER_PLUGIN_NAME;
    message += "\" (build " + std::string( MI::VERSION::get_platform_version());
    message += ", " + std::string( MI::VERSION::get_platform_date());
    message += ") initialized";
    log( mi::base::MESSAGE_SEVERITY_INFO, message.c_str());

    return true;
}

bool Mdl_distiller::exit() {
    g_logger = 0;
    return true;
}

/// Returns the number of available distilling targets.
mi::Size Mdl_distiller::get_target_count() const {
    return dimension_of( s_targets);
}

/// Returns the name of the distilling target at index position.
const char* Mdl_distiller::get_target_name( mi::Size index) const {
    return (index < dimension_of( s_targets)) ? s_targets[index] : nullptr;
}

mi::Size Mdl_distiller::get_required_module_count(mi::Size target_index) const {
    return 0;
}

const char *Mdl_distiller::get_required_module_code(mi::Size target_index, mi::Size index) const {
    return nullptr;
}

const char *Mdl_distiller::get_required_module_name(mi::Size target_index, mi::Size index) const {
    return nullptr;
}

/// Main function to distill an MDL material.
const mi::mdl::IMaterial_instance* Mdl_distiller::distill(
    mi::mdl::IDistiller_plugin_api&    api,
    mi::mdl::IRule_matcher_event*      event_handler,
    const mi::mdl::IMaterial_instance* material_instance,
    mi::Size                           target_index,
    mi::mdl::Distiller_options*        options,
    mi::Sint32*                        p_error) const
{
    // Switch from error pointer to reference to simplify later code for the case of p_error == 0.
    mi::Sint32 dummy;
    mi::Sint32 &error = p_error != NULL ? *p_error : dummy;
    error = 0;

    // Check the preconditions on the input parameters
    if ( (!material_instance) || (!options) || (target_index >= get_target_count())) {
        error = -3;
        return nullptr;
    }

    mi::base::Handle<mi::mdl::IMaterial_instance const> res;

#define CHECK_RESULT  if(error != 0) { return NULL; }

    // Note: the case numbers must match the cardinal order of targets in s_targets above
    switch ( target_index) {
    case 0:  // "_dbg_simple"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target '_dbg_simple'.");
        Make_simple_rules make_simple;
        res = api.apply_rules( material_instance, make_simple, event_handler, options, error);
        break;
    }
    case 1:  // "diffuse"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target 'diffuse'.");
        res = mi::base::make_handle_dup(material_instance);
        if ( uses_ternary_df( material_instance)) {
            Elide_conditional_operator_rules cond_operator;
            res = api.apply_rules( res.get(), cond_operator, event_handler, options, error);
            CHECK_RESULT;
        }
        Make_simple_rules make_simple;
        res = api.apply_rules( res.get(), make_simple, event_handler, options, error);
        CHECK_RESULT;

        Elide_tint_rules elide_tint;
        res = api.apply_rules( res.get(), elide_tint, event_handler, options, error);
        CHECK_RESULT;

        if ( options->layer_normal) {
            Make_normal_rules make_normal;
            res = api.apply_rules( res.get(), make_normal, event_handler, options, error);
            CHECK_RESULT
        }

        Elide_layering_rules elide_layering;
        res = api.apply_rules( res.get(), elide_layering, event_handler, options, error);
        CHECK_RESULT

        Make_diffuse_rules make_diffuse;
        res = api.apply_rules( res.get(), make_diffuse, event_handler, options, error);
        CHECK_RESULT;
        break;
    }
    case 2: // "specular_glossy"
    {
        //without coat for now
        log( mi::base::MESSAGE_SEVERITY_INFO,
                            "Distilling to target 'spec glossiness'.");
        Reduce_1_4_to_1_3_rules make_1_3;
        res = api.apply_rules( material_instance, make_1_3, event_handler, options, error);
        CHECK_RESULT;

        if ( uses_ternary_df(material_instance)) {
            Elide_conditional_operator_rules cond_operator;
            res = api.apply_rules( res.get(), cond_operator, event_handler, options, error);
            CHECK_RESULT;
        }
        Make_simple_for_ue4 make_simple;
        res = api.apply_rules( res.get(), make_simple, event_handler, options, error);
        CHECK_RESULT;

        if ( options->layer_normal) {
            Make_normal_for_sg make_normal_sg;
            res = api.apply_rules( res.get(), make_normal_sg, event_handler, options, error);
            CHECK_RESULT;
        }

        Elide_weighted_layer_for_ue4 elide_layering;
        res = api.apply_rules( res.get(), elide_layering, event_handler, options, error);
        CHECK_RESULT;

        Make_transmission_into_cutout_ue4 make_cutout;
        mi::base::Handle<mi::mdl::IMaterial_instance const> clone2;
        clone2 =  api.apply_rules( res.get(), make_cutout, event_handler, options, error);
        CHECK_RESULT;

        Elide_transmission1 elide_transmission1;
        res = api.apply_rules( res.get(), elide_transmission1, event_handler, options, error);
        CHECK_RESULT;

        Elide_transmission2 elide_transmission2;
        res = api.apply_rules( res.get(), elide_transmission2, event_handler, options, error);
        CHECK_RESULT;

        Elide_tint_for_ue4 elide_tint;
        res = api.apply_rules( res.get(), elide_tint, event_handler, options, error);
        CHECK_RESULT;

        // make_mix_nodes_canonical
        res = api.normalize_mixers( res.get(), event_handler, options, error);
        CHECK_RESULT;

        Make_for_sg make_sg;
        res = api.apply_rules( res.get(), make_sg, event_handler, options, error);
        CHECK_RESULT;

        // if ( options->layer_normal) {
        //     // TBD: check if this is enough or if we need to do something in the else clause
        //     // push the base normal in
        //     res = api.merge_materials( res.get(), clone.get(),
        //                              mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_NORMAL);
        //     CHECK_RESULT;
        // }


        // workaround: merge_materials does not correctly work and overwrites geometry.normal,
        // save normal and restore it later
        Save_normal save_normal;
        res = api.apply_rules( res.get(), save_normal, event_handler, options, error);
        CHECK_RESULT;

        res = api.merge_materials( res.get(), clone2.get(),
                          mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_CUTOUT_OPACITY);
        CHECK_RESULT;

        Restore_normal restore_normal;
        res = api.apply_rules( res.get(), restore_normal, event_handler, options, error);
        CHECK_RESULT;

        Fix_backface fix_backface;
        res = api.apply_rules( res.get(), fix_backface, event_handler, options, error);
        CHECK_RESULT;
        break;
    }
    case 3: // "ue4"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target 'ue4'.");
        Reduce_1_4_to_1_3_rules make_1_3;
        res = api.apply_rules( material_instance, make_1_3, event_handler, options, error);
        CHECK_RESULT;

        if ( uses_ternary_df(material_instance)) {
            Elide_conditional_operator_rules cond_operator;
            res = api.apply_rules( res.get(), cond_operator, event_handler, options, error);
            CHECK_RESULT;
        }
        Make_simple_for_ue4 make_simple;
        res = api.apply_rules( res.get(), make_simple, event_handler, options, error);
        CHECK_RESULT;

        //handle hacky materials that use a high dielectric ior
        Adapt_layering_for_ue4 adapt_layering;
        res = api.apply_rules( res.get(), adapt_layering, event_handler, options, error);
        CHECK_RESULT;

        mi::base::Handle<mi::mdl::IMaterial_instance const> clone;
        if ( options->layer_normal) {
            Make_normal_for_ue4 make_normal;
            clone = api.apply_rules( res.get(), make_normal, event_handler, options, error);
           CHECK_RESULT;
        }

        Elide_weighted_layer_for_ue4 elide_layering;
        res = api.apply_rules( res.get(), elide_layering, event_handler, options, error);
        CHECK_RESULT;

        Make_transmission_into_cutout_ue4 make_cutout;
        mi::base::Handle<mi::mdl::IMaterial_instance const> clone2;
        clone2 =  api.apply_rules( res.get(), make_cutout, event_handler, options, error);
        CHECK_RESULT;
        res = api.merge_materials( res.get(), clone2.get(),
                             mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_CUTOUT_OPACITY);
        CHECK_RESULT;

        Elide_transmission1 elide_transmission1;
        res = api.apply_rules( res.get(), elide_transmission1, event_handler, options, error);
        CHECK_RESULT;
        Elide_transmission2 elide_transmission2;
        res = api.apply_rules( res.get(), elide_transmission2, event_handler, options, error);
        CHECK_RESULT;

        Elide_tint_for_ue4 elide_tint;
        res = api.apply_rules( res.get(), elide_tint, event_handler, options, error);
        CHECK_RESULT;
        // make_mix_nodes_canonical
        res = api.normalize_mixers( res.get(), event_handler, options, error);
        CHECK_RESULT;
        Make_for_ue4 make_ue4;
        res = api.apply_rules( res.get(), make_ue4, event_handler, options, error);
        CHECK_RESULT;

        if ( options->layer_normal) {
            // TBD: check if this is enough or if we need to do something in the else clause
            // push the base normal in
            res = api.merge_materials( res.get(), clone.get(),
                                   mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_NORMAL);
            CHECK_RESULT;
        }
        if ( options->merge_metal_and_base_color) {
            Fix_common_tint_for_UE4 fix_common_tint_for_UE4;
            res = api.apply_rules( res.get(), fix_common_tint_for_UE4,
                                  event_handler, options, error);
            CHECK_RESULT;
        }
        Fix_common_roughness_for_UE4 fix_common_roughness_for_UE4;
        res = api.apply_rules( res.get(), fix_common_roughness_for_UE4,
                                  event_handler, options, error);
        CHECK_RESULT;
        Fix_normals_for_UE4 fix_normals_for_ue4;
        res = api.apply_rules( res.get(), fix_normals_for_ue4, event_handler, options, error);
        CHECK_RESULT;
        // restore geometry normal from other copy
        res = api.merge_materials( res.get(), clone2.get(),
                                   mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_NORMAL);
        CHECK_RESULT;
        // eliminate geometry normal altogether so we only have clearcoat and underclearcoat left
        Merge_normals_for_UE4 merge_normals_for_ue4;
        res = api.apply_rules( res.get(), merge_normals_for_ue4, event_handler, options, error);
        CHECK_RESULT;
        Fix_backface fix_backface;
        res = api.apply_rules( res.get(), fix_backface, event_handler, options, error);
        CHECK_RESULT;
        break;
    }
    case 4: // "transmissive_pbr"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target 'transmissive_pbr'.");
        Reduce_1_4_to_1_3_rules make_1_3;
        res = api.apply_rules( material_instance, make_1_3, event_handler, options, error);
        CHECK_RESULT;

        if ( uses_ternary_df(material_instance)) {
            Elide_conditional_operator_rules cond_operator;
            res = api.apply_rules( res.get(), cond_operator, event_handler, options, error);
            CHECK_RESULT;
        }
        Make_simple_for_tpbr make_simple;
        res = api.apply_rules( res.get(), make_simple, event_handler, options, error);
        CHECK_RESULT;

        //handle hacky materials that use a high dielectric ior
        Adapt_layering_for_ue4 adapt_layering;
        res = api.apply_rules( res.get(), adapt_layering, event_handler, options, error);
        CHECK_RESULT;

        mi::base::Handle<mi::mdl::IMaterial_instance const> clone;
        if ( options->layer_normal) {
            Make_normal_for_tpbr make_normal;
            clone = api.apply_rules( res.get(), make_normal, event_handler, options, error);
           CHECK_RESULT;
        }
        //still need the clone for normal

        Elide_weighted_layer_for_ue4 elide_layering;
        res = api.apply_rules( res.get(), elide_layering, event_handler, options, error);
        CHECK_RESULT;


        Collect_transmission_for_tpbr collect_transmission;
        mi::base::Handle<mi::mdl::IMaterial_instance const> clone2;
        clone2 =  api.apply_rules( res.get(), collect_transmission, event_handler, options, error);
        CHECK_RESULT;

        //move transmission result into the backface
        Fix_backface fix_backface;
        clone2 = api.apply_rules( clone2.get(), fix_backface, event_handler, options, error);
        CHECK_RESULT;

        Elide_transmission_for_tpbr elide_transmission;
        res = api.apply_rules( res.get(), elide_transmission, event_handler, options, error);
        CHECK_RESULT;

        Elide_tint_for_tpbr elide_tint;
        res = api.apply_rules( res.get(), elide_tint, event_handler, options, error);
        CHECK_RESULT;

        // make_mix_nodes_canonical
        res = api.normalize_mixers( res.get(), event_handler, options, error);
        CHECK_RESULT;
        Make_for_ue4 make_ue4;
        res = api.apply_rules( res.get(), make_ue4, event_handler, options, error);
        CHECK_RESULT;

        if ( options->layer_normal) {
            // TBD: check if this is enough or if we need to do something in the else clause
            // push the base normal in
            res = api.merge_materials( res.get(), clone.get(),
                                     mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_NORMAL);
            CHECK_RESULT;
        }
        if ( options->merge_metal_and_base_color) {
            Fix_common_tint_for_UE4 fix_common_tint_for_UE4;
            res = api.apply_rules( res.get(), fix_common_tint_for_UE4,
                                      event_handler, options, error);
            CHECK_RESULT;
        }
        Fix_common_roughness_for_tpbr fix_common_roughness_for_tpbr;
        res = api.apply_rules( res.get(), fix_common_roughness_for_tpbr,
                                  event_handler, options, error);
        CHECK_RESULT;
        Fix_normals_for_UE4 fix_normals_for_ue4;
        res = api.apply_rules( res.get(), fix_normals_for_ue4, event_handler, options, error);
        CHECK_RESULT;
        // restore geometry normal from other copy
        res = api.merge_materials( res.get(), clone2.get(),
                                   mi::mdl::IDistiller_plugin_api::FS_MATERIAL_GEOMETRY_NORMAL);
        CHECK_RESULT;
        // eliminate geometry normal altogether so we only have clearcoat and underclearcoat left
        Merge_normals_for_UE4 merge_normals_for_ue4;
        res = api.apply_rules( res.get(), merge_normals_for_ue4, event_handler, options, error);
        CHECK_RESULT;

        //insert transmission as necessary
        // transmissivity is stored in backfacescattering of clone2
        res = api.merge_materials( res.get(), clone2.get(),
                                mi::mdl::IDistiller_plugin_api::FS_MATERIAL_BACKFACE_SCATTERING);

        Insert_transmission_for_tpbr insert_transmission_for_tpbr;
        res = api.apply_rules( res.get(), insert_transmission_for_tpbr,
                                  event_handler, options, error);
        CHECK_RESULT;
        if ( options->merge_transmission_and_base_color && options->merge_metal_and_base_color) {
            Fix_common_tint_for_tpbr fix_common_tint_for_tpbr;
            res = api.apply_rules( res.get(), fix_common_tint_for_tpbr,
                                      event_handler, options, error);
            CHECK_RESULT;
        }
        else if ( options->merge_transmission_and_base_color ) {
            Fix_common_tint_2_for_tpbr fix_common_tint_for_tpbr;
            res = api.apply_rules( res.get(), fix_common_tint_for_tpbr,
                                      event_handler, options, error);
            CHECK_RESULT;
        }

        res = api.apply_rules( res.get(), fix_backface, event_handler, options, error);
        CHECK_RESULT;
        break;
    }
    case 5: // "ovrtx"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target 'ovrtx'.");

        // Select the first sheen kind before mixer normalization can change
        // component order. The selector works on a temporary material; the
        // actual ovrtx pipeline continues with the original input below.
        api.set_normalize_mixers(false);
        Select_sheen_for_ovrtx select_sheen;
        mi::base::Handle<const mi::mdl::IMaterial_instance> selected_sheen(
            api.apply_rules(material_instance, select_sheen, event_handler, options, error));
        CHECK_RESULT;
        const bool use_microflake_sheen = selected_microflake_sheen(selected_sheen.get());

        api.set_normalize_mixers(true);

        Reduce_1_4_to_1_3_ovrtx_rules make_1_3;
        res = api.apply_rules( material_instance, make_1_3, event_handler, options, error);
        CHECK_RESULT;

        Make_simple_for_ovrtx make_simple;
        res = api.apply_rules( res.get(), make_simple, event_handler, options, error);
        CHECK_RESULT;

        Elide_tint_for_ovrtx elide_tint;
        res = api.apply_rules( res.get(), elide_tint, event_handler, options, error);
        CHECK_RESULT;

        // elide conditionals after tint to keep attributes intact
        Elide_conditional_operator_ovrtx_rules cond_operator;
        res = api.apply_rules( res.get(), cond_operator, event_handler, options, error);
        CHECK_RESULT;

        // detect everything that looks like glass and shape it to be tint(ggx(reflect_transmit))
        Unify_glass_for_ovrtx make_glass;
        res = api.apply_rules( res.get(), make_glass, event_handler, options, error);
        CHECK_RESULT;

        Elide_fresnel_for_ovrtx elide_fresnel;
        res = api.apply_rules( res.get(), elide_fresnel, event_handler, options, error);
        CHECK_RESULT;

        Make_for_ovrtx make;
        res = api.apply_rules( res.get(), make, event_handler, options, error);
        CHECK_RESULT;

        if (use_microflake_sheen) {
            Enable_microflake_sheen_base_for_ovrtx enable_microflake_sheen_base;
            res = api.apply_rules(
                res.get(), enable_microflake_sheen_base, event_handler, options, error);
            CHECK_RESULT;
        } else {
            Disable_microflake_sheen_base_for_ovrtx disable_microflake_sheen_base;
            res = api.apply_rules(
                res.get(), disable_microflake_sheen_base, event_handler, options, error);
            CHECK_RESULT;
        }

        // unify structure by inflating to a target model
        Inflate_for_ovrtx inflate;
        res = api.apply_rules( res.get(), inflate, event_handler, options, error);
        CHECK_RESULT;

        if (use_microflake_sheen) {
            Use_microflake_sheen_for_ovrtx use_microflake_sheen_rules;
            res = api.apply_rules(
                res.get(), use_microflake_sheen_rules, event_handler, options, error);
            CHECK_RESULT;
        }
        break;
    }
    case 6: // "ovrtx2"
    {
        log( mi::base::MESSAGE_SEVERITY_INFO, "Distilling to target 'ovrtx2'.");

        // Preserve source order only for the temporary sheen-kind selector.
        api.set_normalize_mixers(false);
        Select_sheen_for_ovrtx2 select_sheen;
        mi::base::Handle<const mi::mdl::IMaterial_instance> selected_sheen(
            api.apply_rules(material_instance, select_sheen, event_handler, options, error));
        CHECK_RESULT;
        const bool use_microflake_sheen = selected_microflake_sheen(selected_sheen.get());

        api.set_normalize_mixers(true);

        Prepare_for_ovrtx2 prepare;
        res = api.apply_rules(material_instance, prepare, event_handler, options, error);
        CHECK_RESULT;

        Collect_for_ovrtx2 collect;
        res = api.apply_rules(res.get(), collect, event_handler, options, error);
        CHECK_RESULT;

        Wrap_carrier_for_ovrtx2 wrap_carrier;
        res = api.apply_rules(res.get(), wrap_carrier, event_handler, options, error);
        CHECK_RESULT;

        if (use_microflake_sheen) {
            Enable_microflake_base_for_ovrtx2 enable_microflake_base;
            res = api.apply_rules(
                res.get(), enable_microflake_base, event_handler, options, error);
            CHECK_RESULT;
        } else {
            Disable_microflake_base_for_ovrtx2 disable_microflake_base;
            res = api.apply_rules(
                res.get(), disable_microflake_base, event_handler, options, error);
            CHECK_RESULT;
        }

        Build_scattering_for_ovrtx2 build_scattering;
        res = api.apply_rules(res.get(), build_scattering, event_handler, options, error);
        CHECK_RESULT;

        Finalize_material_for_ovrtx2 finalize_material;
        res = api.apply_rules(res.get(), finalize_material, event_handler, options, error);
        CHECK_RESULT;

        if (use_microflake_sheen) {
            Use_microflake_sheen_for_ovrtx2 use_microflake_sheen_rules;
            res = api.apply_rules(
                res.get(), use_microflake_sheen_rules, event_handler, options, error);
            CHECK_RESULT;
        }
        break;
    }

    } // end switch

#undef CHECK_RESULT

    if (res.is_valid_interface()) {
        return res.extract();
    }

    error = -3;
    return nullptr;
}


/// Factory to create an instance of Mdl_distiller.
extern "C"
MI_DLL_EXPORT
mi::base::Plugin* mi_plugin_factory(
    mi::Sint32 index,         // index of the plugin
    void* context)            // context given to the library, ignore
{
    if( index > 0)
        return 0;
    return new Mdl_distiller();
}

} // namespace DIST
} // namespace MI
