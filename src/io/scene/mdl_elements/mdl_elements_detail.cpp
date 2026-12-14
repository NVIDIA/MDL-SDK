/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief      Module-internal low-level utilities related to MDL scene
///             elements in namespace MI::MDL::DETAIL.

#include "pch.h"

#include "mdl_elements_detail.h"
#include "i_mdl_elements_utilities.h"
#include "mdl_elements_utilities.h"

#include <atomic>
#include <filesystem>
#include <utility>

#include <boost/algorithm/string/replace.hpp>

#include <mi/base/config.h>
#include <mi/base/atom.h>
#include <mi/mdl/mdl_archiver.h>
#include <mi/mdl/mdl_encapsulator.h>
#include <mi/mdl/mdl_entity_resolver.h>
#include <mi/mdl/mdl_mdl.h>
#include <mi/mdl/mdl_messages.h>
#include <mi/mdl/mdl_streams.h>
#include <mi/neuraylib/imdl_entity_resolver.h>

#include <base/system/main/access_module.h>
#include <base/hal/disk/disk_utils.h>
#include <base/hal/hal/i_hal_ospath.h>
#include <base/lib/log/i_log_logger.h>
#include <base/lib/path/i_path.h>
#include <base/util/string_utils/i_string_utils.h>
#include <base/data/db/i_db_transaction.h>
#include <mdl/integration/mdlnr/i_mdlnr.h>
#include <mdl/codegenerators/generator_dag/generator_dag_tools.h>
#include <io/scene/bsdf_measurement/i_bsdf_measurement.h>
#include <io/scene/lightprofile/i_lightprofile.h>
#include <io/scene/texture/i_texture.h>


namespace fs = std::filesystem;

namespace MI {

namespace MDL {

using mi::mdl::as;
using mi::mdl::cast;

namespace {

IType::Kind core_resource_kind_to_int_type_kind( mi::mdl::Resource_tag_tuple::Kind kind)
{
    switch( kind) {
        case mi::mdl::Resource_tag_tuple::RK_TEXTURE:
        case mi::mdl::Resource_tag_tuple::RK_SIMPLE_GLOSSY_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BACKSCATTERING_GLOSSY_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BECKMANN_SMITH_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_GGX_SMITH_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BECKMANN_VC_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_GGX_VC_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_WARD_GEISLER_MORODER_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_SHEEN_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_MICROFLAKE_SHEEN_GENERAL:
        case mi::mdl::Resource_tag_tuple::RK_MICROFLAKE_SHEEN_MULTISCATTER:
            return IType::TK_TEXTURE;
        case mi::mdl::Resource_tag_tuple::RK_LIGHT_PROFILE:
            return IType::TK_LIGHT_PROFILE;
        case mi::mdl::Resource_tag_tuple::RK_BSDF_MEASUREMENT:
            return IType::TK_BSDF_MEASUREMENT;
        case mi::mdl::Resource_tag_tuple::RK_STRING:
            return IType::TK_STRING;
        case mi::mdl::Resource_tag_tuple::RK_BAD:
        case mi::mdl::Resource_tag_tuple::RK_INVALID_REF:
            return IType::TK_TEXTURE;
    }

    ASSERT( M_SCENE, false);
    return IType::TK_TEXTURE;
}

IType_texture::Shape core_resource_kind_to_int_texture_shape(
    const mi::mdl::Resource_tag_tuple& t)
{
    if( t.m_kind == mi::mdl::Resource_tag_tuple::RK_TEXTURE)
        return DETAIL::core_shape_to_int_shape( t.m_tex_shape);

    switch( t.m_kind) {
        case mi::mdl::Resource_tag_tuple::RK_SIMPLE_GLOSSY_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BACKSCATTERING_GLOSSY_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BECKMANN_SMITH_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_GGX_SMITH_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_BECKMANN_VC_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_GGX_VC_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_WARD_GEISLER_MORODER_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_SHEEN_MULTISCATTER:
        case mi::mdl::Resource_tag_tuple::RK_MICROFLAKE_SHEEN_GENERAL:
        case mi::mdl::Resource_tag_tuple::RK_MICROFLAKE_SHEEN_MULTISCATTER:
            return IType_texture::TS_BSDF_DATA;
        case mi::mdl::Resource_tag_tuple::RK_TEXTURE:
        case mi::mdl::Resource_tag_tuple::RK_LIGHT_PROFILE:
        case mi::mdl::Resource_tag_tuple::RK_BSDF_MEASUREMENT:
        case mi::mdl::Resource_tag_tuple::RK_STRING:
        case mi::mdl::Resource_tag_tuple::RK_BAD:
        case mi::mdl::Resource_tag_tuple::RK_INVALID_REF:
            return IType_texture::TS_2D;
    }

    ASSERT( M_SCENE, false);
    return IType_texture::TS_2D;
}

} // anonymous namespace

// Implemented here to avoid cyclic dependency related to core_shape_to_int_shape().
Resource_tag_tuple::Resource_tag_tuple( const mi::mdl::Resource_tag_tuple& t)
  : Resource_tag_tuple( core_resource_kind_to_int_type_kind( t.m_kind), t)
{
}

Resource_tag_tuple::Resource_tag_tuple(
    IType::Kind kind, const mi::mdl::Resource_tag_tuple& t)
  : m_kind( kind),
    m_core_kind( t.m_kind),
    m_mdl_file_path( t.m_url),
    m_tex_shape( core_resource_kind_to_int_texture_shape( t)),
    m_tex_color_space( mi::mdl::Resource_tag_tuple::has_color_space( t.m_kind)
        ? convert_color_space( t.m_color_space)
        : TEXTURE::Color_space{}),
    m_tex_selector( t.m_selector),
    m_tag( t.m_tag)
{
}

namespace DETAIL {

namespace {

/// Converts OS-specific directory separators into slashes.
std::string convert_os_separators_to_slashes( const std::string& s)
{
#ifdef MI_PLATFORM_WINDOWS
    return boost::replace_all_copy( s, HAL::Ospath::sep(), "/");
#else
    // return boost::replace_all_copy( s, HAL::Ospath::sep(), "/");
    return s; // optimization
#endif
}

/// Calls the MDL entity resolver with the given arguments and returns the resource set, or
/// \c nullptr in case of failure. The flag \c do_log_messages indicates whether error messages
/// should be logged. This method supports all three kinds of resources, including animated and/or
/// uvtile textures.
mi::mdl::IMDL_resource_set* get_resource_set(
    const char* file_path,
    const char* module_file_system_path,
    const char* module_name,
    bool do_log_messages,
    Execution_context* context)
{
    ASSERT( M_SCENE, file_path);

    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<mi::mdl::IEntity_resolver> resolver(
        mdl->get_entity_resolver( /*module_cache*/ nullptr));
    mi::base::Handle<mi::mdl::IThread_context> ctx( create_thread_context( mdl.get(), context));

    mi::mdl::IMDL_resource_set* res_set = resolver->resolve_resource_file_name(
        file_path, module_file_system_path, module_name, /*pos*/ nullptr, ctx.get());

    if( do_log_messages)
        log_messages( resolver->access_messages());
    return res_set;
}

/// Returns the sole element of a resource set. This rejects animated or uvtile resources and is
/// intended for resource types that do not support resource sets, such as light profiles and BSDF
/// measurements.
const mi::mdl::IMDL_resource_element* get_single_resource_element(
    mi::mdl::IMDL_resource_set* resource_set)
{
    if( !resource_set)
        return nullptr;
    if( resource_set->get_count() != 1 || resource_set->get_udim_mode() != mi::mdl::NO_UDIM)
        return nullptr;
    return resource_set->get_element( 0);
}

/// Calls the MDL entity resolver with the given arguments and returns the result of
/// mi::mdl::IMDL_resource_reader::get_filename(), or the empty string in case of failure.
std::string resolve_resource_filename(
    const char* file_path,
    const char* module_file_system_path,
    const char* module_name,
    bool do_log_messages,
    Execution_context* context)
{
    mi::base::Handle<mi::mdl::IMDL_resource_set> name_set( get_resource_set(
        file_path, module_file_system_path, module_name, do_log_messages, context));
    if( !name_set)
        return "";

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( name_set->get_element( 0));
    if( !elem)
        return "";
    const char* resolved_filename = elem->get_filename( 0);
    return std::string( resolved_filename ? resolved_filename : "");
}

/// Resolves a thumbnail annotation using the file path rules of the owning module's MDL version.
std::string resolve_thumbnail_filename(
    const char* file_path,
    const char* module_filename,
    const char* module_name,
    mi::neuraylib::Mdl_version module_version)
{
    std::string path( file_path);
    if( path.empty())
        return {};

    bool is_weak_relative = path[0] != '/'
        && path.compare( 0, 2, "./") != 0
        && path.compare( 0, 3, "../") != 0
        && path.find( ".mdle:") == std::string::npos;
    if( is_weak_relative)
        path = "./" + path;

    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<mi::mdl::IEntity_resolver> resolver(
        mdl->get_entity_resolver( /*module_cache*/ nullptr));
    Execution_context context;
    mi::base::Handle<mi::mdl::IThread_context> ctx( create_thread_context( mdl.get(), &context));

    mi::base::Handle<mi::mdl::IMDL_resource_set> resource_set(
        resolver->resolve_resource_file_name(
            path.c_str(), module_filename, module_name, /*pos*/ nullptr, ctx.get()));

    // Match the compatibility retry and error-count guard used for resources in the compiler.
    if( is_weak_relative
        && !resource_set
        && module_version <= mi::neuraylib::MDL_VERSION_1_5
        && resolver->access_messages().get_error_message_count() == 1) {
        resource_set = resolver->resolve_resource_file_name(
            path.c_str() + 1, module_filename, module_name, /*pos*/ nullptr, ctx.get());
    }
    log_messages( resolver->access_messages());

    if( !resource_set)
        return {};

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( resource_set->get_element( 0));
    if( !elem)
        return {};

    const char* filename = elem->get_filename( 0);
    return filename ? filename : "";
}

/// Decomposes a resolved filename of a resource into the various pieces:
///
/// - nullptr: memory-based resources, all strings are empty
/// - not part of a container: file-based resource, returns input in \p filename
/// - part of a container: container-based resource, splits input into \p container_filename
///   and \p container_membername
void decompose_resolved_filename(
    const char* resolved_filename,
    std::string& filename,
    std::string& container_filename,
    std::string& container_membername)
{
    filename.clear();
    container_filename.clear();
    container_membername.clear();

    // memory-based resources
    if( !resolved_filename)
        return;

    // file-based resources
    if( !is_container_member( resolved_filename)) {
        filename = resolved_filename;
        return;
    }

    // container-based resources
    container_filename   = get_container_filename( resolved_filename);
    container_membername = get_container_membername( resolved_filename);
}

/// Returns a decoded module name suitable for error messages. Support \c nullptr arguments.
std::string get_module_name_for_error_msg( const char* module_name)
{
    if( !module_name)
        return "(no module name available)";
    return decode_for_error_msg( module_name);
}

} // namespace

std::string unresolve_resource_filename(
    const char* filename,
    const char* module_filename,
    const char* module_name,
    Execution_context* context)
{
    ASSERT( M_SCENE, !module_filename || fs::u8path( module_filename).is_absolute());

    std::string norm_filename = HAL::Ospath::normpath_v2( filename);
    std::string shortened_filename;
    bool norm_filename_absolute = fs::u8path( norm_filename).is_absolute();

    SYSTEM::Access_module<PATH::Path_module> m_path_module( false);
    const std::vector<std::string>& mdl_paths
        = m_path_module->get_search_path( PATH::MDL);
    mi::Size mdl_paths_count = mdl_paths.size();
    for( mi::Size i = 0; shortened_filename.empty() && i < mdl_paths_count; ++i) {
        std::string path = HAL::Ospath::normpath_v2( mdl_paths[i]);
        if( path == ".") {
            if( !norm_filename_absolute)
                shortened_filename = norm_filename;
        } else {
            path += HAL::Ospath::sep();
            mi::Size path_size = path.size();
            if( norm_filename.substr( 0, path_size) == path)
                shortened_filename = norm_filename.substr( path_size);
        }
    }

    // return failure if no search path is a prefix
    if( shortened_filename.empty())
        return "";

    // construct MDL file path corresponding to shortened file name
    std::string file_path = "/" + convert_os_separators_to_slashes( shortened_filename);

    // return failure if re-resolving of file path yields a different filename
    std::string resolved_filename = resolve_resource_filename(
        file_path.c_str(), module_filename, module_name, /*do_log_messages*/ false, context);
    resolved_filename = HAL::Ospath::normpath_v2( resolved_filename);
    if( is_container_member( resolved_filename.c_str()))
        return "";
    if( resolved_filename != norm_filename)
        return "";

    // return absolute MDL file path in case of success
    ASSERT( M_SCENE, is_absolute_mdl_file_path( file_path));
    return file_path;
}

std::string unresolve_resource_filename(
    const char* container_filename,
    const char* container_membername,
    const char* module_filename,
    const char* module_name,
    Execution_context* context)
{
    ASSERT( M_SCENE, !module_filename || fs::u8path( module_filename).is_absolute());

    std::string norm_filename = HAL::Ospath::normpath_v2(container_filename);
    std::string shortened_filename;
    bool norm_filename_absolute = fs::u8path( norm_filename).is_absolute();

    SYSTEM::Access_module<PATH::Path_module> m_path_module( false);
    const std::vector<std::string>& mdl_paths
        = m_path_module->get_search_path( PATH::MDL);
    mi::Size mdl_paths_count = mdl_paths.size();
    for( mi::Size i = 0; shortened_filename.empty() && i < mdl_paths_count; ++i) {
        std::string path = HAL::Ospath::normpath_v2( mdl_paths[i]);
        if( path == ".") {
            if( !norm_filename_absolute)
                shortened_filename = norm_filename;
        } else {
            path += HAL::Ospath::sep();
            mi::Size path_size = path.size();
            if( norm_filename.substr( 0, path_size) == path)
                shortened_filename = norm_filename.substr( path_size);
        }
    }

    // return failure if no search path is a prefix
    if( shortened_filename.empty())
        return "";

    // construct MDL file path corresponding to shortened file name
    std::string file_path = "/" + convert_os_separators_to_slashes(container_membername);

    // return failure if re-resolving of file path yields a different filename
    std::string resolved_filename = resolve_resource_filename(
        file_path.c_str(), module_filename, module_name, /*do_log_messages*/ false, context);
    resolved_filename = HAL::Ospath::normpath_v2( resolved_filename);
    if( !is_container_member( resolved_filename.c_str()))
        return "";
    resolved_filename = get_container_filename( resolved_filename.c_str());
    if( resolved_filename != norm_filename)
        return "";

    // return absolute MDL file path in case of success
    ASSERT( M_SCENE, is_absolute_mdl_file_path( file_path));
    return file_path;
}

DB::Tag core_resource_to_tag(
    DB::Transaction* transaction,
    const mi::mdl::IValue_resource* value,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    switch( value->get_kind()) {

        case mi::mdl::IValue::VK_TEXTURE: {
            const auto* texture = cast<mi::mdl::IValue_texture>( value);
            return core_texture_to_tag(
                transaction,
                texture,
                module_filename,
                module_name,
                errors_are_warnings,
                context);
        }

        case mi::mdl::IValue::VK_LIGHT_PROFILE: {
            const auto* lp = cast<mi::mdl::IValue_light_profile>( value);
            return core_light_profile_to_tag(
                transaction,
                lp,
                module_filename,
                module_name,
                errors_are_warnings,
                context);
        }

        case mi::mdl::IValue::VK_BSDF_MEASUREMENT: {
            const auto* bsdfm = cast<mi::mdl::IValue_bsdf_measurement>( value);
            return core_bsdf_measurement_to_tag(
                transaction,
                bsdfm,
                module_filename,
                module_name,
                errors_are_warnings,
                context);
        }

        default:
            ASSERT( M_SCENE, false);
            return {};
    }
}

DB::Tag core_texture_to_tag(
    DB::Transaction* transaction,
    const mi::mdl::IValue_texture* value,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    mi::Uint32 tag_uint32 = value->get_tag_value();

    // Check whether the tag value is set before checking whether the string value is not set.
    // Resources in compiled materials typically do not have the string value set.
    if( tag_uint32)
        return DB::Tag( tag_uint32);

    const char* file_path = value->get_string_value();

    // Fail if neither tag nor string value is set.
    if( !file_path || !file_path[0])
        return {};

    mi::mdl::IType_texture::Shape shape
        = as<mi::mdl::IType_texture>( value->get_type())->get_shape();
    std::optional<TEXTURE::Color_space> color_space = convert_color_space(
        value->get_color_space());
    if( !color_space)
        return {};
    const char* selector = value->get_selector();
    if( selector && !selector[0])
        selector = nullptr;

    // Convert string value into tag value.
    return core_texture_to_tag(
        transaction,
        file_path,
        module_filename,
        module_name,
        errors_are_warnings,
        shape,
        color_space.value(),
        selector,
        /*shared*/ true,
        context);
}

DB::Tag core_texture_to_tag(
    DB::Transaction* transaction,
    const char* file_path,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    mi::mdl::IType_texture::Shape shape,
    const TEXTURE::Color_space& color_space,
    const char* selector,
    bool shared,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    // Check for volume textures.
    if( shape == mi::mdl::IType_texture::TS_3D) {
        std::string extension = STRING::to_lower( DISK::get_extension( file_path));
        if( extension == "vdb") {
            return core_volume_texture_to_tag(
                transaction,
                file_path,
                module_filename,
                module_name,
                errors_are_warnings,
                color_space,
                selector,
                /*shared*/ true,
                context);
        }
    }

    mi::base::Handle<mi::mdl::IMDL_resource_set> resource_set( get_resource_set(
        file_path, module_filename, module_name, /*do_log_messages*/ true, context));
    mi::base::Handle<const mi::mdl::IMDL_resource_element> element(
        resource_set ? resource_set->get_element( 0) : nullptr);
    if( !element) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "Failed to resolve \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, -4);
        }
        return {};
    }

    const char* first_filename = element->get_filename( 0);
    if( !first_filename)
        first_filename = "(no filename)";
    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        R"(Resolved "%s" in "%s" to "%s"%s.)",
        file_path,
        module_name,
        first_filename,
        resource_set->get_count() > 1 ? " ... " : "");

    // Consider the presence of a custom loading wait handle factory as a sign that the
    // application does not support callbacks under a mutex.
    bool no_callbacks_under_mutex = context && make_handle(
        context->get_interface_option<const mi::base::IInterface>(
            MDL_CTX_OPTION_LOADING_WAIT_HANDLE_FACTORY));
    if( no_callbacks_under_mutex)
        resource_set = new Local_mdl_resource_set( resource_set.get());

    Mdl_image_set image_set( resource_set.get(), file_path, selector);
    mi::base::Uuid hash = get_hash( resource_set.get());

    Transaction_lock lock( transaction);

    Resource_mode mode = convert_context_options_to_mode( context);
    ASSERT( M_SCENE, mode != NOT_RESOLVED);

    mi::Sint32 result = 0;
    DB::Tag tag = TEXTURE::load_mdl_texture(
        transaction, &image_set, mode, hash, shared, color_space, result);
    ASSERT( M_SCENE, result == 0 || result == -3 || result == -5 || result == -7 || result == -10);
    ASSERT( M_SCENE, tag.is_valid() ^ (result != 0));

    if( result != 0) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg;
        if( result == -3) {
            msg = std::string( "No image plugin found to handle \"") + file_path
                + "\" in \"" + decoded_mdl_module_name + "\".";
        } else if( result == -5) {
            msg = std::string( "Failure to open the file \"") + file_path
                + "\" in \"" + decoded_mdl_module_name + "\".";
        } else if( result == -7) {
            msg = std::string( "File format error in \"") + file_path
                + "\" in \"" + decoded_mdl_module_name + "\".";
        } else if( result == -10) {
            msg = std::string( "Failed to apply selector \"") + (selector ? selector : "")
                + "\" to \"" + file_path
                + "\" in \"" + decoded_mdl_module_name + "\".";
        }

        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, result);
        }
        return {};
    }

    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        "... and mapped to texture \"%s\" (tag %u).",
        transaction->tag_to_name( tag), tag.get_uint());

    return tag;
}

DB::Tag core_volume_texture_to_tag(
    DB::Transaction* transaction,
    const char* file_path,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    const TEXTURE::Color_space& color_space,
    const char* selector,
    bool shared,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    return {};
}

DB::Tag core_light_profile_to_tag(
    DB::Transaction* transaction,
    const mi::mdl::IValue_light_profile* value,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    mi::Uint32 tag_uint32 = value->get_tag_value();

    // Check whether the tag value is set before checking whether the string value is not set.
    // Resources in compiled materials typically do not have the string value set.
    if( tag_uint32)
        return DB::Tag( tag_uint32);

    const char* file_path = value->get_string_value();

    // Fail if neither tag nor string value is set.
    if( !file_path || !file_path[0])
        return {};

    // Convert string value into tag value.
    return core_light_profile_to_tag(
        transaction,
        file_path,
        module_filename,
        module_name,
        /*shared*/ true,
        errors_are_warnings,
        context);
}

DB::Tag core_light_profile_to_tag(
    DB::Transaction* transaction,
    const char* file_path,
    const char* module_filename,
    const char* module_name,
    bool shared,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    std::string extension = STRING::to_lower( DISK::get_extension( file_path));
    if( extension != "ies") {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "Invalid extension for light profile \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, -3);
        }
        return {};
    }

    mi::base::Handle<mi::mdl::IMDL_resource_set> resource_set( get_resource_set(
        file_path, module_filename, module_name, /*do_log_messages*/ true, context));
    mi::base::Handle<const mi::mdl::IMDL_resource_element> element(
        get_single_resource_element( resource_set.get()));

    if( !element) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "Failed to resolve \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, -4);
        }
        return {};
    }

    const char* resolved_filename = element->get_filename( 0);
    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        R"(Resolved "%s" in "%s" to "%s".)",
        file_path, module_name, resolved_filename ? resolved_filename : "(no filename)");

    const std::string& absolute_mdl_file_path = element->get_mdl_url( 0);
    mi::base::Uuid hash = get_hash( resource_set.get());

    std::string filename;
    std::string container_filename;
    std::string container_membername;
    decompose_resolved_filename(
        resolved_filename, filename, container_filename, container_membername);

    Transaction_lock lock( transaction);

    Resource_reader_impl wrapped_reader( element.get());
    Resource_mode mode = convert_context_options_to_mode( context);
    ASSERT( M_SCENE, mode != NOT_RESOLVED);

    mi::Sint32 result = 0;
    DB::Tag tag = LIGHTPROFILE::load_mdl_lightprofile(
        transaction,
        &wrapped_reader,
        filename,
        container_filename,
        container_membername,
        absolute_mdl_file_path,
        mode,
        hash,
        shared,
        result);
    ASSERT( M_SCENE, result == 0 || result == -7);
    ASSERT( M_SCENE, tag.is_valid() ^ (result != 0));

    if( result == -7) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "File format error in \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, result);
        }
        return {};
    }

    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        "... and mapped to lightprofile \"%s\" (tag %u).",
        transaction->tag_to_name( tag), tag.get_uint());
    return tag;
}

DB::Tag core_bsdf_measurement_to_tag(
    DB::Transaction* transaction,
    const mi::mdl::IValue_bsdf_measurement* value,
    const char* module_filename,
    const char* module_name,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    mi::Uint32 tag_uint32 = value->get_tag_value();

    // Check whether the tag value is set before checking whether the string value is not set.
    // Resources in compiled materials typically do not have the string value set.
    if( tag_uint32)
        return DB::Tag( tag_uint32);

    const char* file_path = value->get_string_value();

    // Fail if neither tag nor string value is set.
    if( !file_path || !file_path[0])
        return {};

    // Convert string value into tag value.
    return core_bsdf_measurement_to_tag(
        transaction,
        file_path,
        module_filename,
        module_name,
        /*shared*/ true,
        errors_are_warnings,
        context);
}

DB::Tag core_bsdf_measurement_to_tag(
    DB::Transaction* transaction,
    const char* file_path,
    const char* module_filename,
    const char* module_name,
    bool shared,
    bool errors_are_warnings,
    Execution_context* context)
{
    ASSERT( M_SCENE, context);

    std::string extension = STRING::to_lower( DISK::get_extension( file_path));
    if( extension != "mbsdf") {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "Invalid extension for BSDF measurement \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, -3);
        }
        return {};
    }

    mi::base::Handle<mi::mdl::IMDL_resource_set> resource_set( get_resource_set(
        file_path, module_filename, module_name, /*do_log_messages*/ true, context));
    mi::base::Handle<const mi::mdl::IMDL_resource_element> element(
        get_single_resource_element( resource_set.get()));

    if( !element) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "Failed to resolve \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, -4);
        }
        return {};
    }

    const char* resolved_filename = element->get_filename( 0);
    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        R"(Resolved "%s" in "%s" to "%s".)",
        file_path, module_name, resolved_filename ? resolved_filename : "(no filename)");

    const std::string& absolute_mdl_file_path = element->get_mdl_url( 0);
    mi::base::Uuid hash = get_hash( resource_set.get());

    std::string filename;
    std::string container_filename;
    std::string container_membername;
    decompose_resolved_filename(
        resolved_filename, filename, container_filename, container_membername);

    Transaction_lock lock( transaction);

    Resource_reader_impl wrapped_reader( element.get());
    Resource_mode mode = convert_context_options_to_mode( context);
    ASSERT( M_SCENE, mode != NOT_RESOLVED);

    mi::Sint32 result = 0;
    DB::Tag tag = BSDFM::load_mdl_bsdf_measurement(
        transaction,
        &wrapped_reader,
        filename,
        container_filename,
        container_membername,
        absolute_mdl_file_path,
        mode,
        hash,
        shared,
        result);
    ASSERT( M_SCENE, result == 0 || result == -7);
    ASSERT( M_SCENE, tag.is_valid() ^ (result != 0));

    if( result == -7) {
        std::string decoded_mdl_module_name = get_module_name_for_error_msg( module_name);
        std::string msg = std::string( "File format error in \"") + file_path
            + "\" in \"" + decoded_mdl_module_name + "\".";
        if( errors_are_warnings) {
            LOG::mod_log->warning( M_SCENE, LOG::Mod_log::C_IO, "%s", msg.c_str());
            add_warning_message( context, msg);
        } else {
            add_error_message( context, msg, result);
        }
        return {};
    }

    LOG::mod_log->debug( M_SCENE, LOG::Mod_log::C_IO,
        "... and mapped to scene element \"%s\" (tag %u).",
        transaction->tag_to_name( tag), tag.get_uint());
    return tag;
}

static std::atomic_uint32_t uniq_id_for_generate_suffix = 0;

std::string generate_suffix()
{
    return std::to_string( Uint32( uniq_id_for_generate_suffix++));
}

std::string generate_unique_db_name( DB::Transaction* transaction, const char* prefix)
{
    std::string prefix_str = prefix ? prefix : "";
    std::string name = prefix_str + "_" + generate_suffix();
    while( transaction->name_to_tag( name.c_str()))
        name = prefix_str + "_" + generate_suffix();
    return name;
}


// *********** Type_binder *************************************************************************

Type_binder::Type_binder( mi::mdl::IType_factory* type_factory)
  : m_type_factory( type_factory)
{
}

mi::Sint32 Type_binder::check_and_bind_type(
    const mi::mdl::IType* parameter_type, const mi::mdl::IType* argument_type)
{
    argument_type = m_type_factory->import( argument_type->skip_type_alias());

    // for non-arrays, parameter and argument type have to match exactly
    const auto* a_parameter_type = as<mi::mdl::IType_array>( parameter_type);
    const auto* a_argument_type  = as<mi::mdl::IType_array>( argument_type);
    if( !a_parameter_type || !a_argument_type)
        return parameter_type == argument_type ? 0 : -1;

    ASSERT( M_SCENE, a_argument_type->is_immediate_sized());

    // for immediate-sized arrays, parameter and argument types have to match exactly
    if( a_parameter_type->is_immediate_sized())
        return parameter_type == argument_type ? 0 : -1;

    // for deferred-sized arrays element types have to match exactly
    const mi::mdl::IType* e_argument_type  = a_argument_type->get_element_type();
    const mi::mdl::IType* e_parameter_type = a_parameter_type->get_element_type();
    if( e_argument_type != e_parameter_type)
        return -1;

    // if the parameter type is unbound, bind it
    const mi::mdl::IType_array* bound_parameter_type = get_bound_type( a_parameter_type);
    if( !bound_parameter_type) {
        bind_param_type( a_parameter_type, a_argument_type);
        return 0;
    }

    // the parameter type is bound, compare bounded type against argument type
    ASSERT( M_SCENE, bound_parameter_type->is_immediate_sized());
    [[maybe_unused]] const mi::mdl::IType* e_bound_parameter_type
        = bound_parameter_type->get_element_type();
    ASSERT( M_SCENE, e_bound_parameter_type == e_parameter_type);
    return bound_parameter_type == a_argument_type ? 0 : -2;
}

const mi::mdl::IType_array* Type_binder::get_bound_type( const mi::mdl::IType_array* a_type)
{
    // check if the type is bound
    auto it = m_type_bindings.find( a_type);
    if( it != m_type_bindings.end())
        return it->second;

    // check if the size is bound
    const mi::mdl::IType_array_size* a_size = a_type->get_deferred_size();
    auto size_it = m_size_bindings.find( a_size);
    if( size_it == m_size_bindings.end())
        return nullptr;

    // bind the type
    const mi::mdl::IType* e_type = a_type->get_element_type();
    const auto* bound_type
        = as<mi::mdl::IType_array>( m_type_factory->create_array( e_type, size_it->second));
    m_type_bindings[a_type] = bound_type;

    return bound_type;
}

void Type_binder::bind_param_type(
    const mi::mdl::IType_array* abs_type, const mi::mdl::IType_array* type)
{
    ASSERT( M_SCENE, !abs_type->is_immediate_sized() && type->is_immediate_sized());
    ASSERT( M_SCENE, abs_type->get_element_type() == type->get_element_type());
    const mi::mdl::IType_array_size* abs_size = abs_type->get_deferred_size();
    int size = type->get_size();
    m_size_bindings[abs_size] = size;
    m_type_bindings[abs_type] = type;
}

Input_stream_reader_impl::Input_stream_reader_impl( mi::mdl::IInput_stream* stream)
  : m_stream( stream, mi::base::DUP_INTERFACE),
    m_eof( false)
{
}

mi::Sint64 Input_stream_reader_impl::read( char* buffer, mi::Sint64 size)
{
    mi::Sint64 read_size = 0;

    while( read_size < size) {
        int c = m_stream->read_char();
        if( c == -1) {
            m_eof = true;
            break;
        }
        buffer[read_size++] = c;
    }

    return read_size;
}

bool Input_stream_reader_impl::readline( char* buffer, mi::Sint32 size)
{
    if( size == 0)
        return false;

    mi::Sint64 read_size = 0;

    while( read_size < size-1) {
        int c = m_stream->read_char();
        if( c == -1) {
            m_eof = true;
            break;
        }
        buffer[read_size++] = c;
        if( c == '\n')
            break;
    }

    buffer[read_size++] = '\0';

    return true;
}

Output_stream_impl::Output_stream_impl( mi::neuraylib::IWriter* writer)
  : m_writer( writer, mi::base::DUP_INTERFACE),
    m_error( false)
{
}

void Output_stream_impl::write_char( char c)
{
    mi::Sint64 out_len = m_writer->write( &c, 1);
    if( out_len != 1)
        m_error = true;
}

void Output_stream_impl::write( const char* s)
{
    size_t in_len = strlen( s);
    mi::Sint64 out_len = m_writer->write( s, in_len);
    if( static_cast<size_t>(out_len) != in_len)
        m_error = true;
}

void Output_stream_impl::flush()
{
    if( !m_writer->flush())
        m_error = true;
}

bool Output_stream_impl::unput( char c)
{
    // unsupported
    return false;
}

Resource_reader_impl::Resource_reader_impl( mi::mdl::IMDL_resource_reader* reader)
  : m_reader( reader, mi::base::DUP_INTERFACE),
    m_reader_opened( true)
{
}

Resource_reader_impl::Resource_reader_impl( const mi::mdl::IMDL_resource_element* element)
  : m_element( element, mi::base::DUP_INTERFACE)
{
}

bool Resource_reader_impl::eof() const
{
    return !get_reader() || tell_absolute() == get_file_size();
}

bool Resource_reader_impl::rewind()
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    return reader && reader->seek( 0, mi::mdl::IMDL_resource_reader::MDL_SEEK_SET);
}

mi::Sint64 Resource_reader_impl::tell_absolute() const
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    return reader ? reader->tell() : 0;
}

bool Resource_reader_impl::seek_absolute( mi::Sint64 pos)
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    return reader && reader->seek( pos, mi::mdl::IMDL_resource_reader::MDL_SEEK_SET);
}

mi::Sint64 Resource_reader_impl::get_file_size() const
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    if( !reader)
        return 0;

    mi::Uint64 pos = reader->tell();
    reader->seek( 0, mi::mdl::IMDL_resource_reader::MDL_SEEK_END);
    mi::Uint64 size = reader->tell();
    reader->seek( pos, mi::mdl::IMDL_resource_reader::MDL_SEEK_SET);
    return size;
}

bool Resource_reader_impl::seek_end()
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    return reader && reader->seek( 0, mi::mdl::IMDL_resource_reader::MDL_SEEK_END);
}

mi::Sint64 Resource_reader_impl::read( char* buffer, mi::Sint64 size)
{
    mi::mdl::IMDL_resource_reader* reader = get_reader();
    if( !reader)
        return -1;
    return reader->read( buffer, size);
}

bool Resource_reader_impl::readline( char* buffer, mi::Sint32 size)
{
    if( size == 0)
        return false;

    mi::mdl::IMDL_resource_reader* reader = get_reader();
    if( !reader)
        return false;

    mi::Size data_size    = get_file_size();
    mi::Size current      = tell_absolute();
    mi::Size offset       = 0;
    bool more_input       = current < data_size;
    bool more_output      = offset < static_cast<mi::Size>( size-1);
    bool newline_not_seen = true;
    while( more_input && more_output && newline_not_seen) {
        reader->read( buffer + offset, 1);
        newline_not_seen  = buffer[offset] != '\n';
        ++current;
        ++offset;
        more_input        = current < data_size;
        more_output       = offset < static_cast<mi::Size>( size-1);
    }
    buffer[offset] = '\0';
    return true;
}

mi::mdl::IMDL_resource_reader* Resource_reader_impl::get_reader() const
{
    if( !m_reader_opened && m_element) {
        m_reader = mi::base::Handle<mi::mdl::IMDL_resource_reader>( m_element->open_reader( 0));
        m_reader_opened = true;
    }

    return m_reader.get();
}

Input_stream_impl::Input_stream_impl( mi::neuraylib::IReader* reader, std::string filename)
  : m_reader( reader, mi::base::DUP_INTERFACE),
    m_filename( std::move( filename))
{
}

int Input_stream_impl::read_char()
{
    char c;
    mi::Sint64 result = m_reader->read( &c, 1);
    return result <= 0 ? -1 : c;
}

const char* Input_stream_impl::get_filename()
{
    return !m_filename.empty() ? m_filename.c_str() : nullptr;
}

Mdle_input_stream_impl::Mdle_input_stream_impl(
    mi::neuraylib::IReader* reader, const std::string& filename)
  : Input_stream_impl( reader, filename)
{
}

int Mdle_input_stream_impl::read_char()
{
    return Input_stream_impl::read_char();
}

const char* Mdle_input_stream_impl::get_filename()
{
    return Input_stream_impl::get_filename();
}

Mdl_resource_reader_impl::Mdl_resource_reader_impl(
    mi::neuraylib::IReader* reader,
    std::string  file_path,
    std::string  filename,
    const mi::base::Uuid& hash)
  : m_reader( reader, mi::base::DUP_INTERFACE),
    m_file_path( std::move( file_path)),
    m_filename( std::move( filename)),
    m_hash( hash)
{
    ASSERT( M_SCENE, reader->supports_absolute_access());
}

Uint64 Mdl_resource_reader_impl::read( void* ptr, Uint64 size)
{
    return m_reader->read( static_cast<char*>( ptr), size);
}

Uint64 Mdl_resource_reader_impl::tell()
{
    return m_reader->tell_absolute();
}

bool Mdl_resource_reader_impl::seek( Sint64 offset, Position origin)
{
    mi::Sint64 position = 0;
    switch( origin) {
        case MDL_SEEK_SET: position = 0; break;
        case MDL_SEEK_CUR: position = m_reader->tell_absolute(); break;
        case MDL_SEEK_END: position = m_reader->get_file_size(); break;
    }

    return m_reader->seek_absolute( position + offset);
}

const char* Mdl_resource_reader_impl::get_filename() const
{
    return !m_filename.empty() ? m_filename.c_str() : nullptr;
}

const char* Mdl_resource_reader_impl::get_mdl_url() const
{
    return !m_file_path.empty() ? m_file_path.c_str() : nullptr;
}

bool Mdl_resource_reader_impl::get_resource_hash( unsigned char hash[16])
{
    return convert_hash( m_hash, hash);
}

mi::neuraylib::IReader* Mdl_container_callback::get_reader(
    const char* container_filename, const char* member_filename)
{
    ASSERT( M_SCENE, container_filename && member_filename);

    SYSTEM::Access_module<MDLC::Mdlc_module> mdlc_module( false);
    mi::base::Handle<mi::mdl::IMDL> mdl( mdlc_module->get_mdl());
    mi::base::Handle<mi::mdl::IInput_stream> input_stream;

    if (is_archive_filename(container_filename))
    {
        mi::base::Handle<mi::mdl::IArchive_tool> archive_tool(mdl->create_archive_tool());
        input_stream = archive_tool->get_file_content(container_filename, member_filename);
    }
    else if (is_mdle_filename(container_filename))
    {
        mi::base::Handle<mi::mdl::IEncapsulate_tool> mdle_tool(mdl->create_encapsulate_tool());
        input_stream = mdle_tool->get_file_content(container_filename, member_filename);
    }

    if (!input_stream)
        return nullptr;

    mi::base::Handle<mi::mdl::IMDL_resource_reader> file_random_access(
        input_stream->get_interface<mi::mdl::IMDL_resource_reader>());

    ASSERT( M_SCENE, file_random_access.get());
    return new Resource_reader_impl( file_random_access.get());
}

Mdl_image_set::Mdl_image_set(
    mi::mdl::IMDL_resource_set* set, const std::string& file_path, const char* selector)
  : m_resource_set( set, mi::base::DUP_INTERFACE),
    m_selector( selector ? selector : ""),
    m_is_container( false)
{
    mi::base::Handle<const mi::mdl::IMDL_resource_element> element( set->get_element( 0));
    const char* first_filename = element ? element->get_filename( 0) : nullptr;
    if( first_filename) {
        m_container_filename = MDL::get_container_filename( first_filename);
        m_is_container = !m_container_filename.empty();
    }

    m_mdl_file_path = set->get_mdl_url_mask();

    m_file_format = STRING::to_lower( DISK::get_extension( m_mdl_file_path));
}

bool Mdl_image_set::is_mdl_container() const
{
    return m_is_container;
}

const char* Mdl_image_set::get_original_filename() const
{
    return "";
}

const char* Mdl_image_set::get_container_filename() const
{
    return m_container_filename.c_str();
}

const char* Mdl_image_set::get_mdl_file_path() const
{
    return m_mdl_file_path.c_str();
}

const char* Mdl_image_set::get_selector() const
{
    return !m_selector.empty() ? m_selector.c_str() : nullptr;
}

const char* Mdl_image_set::get_image_format() const
{
    return m_file_format.c_str();
}

bool Mdl_image_set::is_uvtile() const
{
    return m_resource_set->get_udim_mode() != mi::mdl::NO_UDIM;
}

bool Mdl_image_set::is_animated() const
{
    return m_resource_set->has_sequence_marker();
}

mi::Size Mdl_image_set::get_length() const
{
    return m_resource_set->get_count();
}

mi::Size Mdl_image_set::get_frame_number( mi::Size f) const
{
    ASSERT( M_SCENE, f < get_length());

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    return elem->get_frame_number();
}

mi::Size Mdl_image_set::get_frame_length( mi::Size f) const
{
    ASSERT( M_SCENE, f < get_length());

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    return elem->get_count();
}

void Mdl_image_set::get_uvtile_uv( mi::Size f, mi::Size i, mi::Sint32 &u, mi::Sint32 &v) const
{
    ASSERT( M_SCENE, f < get_length());
    ASSERT( M_SCENE, i < get_frame_length( f));

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    if( m_resource_set->get_udim_mode() == mi::mdl::NO_UDIM) {
        u = 0;
        v = 0;
    } else {
        elem->get_udim_mapping( i, u, v);
    }
}

const char* Mdl_image_set::get_resolved_filename( mi::Size f, mi::Size i) const
{
    ASSERT( M_SCENE, f < get_length());
    ASSERT( M_SCENE, i < get_frame_length( f));

    if( m_is_container)
        return "";

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    const char* s = elem->get_filename( i);
    return s ? s : "";
}

const char* Mdl_image_set::get_container_membername( mi::Size f, mi::Size i) const
{
    ASSERT( M_SCENE, f < get_length());
    ASSERT( M_SCENE, i < get_frame_length( f));

    if( !m_is_container)
        return "";

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    const char* filename = elem->get_filename( i);
    const char* membername = MDL::get_container_membername( filename);
    ASSERT( M_SCENE, membername[0] != '\0');
    return membername;
}

mi::neuraylib::IReader* Mdl_image_set::open_reader( mi::Size f, mi::Size i) const
{
    ASSERT( M_SCENE, f < get_length());
    ASSERT( M_SCENE, i < get_frame_length( f));

    mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( m_resource_set->get_element( f));
    mi::base::Handle<mi::mdl::IMDL_resource_reader> reader( elem->open_reader( i));
    return reader ? new Resource_reader_impl( reader.get()) : nullptr;
}

mi::neuraylib::ICanvas* Mdl_image_set::get_canvas( mi::Size f, mi::Size i) const
{
    return nullptr;
}

std::string lookup_thumbnail(
    const std::string& module_filename,
    const std::string& module_name,
    mi::neuraylib::Mdl_version module_version,
    const std::string& def_simple_name,
    const IAnnotation_block* annotations,
    mi::mdl::IArchive_tool* archive_tool)
{
    for( mi::Size i = 0; annotations && i < annotations->get_size(); ++i) {

        mi::base::Handle<const IAnnotation> anno( annotations->get_annotation( i));
        if( !anno)
            continue;

        if( strcmp( anno->get_name(), "::anno::thumbnail(string)") != 0)
            continue;

         mi::base::Handle<const IExpression_list> expressions(
             anno->get_arguments());
         ASSERT( M_SCENE, expressions->get_size() == 1);

         mi::base::Handle<const IExpression_constant> expr(
             expressions->get_expression<IExpression_constant>( mi::Size( 0)));
         if( !expr)
             break;

         mi::base::Handle<const IValue_string> vstr( expr->get_value<IValue_string>());
         ASSERT( M_SCENE, vstr);

         // lookup file
         std::string file = resolve_thumbnail_filename(
             vstr->get_value(),
             module_filename.c_str(),
             module_name.c_str(),
             module_version);
         if( !file.empty())
             return file;
         break;
    }

    // construct thumbnail filename according to the "old" convention
    // module_name.def_simple_name.ext
    const char* ext[] = {"png", "jpg", "jpeg", "PNG", "JPG", "JPEG", nullptr};

    // located in container?
    if( is_archive_filename( module_filename) || is_mdle_filename( module_filename)) {

        std::string module_container_filename
            = get_container_filename( module_filename.c_str());
        std::string module_container_membername
            = get_container_membername( module_filename.c_str());

        if( !has_mdl_suffix( module_container_membername)) {
            assert( false);
            return "";
        }

        // remove ".mdl" to obtain module base name
        std::string module_container_member_basename
            = strip_dot_mdl_suffix( module_container_membername);

        // construct thumbnail base name
        std::string thumbnail_container_member_basename
            = module_container_member_basename + '.' + def_simple_name + '.';

        // check for supported file types
        for( int i = 0; ext[i] != nullptr; ++i) {
            std::string thumbnail_container_membername
                = thumbnail_container_member_basename + ext[i];
            mi::base::Handle<mi::mdl::IInput_stream> file( archive_tool->get_file_content(
                module_container_filename.c_str(), thumbnail_container_membername.c_str()));
            if( file)
                return module_container_filename + ':' + thumbnail_container_membername;
        }

        return "";
    }

    // string-based module?
    if( !has_mdl_suffix( module_filename))
        return "";

    // remove ".mdl" to obtain module base name
    std::string module_basename = strip_dot_mdl_suffix( module_filename);
    assert( !module_basename.empty());

    // construct thumbnail base name
    std::string thumbnail_basename = module_basename + '.' + def_simple_name + '.';

    // check for supported file types
    for( int i = 0; ext[i] != nullptr; ++i) {
        std::string thumbnail_filename = thumbnail_basename + ext[i];
        std::error_code ec;
        if( fs::is_regular_file( fs::u8path( thumbnail_filename), ec))
            return thumbnail_filename;
    }

    return "";
}

Local_mdl_resource_element::Local_mdl_resource_element( const mi::mdl::IMDL_resource_element* other)
  : m_frame( other->get_frame_number())
{
    size_t count = other->get_count();
    m_entries.resize( count);

    for( size_t i = 0; i < count; ++i) {
        Resource_element_entry& e = m_entries[i];
        const char* mdl_url = other->get_mdl_url( i);
        if( mdl_url)
            e.m_mdl_url = mdl_url;
        const char* filename = other->get_filename( i);
        if( filename)
            e.m_filename = filename;
        other->get_udim_mapping( i, e.m_u, e.m_v);
        mi::base::Handle<mi::mdl::IMDL_resource_reader> reader( other->open_reader( i));
        e.m_reader = reader ? new Local_mdl_resource_reader( reader.get()) : nullptr;
        e.m_hash_valid = other->get_resource_hash( i, e.m_hash);
    }
}

size_t Local_mdl_resource_element::get_frame_number() const
{
    return m_frame;
}

size_t Local_mdl_resource_element::get_count() const
{
    return m_entries.size();
}

const char* Local_mdl_resource_element::get_mdl_url( size_t i) const
{
    if( i >= m_entries.size())
        return nullptr;

    const Resource_element_entry& elem = m_entries[i];
    return !elem.m_mdl_url.empty() ? elem.m_mdl_url.c_str() : nullptr;
}

const char* Local_mdl_resource_element::get_filename( size_t i) const
{
    if( i >= m_entries.size())
        return nullptr;

    const Resource_element_entry& elem = m_entries[i];
    return !elem.m_filename.empty() ? elem.m_filename.c_str() : nullptr;
}

bool Local_mdl_resource_element::get_udim_mapping( size_t i, int& u, int& v) const
{
    if( i >= m_entries.size())
        return false;

    const Resource_element_entry& elem = m_entries[i];
    u = elem.m_u;
    v = elem.m_v;
    return true;
}

mi::mdl::IMDL_resource_reader* Local_mdl_resource_element::open_reader( size_t i) const
{
    if( i >= m_entries.size())
        return nullptr;

    const Resource_element_entry& elem = m_entries[i];
    if( !elem.m_reader)
        return nullptr;

    elem.m_reader->retain();
    return elem.m_reader.get();
}

bool Local_mdl_resource_element::get_resource_hash( size_t i, unsigned char hash[16]) const
{
    if( i >= m_entries.size())
        return false;

    const Resource_element_entry& elem = m_entries[i];
    if( !elem.m_hash_valid)
        return false;

    memcpy( hash, elem.m_hash, 16);
    return true;
}

Local_mdl_resource_set::Local_mdl_resource_set( mi::mdl::IMDL_resource_set* other)
  : m_first_frame( other->get_first_frame()),
    m_last_frame( other->get_last_frame()),
    m_has_sequence_marker( other->has_sequence_marker()),
    m_udim_mode( other->get_udim_mode())
{
    const char* mdl_url_mask = other->get_mdl_url_mask();
    if( mdl_url_mask)
        m_mdl_url_mask = mdl_url_mask;

    const char* filename_mask = other->get_filename_mask();
    if( filename_mask)
        m_filename_mask = filename_mask;

    size_t count = other->get_count();
    m_elements.reserve( count);

    m_element_idx.resize( m_last_frame - m_first_frame + (count > 0 ? 1 : 0), ~size_t(0));

    for( size_t i = 0; i < count; ++i) {
        size_t idx = m_elements.size();
        mi::base::Handle<const mi::mdl::IMDL_resource_element> elem( other->get_element( i));
        size_t frame = elem->get_frame_number();
        m_elements.push_back( mi::base::make_handle( new Local_mdl_resource_element( elem.get())));
        m_element_idx[frame - m_first_frame] = idx;
    }
}

const char* Local_mdl_resource_set::get_mdl_url_mask() const
{
    return !m_mdl_url_mask.empty() ? m_mdl_url_mask.c_str() : nullptr;
}

const char* Local_mdl_resource_set::get_filename_mask() const
{
    return !m_filename_mask.empty() ? m_filename_mask.c_str() : nullptr;
}

size_t Local_mdl_resource_set::get_count() const
{
    return m_elements.size();
}

bool Local_mdl_resource_set::has_sequence_marker() const
{
    return m_has_sequence_marker;
};

mi::mdl::UDIM_mode Local_mdl_resource_set::get_udim_mode() const
{
    return m_udim_mode;
};

const mi::mdl::IMDL_resource_element* Local_mdl_resource_set::get_element( size_t i) const
{
    if( i >= m_elements.size())
        return nullptr;

    const auto& elem = m_elements[i];
    elem->retain();
    return elem.get();
}

size_t Local_mdl_resource_set::get_first_frame() const
{
    return m_first_frame;
}

size_t Local_mdl_resource_set::get_last_frame() const
{
    return m_last_frame;
}

const mi::mdl::IMDL_resource_element* Local_mdl_resource_set::get_frame( size_t frame) const
{
    if( frame < m_first_frame || frame > m_last_frame)
        return nullptr;

    size_t idx = m_element_idx[frame - m_first_frame];
    if( idx == ~size_t(0))
        return nullptr;

    const auto& elem = m_elements[idx];
    elem->retain();
    return elem.get();
}

Local_mdl_resource_reader::Local_mdl_resource_reader( mi::mdl::IMDL_resource_reader* other)
{
    const char* mdl_url = other->get_mdl_url();
    if( mdl_url)
        m_mdl_url = mdl_url;

    const char* filename = other->get_filename();
    if( filename)
        m_filename = filename;

    m_hash_valid = other->get_resource_hash( m_hash);

    m_size = 0;
    m_position = 0;
    bool success = other->seek( 0, mi::mdl::IMDL_resource_reader::MDL_SEEK_END);
    if( !success)
       return;

    m_size = other->tell();
    success = other->seek( 0, mi::mdl::IMDL_resource_reader::MDL_SEEK_SET);
    if( !success)
       return;

    m_data.resize( m_size);
    mi::Uint64 count = other->read( m_data.data(), m_size);
    if( count < m_size) {
        m_size = count;
        m_data.resize( m_size);
    }
}

mi::Uint64 Local_mdl_resource_reader::read( void* ptr, mi::Uint64 size)
{
   mi::Uint64 count = std::min( size, m_size-m_position);
   memcpy( ptr, &m_data[m_position], count);
   m_position += count;
   return count;
}

bool Local_mdl_resource_reader::seek(
    mi::Sint64 offset, mi::mdl::IMDL_resource_reader::Position origin)
{
    switch( origin) {

        case mi::mdl::IMDL_resource_reader::MDL_SEEK_SET:
            if( offset > static_cast<mi::Sint64>( m_size))
                return false;
            m_position = offset;
            return true;

        case mi::mdl::IMDL_resource_reader::MDL_SEEK_CUR:
            if(    offset > static_cast<mi::Sint64>( m_size-m_position)
                || offset < - static_cast<mi::Sint64>( m_position))
                return false;
            m_position += offset;
            return true;

        case mi::mdl::IMDL_resource_reader::MDL_SEEK_END:
            if( offset > static_cast<mi::Sint64>( m_size))
                return false;
            m_position = m_size - offset;
            return true;

    }

    ASSERT( M_SCENE, false);
    return false;
}

const char* Local_mdl_resource_reader::get_filename() const
{
    return !m_filename.empty() ? m_filename.c_str() : nullptr;
}

const char* Local_mdl_resource_reader::get_mdl_url() const
{
    return !m_mdl_url.empty() ? m_mdl_url.c_str() : nullptr;
}

bool Local_mdl_resource_reader::get_resource_hash( unsigned char hash[16])
{
    if( !m_hash_valid)
        return false;

    memcpy( hash, m_hash, 16);
    return true;
}

} // namespace DETAIL

} // namespace MDL

} // namespace MI

