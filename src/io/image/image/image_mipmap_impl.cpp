/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "i_image.h"
#include "image_canvas_impl.h"
#include "image_mipmap_impl.h"

#include <mi/base/handle.h>
#include <mi/math/color.h>
#include <mi/base/types.h>
#include <mi/math/function.h>
#include <mi/neuraylib/itile.h>
#include <mi/neuraylib/iimage_plugin.h>

#include <base/system/main/access_module.h>
#include <base/lib/log/i_log_assert.h>
#include <base/lib/log/i_log_logger.h>
#include <base/hal/disk/disk_file_reader_writer_impl.h>
#include <base/hal/disk/disk_memory_reader_writer_impl.h>
#include <base/hal/disk/disk_utils.h>


namespace MI {

namespace IMAGE {

Mipmap_impl::Mipmap_impl()
{
    m_nr_of_levels = 1;
    m_nr_of_provided_levels = 1;
    m_levels.resize( m_nr_of_levels);
    m_levels[0] = new Canvas_impl( PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr);
    mi::base::Handle<mi::neuraylib::ITile> tile( m_levels[0]->get_tile());
    const mi::math::Color pink( 1.0f, 0.0f, 1.0f, 1.0f);
    tile->set_pixel( 0, 0, &pink.r);
    m_last_created_level = 0;
    m_is_cubemap = false;
    m_legacy_gamma = get_default_gamma( PT_RGBA);
}

Mipmap_impl::Mipmap_impl(
    Pixel_type pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    bool is_cubemap,
    const mi::neuraylib::IColor_space* color_space)
{
    // check incorrect arguments
    ASSERT( M_IMAGE, pixel_type != PT_UNDEF);
    ASSERT( M_IMAGE, width > 0 && height > 0 && layers > 0);
    ASSERT( M_IMAGE, !is_cubemap || layers == 6);

    m_nr_of_levels = 1 + mi::math::log2_int( std::min( width, height));
    m_nr_of_provided_levels = 0;

    m_levels.resize( m_nr_of_levels);
    m_levels[0] = new Canvas_impl(
        pixel_type, width, height, layers, is_cubemap, color_space);

    m_last_created_level = 0;
    m_is_cubemap = is_cubemap;
    m_legacy_gamma = get_default_gamma( pixel_type);
}

Mipmap_impl::Mipmap_impl(
    File_based,
    const std::string& filename,
    const char* selector,
    bool only_first_level,
    mi::Sint32* errors)
{
    mi::Sint32 dummy_errors = 0;
    if( !errors)
        errors = &dummy_errors;

    m_nr_of_levels = 1;
    m_nr_of_provided_levels = 0;
    m_levels.resize( m_nr_of_levels);
    m_levels[0] = new Canvas_impl( PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr);
    mi::base::Handle<mi::neuraylib::ITile> tile( m_levels[0]->get_tile());
    const mi::math::Color pink( 1.0f, 0.0f, 1.0f, 1.0f);
    tile->set_pixel( 0, 0, &pink.r);
    m_last_created_level = 0;
    m_is_cubemap = false;
    m_legacy_gamma = get_default_gamma( PT_RGBA);

    DISK::File_reader_impl reader;
    if( !reader.open( filename.c_str())) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            "Failed to open image file \"%s\".", filename.c_str());
        *errors = -5;
        return;
    }

    std::string extension = DISK::get_extension( filename);

    SYSTEM::Access_module<Image_module> image_module( false);
    mi::neuraylib::IImage_plugin* plugin
        = image_module->find_plugin_for_import( extension.c_str(), &reader);
    if( !plugin) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            "No image plugin found to handle \"%s\".", filename.c_str());
        *errors = -3;
        return;
    }

    bool plugin_supports_selectors = plugin->supports_selectors();
    const char* plugin_selector = plugin_supports_selectors ? selector : nullptr;
    mi::base::Handle<mi::neuraylib::IImage_file> image_file(
        plugin->open_for_reading( &reader, plugin_selector));
    if( !image_file) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            R"(The image plugin "%s" failed to import "%s".)",
            plugin->get_name(), filename.c_str());
        *errors = -7;
        return;
    }

    m_legacy_gamma = image_file->get_legacy_gamma();

    m_levels.clear();

    const mi::Uint32 width  = image_file->get_resolution_x( 0);
    const mi::Uint32 height = image_file->get_resolution_y( 0);

    m_nr_of_levels = 1 + mi::math::log2_int( std::min( width, height));
    m_nr_of_provided_levels = only_first_level ? 1 : image_file->get_miplevels();
    if( m_nr_of_provided_levels > m_nr_of_levels)
        m_nr_of_provided_levels = m_nr_of_levels;
    m_last_created_level = m_nr_of_provided_levels-1;

    m_levels.resize( m_nr_of_levels);

    *errors = 0;

    for( mi::Uint32 i = 0; i < m_nr_of_provided_levels; ++i) {
        mi::Sint32 errors_iteration = 0;
        m_levels[i] = new Canvas_impl(
            File_based(),
            filename,
            selector,
            i,
            image_file.get(),
            plugin_supports_selectors,
            &errors_iteration);
        if( *errors == 0)
            *errors = errors_iteration;
    }

    m_is_cubemap = false;
    mi::base::Handle<ICanvas> canvas_internal( m_levels[0]->get_interface<ICanvas>());
    if( canvas_internal)
        m_is_cubemap = canvas_internal->get_is_cubemap();
}

Mipmap_impl::Mipmap_impl(
    Container_based,
    mi::neuraylib::IReader* reader,
    const std::string& container_filename,
    const std::string& member_filename,
    const char* selector,
    bool only_first_level,
    mi::Sint32* errors)
{
    mi::Sint32 dummy_errors = 0;
    if( !errors)
        errors = &dummy_errors;

    m_nr_of_levels = 1;
    m_nr_of_provided_levels = 0;
    m_levels.resize( m_nr_of_levels);
    m_levels[0] = new Canvas_impl( PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr);
    mi::base::Handle<mi::neuraylib::ITile> tile( m_levels[0]->get_tile());
    const mi::math::Color pink( 1.0f, 0.0f, 1.0f, 1.0f);
    tile->set_pixel( 0, 0, &pink.r);
    m_last_created_level = 0;
    m_is_cubemap = false;
    m_legacy_gamma = get_default_gamma( PT_RGBA);

    if( !reader) {
        *errors = -1;
        return;
    }

    if( !reader->supports_absolute_access()) {
        *errors = -6;
        return;
    }

    std::string extension = DISK::get_extension( member_filename);

    SYSTEM::Access_module<Image_module> image_module( false);
    mi::neuraylib::IImage_plugin* plugin
        = image_module->find_plugin_for_import( extension.c_str(), reader);
    if( !plugin) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            R"(No image plugin found to handle "%s" in "%s".)",
            member_filename.c_str(), container_filename.c_str());
        *errors = -3;
        return;
    }

    bool plugin_supports_selectors = plugin->supports_selectors();
    const char* plugin_selector = plugin_supports_selectors ? selector : nullptr;
    mi::base::Handle<mi::neuraylib::IImage_file> image_file(
        plugin->open_for_reading( reader, plugin_selector));
    if( !image_file) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            R"(The image plugin "%s" failed to import "%s" in "%s".)",
            plugin->get_name(), member_filename.c_str(), container_filename.c_str());
        *errors = -7;
        return;
    }

    m_legacy_gamma = image_file->get_legacy_gamma();

    m_levels.clear();

    const mi::Uint32 width  = image_file->get_resolution_x( 0);
    const mi::Uint32 height = image_file->get_resolution_y( 0);

    m_nr_of_levels = 1 + mi::math::log2_int( std::min( width, height));
    m_nr_of_provided_levels = only_first_level ? 1 : image_file->get_miplevels();
    if( m_nr_of_provided_levels > m_nr_of_levels)
        m_nr_of_provided_levels = m_nr_of_levels;
    m_last_created_level = m_nr_of_provided_levels-1;

    m_levels.resize( m_nr_of_levels);

    *errors = 0;

    for( mi::Uint32 i = 0; i < m_nr_of_provided_levels; ++i) {
        mi::Sint32 errors_iteration = 0;
        m_levels[i] = new Canvas_impl(
            Container_based(),
            reader,
            container_filename,
            member_filename,
            selector,
            i,
            image_file.get(),
            plugin_supports_selectors,
            &errors_iteration);
        if( *errors == 0)
            *errors = errors_iteration;
    }

    m_is_cubemap = false;
    mi::base::Handle<ICanvas> canvas_internal( m_levels[0]->get_interface<ICanvas>());
    if( canvas_internal)
        m_is_cubemap = canvas_internal->get_is_cubemap();
}

Mipmap_impl::Mipmap_impl(
    Memory_based,
    mi::neuraylib::IReader* reader,
    const char* image_format,
    const char* selector,
    const char* mdl_file_path,
    bool only_first_level,
    mi::Sint32* errors)
{
    mi::Sint32 dummy_errors = 0;
    if( !errors)
        errors = &dummy_errors;

    m_nr_of_levels = 1;
    m_nr_of_provided_levels = 0;
    m_levels.resize( m_nr_of_levels);
    m_levels[0] = new Canvas_impl( PT_RGBA, 1, 1, 1, false, /*color_space*/ nullptr);
    mi::base::Handle<mi::neuraylib::ITile> tile( m_levels[0]->get_tile());
    const mi::math::Color pink( 1.0f, 0.0f, 1.0f, 1.0f);
    tile->set_pixel( 0, 0, &pink.r);
    m_last_created_level = 0;
    m_is_cubemap = false;
    m_legacy_gamma = get_default_gamma( PT_RGBA);

    if( !reader) {
        *errors = -1;
        return;
    }

    if( !reader->supports_absolute_access()) {
        *errors = -6;
        return;
    }

    SYSTEM::Access_module<Image_module> image_module( false);
    mi::neuraylib::IImage_plugin* plugin
        = image_module->find_plugin_for_import( image_format, reader);
    if( !plugin) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            "No image plugin found to handle a memory-based image with image format \"%s\".",
            image_format);
        *errors = -3;
        return;
    }

    bool plugin_supports_selectors = plugin->supports_selectors();
    const char* plugin_selector = plugin_supports_selectors ? selector : nullptr;
    mi::base::Handle<mi::neuraylib::IImage_file> image_file(
        plugin->open_for_reading( reader, plugin_selector));
    if( !image_file) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO,
            "The image plugin \"%s\" failed to import a memory-based image with image format "
            "\"%s\".", plugin->get_name(), image_format);
        *errors = -7;
        return;
    }

    m_legacy_gamma = image_file->get_legacy_gamma();

    m_levels.clear();

    const mi::Uint32 width  = image_file->get_resolution_x( 0);
    const mi::Uint32 height = image_file->get_resolution_y( 0);

    m_nr_of_levels = 1 + mi::math::log2_int( std::min( width, height));
    m_nr_of_provided_levels = only_first_level ? 1 : image_file->get_miplevels();
    if( m_nr_of_provided_levels > m_nr_of_levels)
        m_nr_of_provided_levels = m_nr_of_levels;
    m_last_created_level = m_nr_of_provided_levels-1;

    m_levels.resize( m_nr_of_levels);

    *errors = 0;

    for( mi::Uint32 i = 0; i < m_nr_of_provided_levels; ++i) {
        mi::Sint32 errors_iteration = 0;
        m_levels[i] = new Canvas_impl(
            Memory_based(),
            reader,
            image_format,
            selector,
            mdl_file_path,
            i,
            image_file.get(),
            plugin_supports_selectors,
            &errors_iteration);
        if( *errors == 0)
            *errors = errors_iteration;
    }

    m_is_cubemap = false;
    mi::base::Handle<ICanvas> canvas_internal( m_levels[0]->get_interface<ICanvas>());
    if( canvas_internal)
        m_is_cubemap = canvas_internal->get_is_cubemap();
}

Mipmap_impl::Mipmap_impl(
    std::vector<mi::base::Handle<mi::neuraylib::ICanvas> >& canvases,
    bool is_cubemap,
    mi::Float32 legacy_gamma)
{
    ASSERT( M_IMAGE, !canvases.empty());
    ASSERT( M_IMAGE, canvases[0]);

    const mi::Uint32 base_level_width  = canvases[0]->get_resolution_x();
    const mi::Uint32 base_level_height = canvases[0]->get_resolution_y();

    m_nr_of_levels = 1 + mi::math::log2_int( std::min( base_level_width, base_level_height));
    m_nr_of_provided_levels = static_cast<mi::Uint32>( canvases.size());
    if( m_nr_of_provided_levels > m_nr_of_levels)
        m_nr_of_provided_levels = m_nr_of_levels;
    m_last_created_level = m_nr_of_provided_levels-1;

    m_levels.resize( m_nr_of_levels);

    for( mi::Uint32 i = 0; i < m_nr_of_provided_levels; ++i) {
        ASSERT( M_IMAGE, canvases[i]);
        m_levels[i] = make_handle_dup( canvases[i].get());
    }

    m_is_cubemap = is_cubemap;
    m_legacy_gamma = legacy_gamma;
}

mi::Uint32 Mipmap_impl::get_nlevels() const
{
    return m_nr_of_levels;
}

const mi::neuraylib::ICanvas* Mipmap_impl::get_level( mi::Uint32 level) const
{
    if( level >= m_nr_of_levels)
        return nullptr;

    // Level 0 is guaranteed to exist, no locking needed.
    if( level == 0) {
        m_levels[0]->retain();
        return m_levels[0].get();
    }

    SYSTEM::Access_module<Image_module> image_module(false);
    mi::base::Lock::Block block( &m_lock);

    // Generated miplevels use the gamma-only filtering algorithm.
    mi::base::Handle<const mi::neuraylib::IColor_space> color_space(
        m_levels[m_last_created_level]->get_color_space());
    mi::Float32 gamma = image_module->project_to_gamma( color_space.get());

    // Create miplevels if needed.
    for( mi::Uint32 i = m_last_created_level+1; i <= level; ++i) {

        m_levels[i] = mi::base::make_handle(
            image_module->create_miplevel( m_levels[i-1].get(), gamma));

        m_last_created_level = i;
    }

    ASSERT( M_IMAGE, m_last_created_level >= level);
    ASSERT( M_IMAGE, m_levels[level]);
    m_levels[level]->retain();
    return m_levels[level].get();
}

mi::neuraylib::ICanvas* Mipmap_impl::get_level( mi::Uint32 level) //-V659 PVS
{
    if( level >= m_nr_of_levels)
        return nullptr;

    // Level 0 is guaranteed to exist, but we might need to destroy higher levels, therefore
    // no shortcut without locking as in the const case.

    SYSTEM::Access_module<Image_module> image_module(false);
    mi::base::Lock::Block block( &m_lock);

    // Generated miplevels use the gamma-only filtering algorithm.
    mi::base::Handle<const mi::neuraylib::IColor_space> color_space(
        m_levels[m_last_created_level]->get_color_space());
    mi::Float32 gamma = image_module->project_to_gamma( color_space.get());

    // Create miplevels if needed.
    for( mi::Uint32 i = m_last_created_level+1; i <= level; ++i) {

        m_levels[i] = mi::base::make_handle(
            image_module->create_miplevel( m_levels[i - 1].get(), gamma));

        m_last_created_level = i;
    }
    ASSERT( M_IMAGE, m_last_created_level >= level);

    // Destroy higher levels if needed.
    const mi::Uint32 first_level_to_destroy = std::max( level+1, m_nr_of_provided_levels);
    for( mi::Uint32 i = first_level_to_destroy; i <= m_last_created_level; ++i)
        m_levels[i] = nullptr;
    m_last_created_level = first_level_to_destroy - 1;

    ASSERT( M_IMAGE, m_last_created_level >= level);
    ASSERT( M_IMAGE, m_levels[level]);
    m_levels[level]->retain();
    return m_levels[level].get();
}

mi::Size Mipmap_impl::get_size() const
{
    mi::Size size = sizeof( *this);

    mi::base::Lock::Block block( &m_lock);

    size += m_nr_of_levels * sizeof( mi::neuraylib::ICanvas*);   // m_levels

    for( mi::Uint32 i = 0; i <= m_last_created_level; ++i) {     // m_level[i]
        mi::base::Handle<ICanvas> canvas_internal( m_levels[i]->get_interface<ICanvas>());
        if( canvas_internal)                                     // exact memory usage
            size += canvas_internal->get_size();
        else  {                                                  // approximate memory usage
            const mi::Size width  = m_levels[i]->get_resolution_x();
            const mi::Size height = m_levels[i]->get_resolution_y();
            const Pixel_type pixel_type
                = convert_pixel_type_string_to_enum( m_levels[i]->get_type());
            size += width * height * get_bytes_per_pixel( pixel_type);
        }
    }

    return size;
}

} // namespace IMAGE

} // namespace MI
