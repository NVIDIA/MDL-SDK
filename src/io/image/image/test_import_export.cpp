/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/image/image"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>

#include "i_image.h"

#include <mi/base/handle.h>
#include <mi/math.h>
#include <mi/neuraylib/ibuffer.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/iimage_plugin.h>
#include <mi/neuraylib/imap.h>
#include <mi/neuraylib/inumber.h>
#include <mi/neuraylib/itile.h>
#include <mi/neuraylib/istring.h>

#include <base/system/main/access_module.h>
#include <base/hal/disk/disk_file_reader_writer_impl.h>
#include <base/hal/disk/disk_memory_reader_writer_impl.h>
#include <base/lib/mem/mem.h>
#include <base/lib/log/i_log_module.h>
#include <base/lib/plug/i_plug.h>
#include <base/data/idata/i_idata_factory.h>
#include <base/data/serial/i_serial_buffer_serializer.h>

#include "test_shared.h"
#include <prod/lib/neuray/test_shared.h>

namespace fs = std::filesystem;

const std::string DIR_PREFIX = "output_test_import_export";
const bool g_approve_failed = false;

using namespace MI;

class Mdl_container_callback : public mi::base::Interface_implement<IMAGE::IMdl_container_callback>
{
public:
    /// Sets the expected filenames and the reader to return
    void set_reader(
        const char* container_filename, const char* member_filename, mi::neuraylib::IReader* reader)
    {
        m_container_filename = container_filename;
        m_member_filename = member_filename;
        m_reader = make_handle_dup( reader);
    }

    mi::neuraylib::IReader* get_reader(
        const char* container_filename, const char* member_filename) final
    {
        MI_CHECK_EQUAL_CSTR( m_container_filename.c_str(), container_filename);
        MI_CHECK_EQUAL_CSTR( m_member_filename.c_str(), member_filename);
        MI_CHECK( m_reader);
        m_reader->rewind();
        m_reader->retain();
        return m_reader.get();
    }

private:
    std::string m_container_filename;
    std::string m_member_filename;
    mi::base::Handle<mi::neuraylib::IReader> m_reader;
};

SYSTEM::Access_module<IMAGE::Image_module> g_image_module;
mi::base::Handle<Mdl_container_callback> g_mdl_container_callback;
mi::base::Handle<mi::IMap> g_export_options;

mi::neuraylib::ICanvas* serialize_deserialize( mi::neuraylib::ICanvas* canvas)
{
    SERIAL::Buffer_serializer serializer;
    g_image_module->serialize_canvas( &serializer, canvas);
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    return g_image_module->deserialize_canvas( &deserializer);
}

void test_color_space_import_export_overview( PLUG::Plug_module* plug_module)
{
    struct Exporter {
        Exporter( mi::neuraylib::IImage_plugin* image_plugin, const char* file_extension)
          : plugin( image_plugin),
            extension( file_extension),
            column_width( std::strlen( image_plugin->get_name()))
        {
        }

        mi::neuraylib::IImage_plugin* plugin;
        const char* extension;
        std::size_t column_width;
    };

    // Enumerate all image plugins that support export.
    std::vector<Exporter> exporters;
    for( std::size_t i = 0; i < plug_module->get_plugin_count(); ++i) {
        mi::base::Handle<mi::base::IPlugin_descriptor> descriptor( plug_module->get_plugin( i));
        MI_CHECK( descriptor);

        mi::base::Plugin* plugin = descriptor->get_plugin();
        if( std::strcmp( plugin->get_type(), MI_NEURAY_IMAGE_PLUGIN_TYPE) != 0)
            continue;

        auto* image_plugin = static_cast<mi::neuraylib::IImage_plugin*>( plugin);
        if( image_plugin->get_supported_type( 0) == nullptr)
            continue;

        const char* extension = image_plugin->get_file_extension( 0);
        MI_CHECK( extension);
        if( extension)
            exporters.emplace_back( image_plugin, extension);
    }
    MI_CHECK( !exporters.empty());

    const char* color_spaces[] = {
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP0,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_P3D65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC2020,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_ADOBERGB,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G24_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_AP1,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_P3D65,
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_ADOBERGB
    };

    mi::Size n_color_spaces = std::size( color_spaces);
    mi::Size n_exporters = exporters.size();
    std::vector<std::vector<bool>> results(
        n_color_spaces, std::vector<bool>( n_exporters));

    for( mi::Size i = 0; i < n_color_spaces; ++i) {

        const char* origin_identifier = color_spaces[i];
        mi::base::Handle<mi::neuraylib::IColor_space> original_cs(
            g_image_module->create_color_space( origin_identifier));
        MI_CHECK( original_cs);

        mi::base::Handle<mi::neuraylib::ICanvas> canvas( g_image_module->create_canvas(
            IMAGE::PT_COLOR, 64, 64, 1, false, original_cs.get()));
        MI_CHECK( canvas);

        for( mi::Size j = 0; j < n_exporters; ++j) {

            const Exporter& exporter = exporters[j];

            std::ostringstream filename;
            filename << DIR_PREFIX << "/color_space_" << i << '.' << exporter.extension;
            std::string output_path = filename.str();
            bool exported = g_image_module->export_canvas(
                canvas.get(), output_path.c_str(), /*export_options*/ nullptr);
            MI_CHECK( exported);

            mi::Sint32 error = 0;
            mi::base::Handle<mi::neuraylib::ICanvas> imported( g_image_module->create_canvas(
                IMAGE::File_based(), output_path, /*selector*/ nullptr, 0, &error));
            MI_CHECK_EQUAL( error, 0);
            MI_CHECK( imported);

            mi::base::Handle<const mi::neuraylib::IColor_space> retrieved_cs(
                imported->get_color_space());
            MI_CHECK( retrieved_cs);

            bool values_equal
                = g_image_module->compare_color_spaces( original_cs.get(), retrieved_cs.get()) == 0;
            const char* retrieved_origin = retrieved_cs->get_origin_identifier();
            bool origins_equal = retrieved_origin
                && std::strcmp( origin_identifier, retrieved_origin) == 0;
            MI_CHECK_EQUAL( values_equal, origins_equal);
            results[i][j] = values_equal;
        }
    }

    // Print results as table.
    std::size_t color_space_width = 0;
    for( const char* origin_identifier: color_spaces)
        color_space_width = std::max( color_space_width, std::strlen( origin_identifier));

    LOG::mod_log->info(
        M_IMAGE, LOG::Mod_log::C_IO, "\nColor-space import/export round trip:");

    std::ostringstream line;
    line << std::left << std::setw( 3 + color_space_width + 2) << "";
    for( const Exporter& exporter: exporters)
        line << std::setw( exporter.column_width + 2) << exporter.plugin->get_name();
    LOG::mod_log->info( M_IMAGE, LOG::Mod_log::C_IO, "%s", line.str().c_str());

    for( mi::Size i = 0; i < n_color_spaces; ++i) {
        line.str( "");
        line.clear();
        line << std::right << std::setw( 2) << i << ' '
             << std::left << std::setw( color_space_width + 2) << color_spaces[i];
        for( mi::Size j = 0; j < n_exporters; ++j)
            line << std::setw( exporters[j].column_width + 2) << (results[i][j] ? "==" : "!=");
        LOG::mod_log->info( M_IMAGE, LOG::Mod_log::C_IO, "%s", line.str().c_str());
    }
}

void test_import( const char* file, const char* export_format = nullptr)
{
    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    if( !export_format)
        export_format = "png";
    const char*  reference_format = export_format;

    {
        std::cout << "\nTesting lazy file-based import of " << file << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, /*selector*/ nullptr));
        MI_CHECK( canvas);

        canvas = serialize_deserialize( canvas.get());
        MI_CHECK( canvas);

        std::string output_path = DIR_PREFIX + "/export1_of_" + file + "." + export_format;

        bool result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), g_export_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "." + reference_format;
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);
    }
    {
        std::cout << "\nTesting non-lazy reader-based import of " << file << std::endl;

        DISK::File_reader_impl reader;
        bool result = reader.open( input_path.c_str());
        MI_CHECK( result);

        mi::base::Handle<mi::neuraylib::ICanvas> canvas( g_image_module->create_canvas(
            IMAGE::Container_based(), &reader, "dummy container", input_path,
            /*selector*/ nullptr));
        MI_CHECK( canvas);

        canvas = serialize_deserialize( canvas.get());
        MI_CHECK( canvas);

        std::string output_path = DIR_PREFIX + "/export2_of_" + file + "." + export_format;

        result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), g_export_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "." + reference_format;
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);
    }
    {
        std::cout << "\nTesting lazy reader-based import of " << file << std::endl;

        DISK::File_reader_impl reader;
        bool result = reader.open( input_path.c_str());
        MI_CHECK( result);

        g_mdl_container_callback->set_reader( "dummy container", input_path.c_str(), &reader);
        g_image_module->set_mdl_container_callback( g_mdl_container_callback.get());

        mi::base::Handle<mi::neuraylib::ICanvas> canvas( g_image_module->create_canvas(
            IMAGE::Container_based(), &reader, "dummy container", input_path,
            /*selector*/ nullptr));
        MI_CHECK( canvas);

        canvas = serialize_deserialize( canvas.get());
        MI_CHECK( canvas);

        std::string output_path = DIR_PREFIX + "/export3_of_" + file + "." + export_format;

        result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), g_export_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "." + reference_format;
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);

        g_image_module->set_mdl_container_callback( nullptr);
        g_mdl_container_callback->set_reader( "", "", nullptr);
    }
}

void test_export(
    const char* file, const char* export_format, const char* reference_format = nullptr)
{
    std::cout << "\nTesting export of " << file << " to " << export_format << std::endl;

    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        g_image_module->create_canvas( IMAGE::File_based(), input_path, /*selector*/ nullptr));
    MI_CHECK( canvas);

    canvas = serialize_deserialize( canvas.get());
    MI_CHECK( canvas);

    std::string output_path = DIR_PREFIX + "/export_of_" + file + "." + export_format;

    bool result = g_image_module->export_canvas(
        canvas.get(), output_path.c_str(), g_export_options.get());
    MI_CHECK( result);

    if( !reference_format) {

        std::string reference_path
            = root_path + "reference/export_of_" + file + "." + export_format;
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);

    } else {

        // re-import and export in reference format, for formats that idiff cannot handle (CT)

        canvas = g_image_module->create_canvas(
            IMAGE::File_based(), output_path, /*selector*/ nullptr);
        MI_CHECK( canvas);

        std::string png_path
            = DIR_PREFIX + "/export_of_export_of_" + file + "." + export_format + ".png";

        result = g_image_module->export_canvas(
            canvas.get(), png_path.c_str(), g_export_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_export_of_" + file + "." + export_format + ".png";
        MI_CHECK_IMG_DIFF( png_path, reference_path, /*strict*/ true, g_approve_failed);
    }
}

void test_selector( const char* file, const char* selector)
{
    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    const char* safe_selector = selector ? selector : "null";

    {
        std::cout << "\nTesting selector \"" << safe_selector << "\" for " << file << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, selector));
        MI_CHECK( canvas);
        MI_CHECK_NOT_EQUAL( canvas->get_resolution_x(), 1);

        std::string output_path = DIR_PREFIX + "/export_of_" + file + "_" + safe_selector + ".png";

        bool result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), g_export_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "_" + safe_selector + ".png";
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);
    }
}

void test_selector_fail( const char* file, const char* selector)
{
    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    {
        std::cout << "\nTesting selector \"" << selector << "\" for " << file
                  << " (failure expected)" << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, selector));
        MI_CHECK( canvas);
        MI_CHECK_EQUAL( canvas->get_resolution_x(), 1);
    }
}

void test_exr_data_type()
{
    const char* file = "test_simple.exr";

    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    IDATA::Factory factory( nullptr);
    mi::base::Handle exr_data_type( factory.create<mi::IString>());
    exr_data_type->set_c_str( "Float16");

    mi::base::Handle local_options( factory.clone<mi::IMap>( g_export_options.get()));
    local_options->insert( "exr:data_type", exr_data_type.get());

    {
        std::cout << "\nTesting exr:data_type" << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, /*selector*/ nullptr));
        MI_CHECK( canvas);
        MI_CHECK_NOT_EQUAL( canvas->get_resolution_x(), 1);

        // Set red channel of lower left pixel to a value that cannot be represent in Float16
        // (65504 is the largest value that can be represented).
        mi::base::Handle<mi::neuraylib::ITile> tile( canvas->get_tile( 0));
        float* data = static_cast<float*>( tile->get_data());
        data[0] = 65505.0f;

        std::string output_path = DIR_PREFIX + "/export_of_" + file + "_exr_data_type.exr";

        bool result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), local_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "_exr_data_type.exr";
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);
    }
}

void test_exr_create_multipart_for_alpha()
{
    const char* file = "test_simple_alpha.exr";

    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    IDATA::Factory factory( nullptr);
    mi::base::Handle exr_create_multipart_for_alpha( factory.create<mi::IBoolean>());
    exr_create_multipart_for_alpha->set_value( true);

    mi::base::Handle local_options( factory.clone<mi::IMap>( g_export_options.get()));
    local_options->insert( "exr:create_multipart_for_alpha", exr_create_multipart_for_alpha.get());

    {
        std::cout << "\nTesting exr:create_multipart_for_alpha" << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, /*selector*/ nullptr));
        MI_CHECK( canvas);
        MI_CHECK_NOT_EQUAL( canvas->get_resolution_x(), 1);

        std::string output_path
            = DIR_PREFIX + "/export_of_" + file + "_exr_create_multipart_for_alpha.exr";

        bool result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), local_options.get());
        MI_CHECK( result);

        std::string reference_path
            = root_path + "reference/export_of_" + file + "_exr_create_multipart_for_alpha.exr";
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);

        // no selector defaults to first subimage
        mi::base::Handle<mi::neuraylib::ICanvas> reimport(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, /*selector*/ nullptr));
        MI_CHECK( reimport);
        MI_CHECK_NOT_EQUAL( reimport->get_resolution_x(), 1);

        mi::base::Handle<mi::neuraylib::ICanvas> subimage00(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, "rgb"));
        MI_CHECK( subimage00);
        MI_CHECK_NOT_EQUAL( subimage00->get_resolution_x(), 1);

        mi::base::Handle<mi::neuraylib::ICanvas> subimage01(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, "alpha"));
        MI_CHECK( subimage01);
        MI_CHECK_NOT_EQUAL( subimage01->get_resolution_x(), 1);
    }
}

void test_exr_data_type_and_create_multipart_for_alpha()
{
    const char* file = "test_simple_alpha.exr";

    std::string root_path  = TEST::mi_src_path( "io/image/image/tests/");
    std::string input_path = root_path + file;

    IDATA::Factory factory( nullptr);
    mi::base::Handle exr_data_type( factory.create<mi::IString>());
    exr_data_type->set_c_str( "Float16");
    mi::base::Handle exr_create_multipart_for_alpha( factory.create<mi::IBoolean>());
    exr_create_multipart_for_alpha->set_value( true);

    mi::base::Handle local_options( factory.clone<mi::IMap>( g_export_options.get()));
    local_options->insert( "exr:data_type", exr_data_type.get());
    local_options->insert( "exr:create_multipart_for_alpha", exr_create_multipart_for_alpha.get());

    {
        std::cout << "\nTesting exr:data_type and exr:create_multipart_for_alpha" << std::endl;

        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            g_image_module->create_canvas( IMAGE::File_based(), input_path, /*selector*/ nullptr));
        MI_CHECK( canvas);
        MI_CHECK_NOT_EQUAL( canvas->get_resolution_x(), 1);

        // Set red channel of lower left pixel to a value that cannot be represent in Float16
        // (65504 is the largest value that can be represented).
        mi::base::Handle<mi::neuraylib::ITile> tile( canvas->get_tile( 0));
        float* data = static_cast<float*>( tile->get_data());
        data[0] = 65505.0f;

        std::string output_path = DIR_PREFIX + "/export_of_" + file
            + "_exr_data_type_and_create_multipart_for_alpha.exr";

        bool result = g_image_module->export_canvas(
            canvas.get(), output_path.c_str(), local_options.get());
        MI_CHECK( result);

        std::string reference_path = root_path + "reference/export_of_" + file
            + "_exr_data_type_and_create_multipart_for_alpha.exr";
        MI_CHECK_IMG_DIFF( output_path, reference_path, /*strict*/ true, g_approve_failed);

        // no selector defaults to first subimage
        mi::base::Handle<mi::neuraylib::ICanvas> reimport(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, /*selector*/ nullptr));
        MI_CHECK( reimport);
        MI_CHECK_NOT_EQUAL( reimport->get_resolution_x(), 1);

        mi::base::Handle<mi::neuraylib::ICanvas> subimage00(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, "rgb"));
        MI_CHECK( subimage00);
        MI_CHECK_NOT_EQUAL( subimage00->get_resolution_x(), 1);

        mi::base::Handle<mi::neuraylib::ICanvas> subimage01(
            g_image_module->create_canvas( IMAGE::File_based(), output_path, "alpha"));
        MI_CHECK( subimage01);
        MI_CHECK_NOT_EQUAL( subimage01->get_resolution_x(), 1);
    }
}

MI_TEST_AUTO_FUNCTION( test_import_export )
{
    fs::remove_all( fs::u8path( DIR_PREFIX));
    fs::create_directory( fs::u8path( DIR_PREFIX));

    SYSTEM::Access_module<MEM::Mem_module> mem_module( false);
    SYSTEM::Access_module<LOG::Log_module> log_module( false);

    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    std::string plugin_path;

    MI_CHECK( plug_module->load_library( plugin_path_dds));
    MI_CHECK( plug_module->load_library( plugin_path_openimageio));

    g_image_module.set();

    test_color_space_import_export_overview( plug_module.get());

    g_mdl_container_callback = new Mdl_container_callback();

    IDATA::Factory factory( nullptr);
    mi::base::Handle force_default_color_space( factory.create<mi::IBoolean>());
    force_default_color_space->set_value( true);

    g_export_options = factory.create<mi::IMap>( nullptr, "Map<Interface>");
    g_export_options->insert( "force_default_color_space", force_default_color_space.get());

    test_import( "test_simple.bmp");
    test_import( "test_simple.dds");
    test_import( "test_simple.exr");
    test_import( "test_simple.gif");
    test_import( "test_simple.hdr");
    test_import( "test_simple.j2k");
    test_import( "test_simple.jp2");
    test_import( "test_simple.jpg");
    test_import( "test_simple.png");
    test_import( "test_simple.pnm");
    test_import( "test_simple.psd");
    test_import( "test_simple.tga");
    test_import( "test_simple_jpeg.tif");
    test_import( "test_simple_lzw.tif");
    test_import( "test_simple_none.tif");
    test_import( "test_simple_packbits.tif");
    test_import( "test_simple_zip.tif");
    test_import( "test_simple.webp");

    test_import( "test_simple_alpha.bmp");
    test_import( "test_simple_alpha.dds");
    test_import( "test_simple_alpha.exr");
    test_import( "test_simple_alpha.png");
    // Unexplained differences on linux-aarch64 (debug/release) and macosx-aarch64 (debug):
    // Max error = 0.990051 @ (200, 0, R) values are 0, 0.72562754, 0.72562754, 0.9950103 (export)
    // vs 0.9900511, 0.72562754, 0.72562754, 0.9950103 (reference).
    // test_import( "test_simple_alpha.psd");
    test_import( "test_simple_alpha.tga");
    test_import( "test_simple_alpha_lzw.tif");
    test_import( "test_simple_alpha_none.tif");
    test_import( "test_simple_alpha_packbits.tif");
    // Different handling of alpha in WEBP in OIIO [3.0.7.0, 3.1.10.0).
    test_import( "test_simple_alpha.webp");
    test_import( "test_simple_alpha_zip.tif");

    test_export( "test_simple.png", "bmp");
    test_export( "test_simple.png", "dds");
    test_export( "test_simple.png", "exr");
    test_export( "test_simple.png", "j2k"); // not lossless
    test_export( "test_simple.png", "jp2"); // not lossless
    test_export( "test_simple.png", "jpg"); // not lossless
    test_export( "test_simple.png", "png");
    test_export( "test_simple.png", "pnm");
    test_export( "test_simple.png", "tga");
    test_export( "test_simple.png", "tif");
    test_export( "test_simple.png", "webp"); // not lossless

    test_export( "test_simple_alpha.png", "bmp");
    test_export( "test_simple_alpha.png", "dds");
    test_export( "test_simple_alpha.png", "exr");
    test_export( "test_simple_alpha.png", "png");
    test_export( "test_simple_alpha.png", "tga");
    test_export( "test_simple_alpha.png", "tif");
    test_export( "test_simple_alpha.png", "webp"); // not lossless


    // Test export with default gamma enabled and exported pixel type gamma (2.2 for Rgb_16 in
    // output file) different from canvas gamma (1.0 for Rgb_fp in input file).
    test_export( "test_gamma.exr", "png");

    // Test an EXR image with luminance-chroma channels with different sampling rates.
    test_import( "test_exr_luminance_chroma.exr");
    test_import( "test_exr_luminance_chroma_alpha.exr");


    // Test images with a gray and alpha channel.
    test_import( "test_gray_alpha_bpc_2.png");


    // Test that a patched OIIO/libjpeg can still read progressive JPEGs correctly. Export as TIF
    // to avoid the expensive PNG compression for this large texture.
    test_import( "test_jpg_progressive.jpg", "tif");

    // Test that JPEGs with corrupt IPTC data can still be imported.
    test_import( "test_jpg_iptc_corrupt.jpg", "tif");


    // Test pixel type Uint16 (not one of our pixel types, mapped to Float32).
    test_import( "test_pt_uint16.png", "tif");


    // Test pixel type Sint32.
    test_import( "test_pt_sint32.tif", "tif");

    // Test various pixel types for DDS. Note the compression artifacts in the compressed formats.
    test_import( "test_dds_a16b16g16r16f.dds", "tif");
    test_import( "test_dds_a32b32g32r32f.dds", "tif");
    test_import( "test_dds_a8b8g8r8.dds", "tif");
    test_import( "test_dds_a8r8g8b8.dds", "tif");
    test_import( "test_dds_dxt1.dds", "tif");
    test_import( "test_dds_dxt3.dds", "tif");
    test_import( "test_dds_dxt5.dds", "tif");
    test_import( "test_dds_dxt1_alpha.dds", "tif");
    // Alpha values == 0 cause problems when associating/deassociating
    // test_import( "test_dds_dxt3_alpha.dds", "tif");
    // test_import( "test_dds_dxt5_alpha.dds", "tif");
    test_import( "test_dds_r32f.dds", "tif");
    test_import( "test_dds_r8g8b8.dds", "tif");
    test_import( "test_dds_x8b8g8r8.dds", "tif");
    test_import( "test_dds_x8r8g8b8.dds", "tif");

    test_import( "test_dds_l8.dds", "tif");

    // Similar as before, but with a different test image (intensity 0x80 instead of 0xff) for
    // testing gamma handling.
    test_import( "test_dds_gamma_dxt1.dds", "tif");
    test_import( "test_dds_gamma_dxt3.dds", "tif");
    test_import( "test_dds_gamma_dxt5.dds", "tif");

    // Test RGBA selectors for pixel type "Color" (with alpha).
    test_selector( "test_pt_color.tif", "R");
    test_selector( "test_pt_color.tif", "G");
    test_selector( "test_pt_color.tif", "B");
    test_selector( "test_pt_color.tif", "A");

    // Test RGBA selectors for pixel type "Rgb_fp" (without alpha).
    test_selector( "test_pt_rgb_fp.tif", "R");
    test_selector( "test_pt_rgb_fp.tif", "G");
    test_selector( "test_pt_rgb_fp.tif", "B");
    test_selector_fail( "test_pt_rgb_fp.tif", "A");

    // Test R selector on other RGB(A) pixel types.
    test_selector( "test_pt_rgba_16.tif", "R"); // with alpha, via "Color"
    test_selector( "test_pt_rgb_16.tif", "R");  // without alpha, via "Rgb_fp"
    test_selector( "test_pt_rgba.tif", "R");
    test_selector( "test_pt_rgb.tif", "R");

    // Test R selector on non-RGB(A) pixel types.
    test_selector_fail( "test_pt_float32.tif", "R");
    test_selector_fail( "test_pt_sint32.tif", "R");

    // Test non-RGBA selectors.
    test_selector_fail( "test_pt_color.tif", "r");
    test_selector_fail( "test_pt_color.tif", "X");
    test_selector_fail( "test_pt_color.tif", "diffuse");

    // EXR texture with "left" and "right" layers.
    test_selector( "test_simple_left_right.exr", "left");
    test_selector( "test_simple_left_right.exr", "right");
    test_selector( "test_simple_left_right.exr", "left.B");

    // EXR texture with "diffuse.left" and "diffuse.right" layers.
    test_selector( "test_simple_diffuse_left_right.exr", "diffuse.left");
    test_selector( "test_simple_diffuse_left_right.exr", "diffuse.right");
    test_selector( "test_simple_diffuse_left_right.exr", "diffuse.left.B");
    // "diffuse" it not a "most specific" layer name
    test_selector_fail( "test_simple_diffuse_left_right.exr", "diffuse");

    // EXR texture with "left" and "right" layers (interleaved on creation, sorted during
    // export/import).
    test_selector( "test_simple_left_right_BGR_interleaved.exr", "left");
    test_selector( "test_simple_left_right_BGR_interleaved.exr", "right");
    test_selector( "test_simple_left_right_BGR_interleaved.exr", "left.B");

    // EXR multiview texture with "left" and "right" views.
    test_selector( "test_simple_multiview.exr", nullptr);
    test_selector( "test_simple_multiview.exr", "right");
    test_selector( "test_simple_multiview.exr", "B");
    test_selector( "test_simple_multiview.exr", "right.B");
    // "left" is a view name, but not a layer name
    test_selector_fail( "test_simple_multiview.exr", "left");
    test_selector_fail( "test_simple_multiview.exr", "left.B");

    // EXR multipart texture with "left" and "right" parts, unique channel names.
    test_selector( "test_simple_multipart_unique.exr", "left.left");
    test_selector( "test_simple_multipart_unique.exr", "right.right");
    test_selector( "test_simple_multipart_unique.exr", "left.left.B");

    // EXR multipart texture with "left" and "right" parts, non-unique channel names.
    test_selector( "test_simple_multipart_non_unique.exr", "left");
    test_selector( "test_simple_multipart_non_unique.exr", "right");
    test_selector( "test_simple_multipart_non_unique.exr", "left.B");

    // EXR export options exr:data_type and/or exr:create_multipart_for_alpha.
    test_exr_data_type();
    test_exr_create_multipart_for_alpha();
    test_exr_data_type_and_create_multipart_for_alpha();

    g_mdl_container_callback = nullptr;

    g_image_module.reset();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

