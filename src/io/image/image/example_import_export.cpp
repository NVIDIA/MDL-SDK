/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"


#include <cassert>
#include <chrono>
#include <iostream>
#include <string>

#include <mi/base/handle.h>
#include <mi/math/color.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/imap.h>
#include <mi/neuraylib/inumber.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/itile.h>

#include <base/data/idata/i_idata_factory.h>
#include <base/system/main/access_module.h>
#include <base/lib/mem/mem.h>
#include <base/lib/log/i_log_module.h>
#include <base/lib/plug/i_plug.h>

#include <io/image/image/i_image.h>
#include <io/image/image/i_image_mipmap.h>

using namespace MI;

void usage()
{
    std::cout << R"(
Usage: ./example_import_export [... options ...] <inputfile> [<outputfile>]

  Imports the given image file and displays some characteristics.
  If <outputfile> is given, the image is exported in that format.
  Options are applied in the order below.

  -s <selector>     Applies the given selector during import

  -t <pixel_type>                 Converts the mipmap to the given pixel type.
  --force_color_space <value>     Sets the color space without changing any pixel data.
  --convert_color_space <value>   Converts the pixel data to the given color space.

  -r <float>        Set red channel to fixed value
  -g <float>        Set green channel to fixed value
  -b <float>        Set blue channel to fixed value
  -a <float>        Set alpha channel to fixed value

                    The last four options are useful in combination with "-s", e.g., use
                    "-s R -t Rgb_fp -g 0.0 -b 0.0" to extract the red channel, and to re-add and
                    clear the green and blue channel, whereas a simple "-s R" creates a
                    single-channel texture from the red channel.

  --full_mipmap     Apply modifications to all mipmap levels instead of just the first one.

  --no_force_default_color_space   Disables the force_default_color_space export option.
  -q <quality>                     Quality level to be used for JPG export.
  -d <data_type>                   Data type for EXR export, possible values: "Float32" (default)
                                   or "Float16".
  -m                               Create multipart image for pixel types with alpha channel for
                                   EXR export.
)";
}

int main( int argc, char* argv[])
{
    if( argc < 1+1) {
        std::cout << "Error: Too few arguments" << std::endl;
        usage();
        return EXIT_FAILURE;
    }

    // Parse command-line.

    int index                                  = 1; // index of next argument/inputfile
    const char* selector                       = nullptr;
    const char* pixel_type                     = nullptr;
    const char* force_color_space              = nullptr;
    const char* convert_color_space            = nullptr;
    mi::Float32 red                            = -1.0f;
    mi::Float32 green                          = -1.0f;
    mi::Float32 blue                           = -1.0f;
    mi::Float32 alpha                          = -1.0f;
    bool full_mipmap                           = false;
    bool force_default_color_space             = true;
    mi::Uint32  jpg_quality                    = 100;
    const char* exr_data_type                  = "Float32";
    bool        exr_create_multipart_for_alpha = false;

    try {

        while( true) {

            if( strcmp( argv[index], "-s") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -s" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                selector = argv[index+1];
                index += 2;

            } else if( strcmp( argv[index], "-t") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -t" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                pixel_type = argv[index+1];
                index += 2;

            } else if( strcmp( argv[index], "--force_color_space") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to --force_color_space" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                force_color_space = argv[index+1];
                index += 2;

            } else if( strcmp( argv[index], "--convert_color_space") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to --convert_color_space" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                convert_color_space = argv[index+1];
                index += 2;

            } else if( strcmp( argv[index], "-r") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -r" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                red = std::stof( argv[index+1]);
                index += 2;

            } else if( strcmp( argv[index], "-g") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -g" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                green = std::stof( argv[index+1]);
                index += 2;

            } else if( strcmp( argv[index], "-b") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -b" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                blue = std::stof( argv[index+1]);
                index += 2;

            } else if( strcmp( argv[index], "-a") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -a" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                alpha = std::stof( argv[index+1]);
                index += 2;

            } else if( strcmp( argv[index], "--full_mipmap") == 0) {
                full_mipmap = true;
                index += 1;

            } else if( strcmp( argv[index], "--no_force_default_color_space") == 0) {
                force_default_color_space = false;
                index += 1;

            } else if( strcmp( argv[index], "-q") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -q" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                jpg_quality = atoi( argv[index+1]);
                index += 2;

            } else if( strcmp( argv[index], "-d") == 0) {
                if( argc < index+3) {
                    std::cout << "Error: Missing argument to -d" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                if(    strcmp( argv[index+1], "Float16") != 0
                    && strcmp( argv[index+1], "Float32") != 0) {
                    std::cout << "Error: Invalid argument to -d" << std::endl;
                    usage();
                    return EXIT_FAILURE;
                }
                exr_data_type = argv[index+1];
                index += 2;

            } else if( strcmp( argv[index], "-m") == 0) {
                exr_create_multipart_for_alpha = true;
                index += 1;

            } else
                break;
        }

    } catch( const std::exception& e) {
        std::cout << "Error: " << e.what() << std::endl;
        usage();
        return EXIT_FAILURE;
    }

    if( argc > index+3) {
        std::cout << "Error: Too many arguments" << std::endl;
        usage();
        return EXIT_FAILURE;
    }

    const char* input_file  = argv[index];
    const char* output_file = argc > index+1 ? argv[index+1] : nullptr;

    if( force_color_space && convert_color_space) {
        std::cout << "Error: --force_color_space and --convert_color_space are mutually exclusive"
                  << std::endl;
        usage();
        return EXIT_FAILURE;
    }

    // Setup
    SYSTEM::Access_module<MEM::Mem_module> mem_module( false);
    SYSTEM::Access_module<LOG::Log_module> log_module( false);

    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    plug_module->load_library( "dds" MI_BASE_DLL_FILE_EXT);
    plug_module->load_library( "nv_openimageio" MI_BASE_DLL_FILE_EXT);

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    mi::base::Handle<mi::neuraylib::IColor_space> intended_color_space;
    if( force_color_space) {
        intended_color_space = image_module->create_color_space( force_color_space);
        if( !intended_color_space) {
            std::cout << "Error: unsupported argument for \"--force_color_space\": "
                      << force_color_space << std::endl;
            return EXIT_FAILURE;
        }
    }
    if( convert_color_space) {
        intended_color_space = image_module->create_color_space( convert_color_space);
        if( !intended_color_space) {
            std::cout << "Error: unsupported argument for \"--convert_color_space\": "
                      << convert_color_space << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Import
    std::chrono::system_clock::time_point start1 = std::chrono::system_clock::now();
    mi::base::Handle<IMAGE::IMipmap> mipmap(
        image_module->create_mipmap( IMAGE::File_based(), input_file, selector));

    if( image_module->is_dummy_mipmap( mipmap.get())) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO, "Failed to import \"%s\".", input_file);
        return EXIT_FAILURE;
    }

    std::chrono::system_clock::time_point stop1 = std::chrono::system_clock::now();
    double dur1 = std::chrono::duration<double>( stop1-start1).count();

    LOG::mod_log->info(
        M_IMAGE, LOG::Mod_log::C_IO, "Import time (meta data only if possible): %lf seconds", dur1);

    std::chrono::system_clock::time_point start2 = std::chrono::system_clock::now();

    // Request all tiles of first miplevel such that equal input and output file do not destroy the
    // image due to lazy loading. Higher miplevels present in the file still get lost.
    mi::base::Handle<const mi::neuraylib::ICanvas> canvas0( mipmap->get_level( 0));
    mi::Uint32 nr_of_layers = canvas0->get_layers_size();
    for( mi::Uint32 z = 0; z < nr_of_layers; ++z)
        mi::base::Handle<const mi::neuraylib::ITile> tile( canvas0->get_tile( z));

    std::chrono::system_clock::time_point stop2 = std::chrono::system_clock::now();
    double dur2 = std::chrono::duration<double>( stop2-start2).count();

    LOG::mod_log->info( M_IMAGE, LOG::Mod_log::C_IO,
        "Import time (pixel data if not yet loaded): %lf seconds", dur2);

    if( !output_file)
        return EXIT_SUCCESS;

    // Image manipulation
    bool manipulated = false;
    std::chrono::system_clock::time_point start3 = std::chrono::system_clock::now();

    // Perform pixel type conversion
    if( pixel_type) {
        IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
        if( pixel_type_enum == IMAGE::PT_UNDEF) {
           usage();
           return EXIT_FAILURE;
        }
        mipmap = image_module->convert_mipmap( mipmap.get(), pixel_type_enum);
        manipulated = true;
    }

    mi::Uint32 nr_of_modified_levels = full_mipmap ? mipmap->get_nlevels() : 1;

    // Force (just set) a new color space.
    if( force_color_space) {
        for( mi::Uint32 n = 0; n < nr_of_modified_levels; ++n) {
            mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( n));
            canvas->set_color_space( intended_color_space.get());
        }
        manipulated = true;
    }

    // Convert to a new color space.
    if( convert_color_space) {
        for( mi::Uint32 n = 0; n < nr_of_modified_levels; ++n) {
            mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( n));
            image_module->convert_color_space( canvas.get(), intended_color_space.get());
        }
        manipulated = true;
    }

    // Perform channel manipulation (fixed values)
    if( red != -1.0f || green != -1.0f || blue != -1.0f || alpha != -1.0f) {

        for( mi::Uint32 n = 0; n < nr_of_modified_levels; ++n) {

            mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( n));
            mi::Uint32 nr_of_layers = canvas->get_layers_size();

            for( mi::Uint32 z = 0; z < nr_of_layers; ++z) {
                mi::base::Handle<mi::neuraylib::ITile> tile( canvas->get_tile( z));

                for( mi::Uint32 x = 0; x < canvas->get_resolution_x(); ++x)
                    for( mi::Uint32 y = 0; y < canvas->get_resolution_y(); ++y) {

                        mi::math::Color c;
                        tile->get_pixel( x, y, &c.r);
                        if( red   != -1.0f) c.r = red;
                        if( green != -1.0f) c.g = green;
                        if( blue  != -1.0f) c.b = blue;
                        if( alpha != -1.0f) c.a = alpha;
                        tile->set_pixel( x, y, &c.r);
                    }
            }
        }
        manipulated = true;
    }

    std::chrono::system_clock::time_point stop3 = std::chrono::system_clock::now();
    double dur3 = std::chrono::duration<double>( stop3-start3).count();

    if( manipulated)
        LOG::mod_log->info( M_IMAGE, LOG::Mod_log::C_IO, "Manipulation time: %lf seconds", dur3);

    // Output
    std::chrono::system_clock::time_point start4 = std::chrono::system_clock::now();

    auto factory = std::make_unique<IDATA::Factory>();

    mi::base::Handle opt_force_default_color_space( factory->create<mi::IBoolean>());
    opt_force_default_color_space->set_value( force_default_color_space);
    mi::base::Handle opt_jpg_quality( factory->create<mi::IUint32>());
    opt_jpg_quality->set_value( jpg_quality);
    mi::base::Handle opt_exr_data_type( factory->create<mi::IString>());
    opt_exr_data_type->set_c_str( exr_data_type);
    mi::base::Handle opt_exr_create_multipart_for_alpha( factory->create<mi::IBoolean>());
    opt_exr_create_multipart_for_alpha->set_value( exr_create_multipart_for_alpha);

    mi::base::Handle export_options( factory->create<mi::IMap>( nullptr, "Map<Interface>"));
    export_options->insert( "force_default_color_space", opt_force_default_color_space.get());
    export_options->insert( "jpg:quality", opt_jpg_quality.get());
    export_options->insert( "exr:data_type", opt_exr_data_type.get());
    export_options->insert(
        "exr:create_multipart_for_alpha", opt_exr_create_multipart_for_alpha.get());

    bool success = image_module->export_mipmap( mipmap.get(), output_file, export_options.get());
    if( !success) {
        LOG::mod_log->error( M_IMAGE, LOG::Mod_log::C_IO, "Failed to export \"%s\".", output_file);
        return EXIT_FAILURE;
    }

    std::chrono::system_clock::time_point stop4 = std::chrono::system_clock::now();
    double dur4 = std::chrono::duration<double>( stop4-start4).count();

    LOG::mod_log->info( M_IMAGE, LOG::Mod_log::C_IO, "Export time: %lf seconds", dur4);

    return EXIT_SUCCESS;
}

