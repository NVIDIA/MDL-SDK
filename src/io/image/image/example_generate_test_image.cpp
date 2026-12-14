/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cassert>
#include <cstring>
#include <iostream>

#include <mi/base/handle.h>
#include <mi/math/color.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/itile.h>
#include <mi/neuraylib/imap.h>
#include <mi/neuraylib/inumber.h>

#include <base/data/idata/i_idata_factory.h>
#include <base/system/main/access_module.h>
#include <base/lib/mem/mem.h>
#include <base/lib/log/i_log_module.h>
#include <base/lib/plug/i_plug.h>

#include <io/image/image/i_image.h>

using namespace MI;

int main( int argc, char* argv[])
{
    if( argc > 1+2) {
        std::cout << "Error: Too many arguments" << std::endl;
        std::cout << std::endl;
        std::cout << "Usage: ./example_generate_test_image [--no-alpha] [<outputfile>]" << std::endl;
        return EXIT_FAILURE;
    }

    bool alpha              = true;
    const char* output_file = "test_simple_alpha.exr";

    if( argc >= 1+1 && strcmp( argv[1], "--no-alpha") == 0) {
        alpha       = false;
        output_file = "test_simple.exr";
    }

    if( argc >= 1+(alpha?1:2))
        output_file = argv[alpha?1:2];

    SYSTEM::Access_module<MEM::Mem_module> mem_module( false);
    SYSTEM::Access_module<LOG::Log_module> log_module( false);

    SYSTEM::Access_module<PLUG::Plug_module> plug_module( false);
    plug_module->load_library( "dds" MI_BASE_DLL_FILE_EXT);
    plug_module->load_library( "nv_openimageio" MI_BASE_DLL_FILE_EXT);

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    const mi::Uint32 cols        = 10;
    const mi::Uint32 rows        = 10;
    const mi::Uint32 tile_width  = 40;
    const mi::Uint32 tile_height = 40;
    const mi::Uint32 width       = cols * tile_width;
    const mi::Uint32 height      = rows * tile_height;

    mi::math::Color red(    1.0f, 0.0f, 0.0f, 1.0f);
    mi::math::Color orange( 1.0f, 0.5f, 0.0f, 1.0f);
    mi::math::Color yellow( 1.0f, 1.0f, 0.0f, 1.0f);
    mi::math::Color green(  0.0f, 1.0f, 0.0f, 1.0f);
    mi::math::Color cyan(   0.0f, 1.0f, 1.0f, 1.0f);
    mi::math::Color blue(   0.0f, 0.0f, 1.0f, 1.0f);
    mi::math::Color purple( 1.0f, 0.0f, 1.0f, 1.0f);
    mi::math::Color white(  1.0f, 1.0f, 1.0f, 1.0f);
    mi::math::Color grey(   0.5f, 0.5f, 0.5f, 1.0f);
    mi::math::Color black(  0.0f, 0.0f, 0.0f, 1.0f);
    mi::math::Color colors[cols] = {
        red, orange, yellow, green, cyan, blue, purple, white, grey, black };

    IMAGE::Pixel_type pixel_type = alpha ? IMAGE::PT_COLOR : IMAGE::PT_RGB_FP;

    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        image_module->create_canvas( pixel_type, width, height));
    mi::base::Handle<const mi::neuraylib::IColor_space> color_space(
        canvas->get_color_space());
    assert( color_space->get_gamma() == 1.0f);

    mi::base::Handle<mi::neuraylib::ITile> tile( canvas->get_tile( 0));

    for( mi::Uint32 x = 0; x < width; ++x) {

        mi::Uint32 tile_x = x / tile_width;
        for( mi::Uint32 y = 0; y < height; ++y) {

            mi::Uint32 tile_y     = y / tile_height;
            mi::Uint32 tile_idx   = (tile_x + tile_y);
            mi::math::Color color = colors[tile_idx % cols];

            // alpha gradient in the right half
            if( alpha && (x >= width/2))
                color.a = 1.0f - static_cast<float>((x+1) - width/2) / (width/2);

            // half intensity in the upper half
            if( y >= height/2) {
                color.r /= 2.0f;
                color.g /= 2.0f;
                color.b /= 2.0f;
            }

            tile->set_pixel( x, y, &color.r);
        }
    }

    auto factory = std::make_unique<IDATA::Factory>();

    mi::base::Handle opt_force_default_color_space( factory->create<mi::IBoolean>());
    opt_force_default_color_space->set_value( true);

    mi::base::Handle export_options( factory->create<mi::IMap>( nullptr, "Map<Interface>"));
    export_options->insert( "force_default_color_space", opt_force_default_color_space.get());

    [[maybe_unused]] bool success = image_module->export_canvas(
        canvas.get(), output_file, export_options.get());
    assert( success);

    return EXIT_SUCCESS;
}

