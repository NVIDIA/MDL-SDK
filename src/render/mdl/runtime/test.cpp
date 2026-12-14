/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for render/mdl/runtime"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include "i_mdlrt_resource_handler.h"

#include <mi/base/handle.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/itile.h>

#include <base/data/db/i_db_database.h>
#include <base/data/db/i_db_scope.h>
#include <base/data/db/i_db_transaction.h>
#include <base/system/main/access_module.h>

#include <io/image/image/i_image.h>
#include <io/image/image/i_image_mipmap.h>
#include <io/scene/dbimage/i_dbimage.h>
#include <io/scene/mdl_elements/test_shared.h>
#include <io/scene/texture/i_texture.h>

#include <cmath>
#include <new>
#include <vector>

using namespace MI;

namespace {

// Use a larger tolerance to account for mi::math::fast_pow/fast_pow4 instead of std::pow.
const mi::Float32 TRANSFER_APPROXIMATION_TOLERANCE = 2.0e-2f;

mi::base::Handle<mi::neuraylib::IColor_space> create_color_space(
    IMAGE::Image_module* image_module, const TEXTURE::Color_space& color_space)
{
    return mi::base::make_handle( image_module->create_color_space(
        color_space.red_primary,
        color_space.green_primary,
        color_space.blue_primary,
        color_space.white_point,
        color_space.gamma,
        color_space.linear_bias,
        color_space.adaptation_white_point,
        color_space.origin_identifier.empty() ? nullptr : color_space.origin_identifier.c_str()));
}

mi::mdl::Resource_texture_color_space create_resource_color_space(
    const TEXTURE::Color_space& color_space)
{
    mi::mdl::Resource_texture_color_space result;
    result.red_primary[0] = color_space.red_primary.x;
    result.red_primary[1] = color_space.red_primary.y;
    result.green_primary[0] = color_space.green_primary.x;
    result.green_primary[1] = color_space.green_primary.y;
    result.blue_primary[0] = color_space.blue_primary.x;
    result.blue_primary[1] = color_space.blue_primary.y;
    result.white_point[0] = color_space.white_point.x;
    result.white_point[1] = color_space.white_point.y;
    result.gamma = color_space.gamma;
    result.linear_bias = color_space.linear_bias;
    result.adaptation_white_point[0] = color_space.adaptation_white_point.x;
    result.adaptation_white_point[1] = color_space.adaptation_white_point.y;
    result.origin_identifier = color_space.origin_identifier.empty()
        ? nullptr : color_space.origin_identifier.c_str();
    return result;
}

DB::Tag store_texture(
    DB::Transaction* transaction,
    IMAGE::Image_module* image_module,
    IMAGE::Pixel_type pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    bool is_cubemap,
    const TEXTURE::Color_space& image_color_space,
    const TEXTURE::Color_space& texture_color_space,
    const std::vector<mi::Float32_4>& pixels)
{
    mi::base::Handle<mi::neuraylib::IColor_space> color_space(
        create_color_space( image_module, image_color_space));
    mi::base::Handle<IMAGE::IMipmap> mipmap( image_module->create_mipmap(
        pixel_type, width, height, layers, is_cubemap, color_space.get()));
    MI_CHECK( mipmap);
    mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( 0));
    MI_CHECK( canvas);
    MI_CHECK_EQUAL( pixels.size(), static_cast<mi::Size>( width * height * layers));
    for( mi::Uint32 layer = 0; layer < layers; ++layer) {
        mi::base::Handle<mi::neuraylib::ITile> tile( canvas->get_tile( layer));
        for( mi::Uint32 y = 0; y < height; ++y)
            for( mi::Uint32 x = 0; x < width; ++x) {
                const mi::Float32_4& pixel = pixels[layer * width * height + y * width + x];
                tile->set_pixel( x, y, &pixel.x);
            }
    }

    auto* image = new DBIMAGE::Image;
    image->set_mipmap( transaction, mipmap.get(), nullptr, {});
    DB::Tag image_tag = transaction->store( image);
    MI_CHECK( image_tag);

    auto* texture = new TEXTURE::Texture;
    texture->set_image( image_tag);
    texture->set_color_space( texture_color_space);
    DB::Tag texture_tag = transaction->store( texture);
    MI_CHECK( texture_tag);
    return texture_tag;
}

class Texture_data
{
public:
    Texture_data(
        MDLRT::Resource_handler& handler,
        mi::mdl::IType_texture::Shape shape,
        DB::Tag tag,
        const TEXTURE::Color_space& source_color_space,
        DB::Transaction* transaction)
      : m_handler( handler)
      , m_shape( shape)
      , m_data( ::operator new( handler.get_data_size(), std::align_val_t( 16)))
    {
        mi::mdl::Resource_texture_color_space resource_color_space(
            create_resource_color_space( source_color_space));
        m_handler.tex_init(
            m_data, m_shape, tag.get_uint(), resource_color_space, transaction);
    }

    ~Texture_data()
    {
        m_handler.tex_term( m_data, m_shape);
        ::operator delete( m_data, std::align_val_t( 16));
    }

    void* get() const { return m_data; }

private:
    MDLRT::Resource_handler& m_handler;
    mi::mdl::IType_texture::Shape m_shape;
    void* m_data;
};

} // anonymous namespace

MI_TEST_AUTO_FUNCTION( test_texture_color_space_conversion )
{
    Unified_database_access db_access;
    DB::Database* database = db_access.get_database();
    DB::Scope* scope = database->get_global_scope();
    DB::Transaction* transaction = scope->start_transaction();
    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);

    const TEXTURE::Color_space linear = TEXTURE::Color_space::create_lin_rec709();
    const TEXTURE::Color_space gamma2 = TEXTURE::Color_space::create_from_gamma( 2.0f);
    const mi::Float32_4 dark( 0.0f, 0.0f, 0.0f, 0.2f);
    const mi::Float32_4 encoded_half( 0.5f, 0.5f, 0.5f, 0.8f);
    DB::Tag gamma2_tag = store_texture(
        transaction,
        image_module.get(),
        IMAGE::PT_COLOR,
        2,
        2,
        1,
        false,
        gamma2,
        gamma2,
        { dark, encoded_half, dark, encoded_half });

    MDLRT::Resource_handler handler( false);
    Texture_data gamma2_data(
        handler, mi::mdl::IType_texture::TS_2D, gamma2_tag, gamma2, transaction);
    MI_CHECK( handler.tex_isvalid( gamma2_data.get()));

    const float coord[2] = { 0.5f, 0.5f };
    const float crop[2] = { 0.0f, 1.0f };
    float result[4];
    handler.tex_lookup_float4_2d(
        result,
        gamma2_data.get(),
        nullptr,
        coord,
        mi::mdl::stdlib::wrap_clamp,
        mi::mdl::stdlib::wrap_clamp,
        crop,
        crop,
        0.0f);
    // Decode first (0.5^2 = 0.25), then filter. Applying gamma after filtering would yield 0.0625.
    MI_CHECK_CLOSE( result[0], 0.125f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[1], 0.125f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[2], 0.125f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[3], 0.5f, 1.0e-6f);

    const int texel_coord[2] = { 1, 0 };
    const int uv_tile[2] = { 0, 0 };
    handler.tex_texel_float4_2d(
        result, gamma2_data.get(), nullptr, texel_coord, uv_tile, 0.0f);
    MI_CHECK_CLOSE( result[0], 0.25f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[3], 0.8f, 1.0e-6f);

    // Derivative mipmaps are generated from the converted level-zero canvas.
    MDLRT::Resource_handler derivative_handler( true);
    Texture_data derivative_data(
        derivative_handler,
        mi::mdl::IType_texture::TS_2D,
        gamma2_tag,
        gamma2,
        transaction);
    mi::mdl::IResource_handler::Deriv_float2 derivative_coord = {
        { 0.5f, 0.5f }, { 1.0f, 0.0f }, { 0.0f, 1.0f }};
    derivative_handler.tex_lookup_deriv_float4_2d(
        result,
        derivative_data.get(),
        nullptr,
        &derivative_coord,
        mi::mdl::stdlib::wrap_clamp,
        mi::mdl::stdlib::wrap_clamp,
        crop,
        crop,
        0.0f);
    MI_CHECK_CLOSE( result[0], 0.125f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[3], 0.5f, 1.0e-6f);

    // cs_data bypasses transfer and primary conversion.
    const TEXTURE::Color_space data = TEXTURE::Color_space::create_data();
    Texture_data raw_data(
        handler, mi::mdl::IType_texture::TS_2D, gamma2_tag, data, transaction);
    handler.tex_texel_float4_2d(
        result, raw_data.get(), nullptr, texel_coord, uv_tile, 0.0f);
    MI_CHECK_CLOSE( result[0], 0.5f, 1.0e-6f);
    MI_CHECK_CLOSE( result[3], 0.8f, 1.0e-6f);

    // cs_metadata resolves the image's color space for each frame/tile.
    const TEXTURE::Color_space metadata = TEXTURE::Color_space::create_metadata();
    DB::Tag metadata_tag = store_texture(
        transaction,
        image_module.get(),
        IMAGE::PT_COLOR,
        1,
        1,
        1,
        false,
        gamma2,
        metadata,
        { encoded_half });
    Texture_data metadata_data(
        handler, mi::mdl::IType_texture::TS_2D, metadata_tag, metadata, transaction);
    const int origin[2] = { 0, 0 };
    handler.tex_texel_float4_2d(
        result, metadata_data.get(), nullptr, origin, uv_tile, 0.0f);
    MI_CHECK_CLOSE( result[0], 0.25f, TRANSFER_APPROXIMATION_TOLERANCE);

    // cs_legacy retains the MDL 1.11 LDR behavior and resolves to gamma 2.2 for an 8-bit image.
    const TEXTURE::Color_space legacy = TEXTURE::Color_space::create_legacy();
    DB::Tag legacy_tag = store_texture(
        transaction,
        image_module.get(),
        IMAGE::PT_RGBA,
        1,
        1,
        1,
        false,
        TEXTURE::Color_space::create_srgb_rec709(),
        legacy,
        { encoded_half });
    Texture_data legacy_data(
        handler, mi::mdl::IType_texture::TS_2D, legacy_tag, legacy, transaction);
    handler.tex_texel_float4_2d(
        result, legacy_data.get(), nullptr, origin, uv_tile, 0.0f);
    const float encoded_8bit_half = 128.0f / 255.0f;
    const float decoded_8bit_half = std::pow(encoded_8bit_half, 2.2f);
    MI_CHECK_CLOSE( result[0], decoded_8bit_half, TRANSFER_APPROXIMATION_TOLERANCE);

    // 3D and cube resources use the same conversion path.
    DB::Tag volume_tag = store_texture(
        transaction,
        image_module.get(),
        IMAGE::PT_COLOR,
        1,
        1,
        2,
        false,
        gamma2,
        gamma2,
        { encoded_half, encoded_half });
    Texture_data volume_data(
        handler, mi::mdl::IType_texture::TS_3D, volume_tag, gamma2, transaction);
    const int volume_coord[3] = { 0, 0, 1 };
    handler.tex_texel_float4_3d(
        result, volume_data.get(), nullptr, volume_coord, 0.0f);
    MI_CHECK_CLOSE( result[0], 0.25f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[3], 0.8f, 1.0e-6f);

    DB::Tag cube_tag = store_texture(
        transaction,
        image_module.get(),
        IMAGE::PT_COLOR,
        1,
        1,
        6,
        true,
        gamma2,
        gamma2,
        { encoded_half, encoded_half, encoded_half, encoded_half, encoded_half, encoded_half });
    Texture_data cube_data(
        handler, mi::mdl::IType_texture::TS_CUBE, cube_tag, gamma2, transaction);
    const float cube_direction[3] = { 1.0f, 0.0f, 0.0f };
    handler.tex_lookup_float4_cube(
        result, cube_data.get(), nullptr, cube_direction);
    MI_CHECK_CLOSE( result[0], 0.25f, TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_CLOSE( result[3], 0.8f, 1.0e-6f);

    transaction->commit();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();
