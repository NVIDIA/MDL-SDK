/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Texture color space value type.

#ifndef IO_SCENE_TEXTURE_I_TEXTURE_COLOR_SPACE_H
#define IO_SCENE_TEXTURE_I_TEXTURE_COLOR_SPACE_H

#include <optional>
#include <sstream>
#include <string>

#include <boost/functional/hash.hpp>

#include <mi/base/types.h>
#include <mi/neuraylib/icolor_space.h>

#include <base/data/serial/i_serializer.h>
#include <base/lib/mem/i_mem_consumption.h>
#include <io/image/image/i_image.h>

namespace MI {

namespace TEXTURE {

/// Value type for a color space.
///
/// The default-constructed color space is \c cs_data.
struct Color_space
{
    Color_space();

    /// \name Values of a color space (public)
    //@{

    mi::Float32_2_struct red_primary            = {};   ///< Red primary.
    mi::Float32_2_struct green_primary          = {};   ///< Green primary.
    mi::Float32_2_struct blue_primary           = {};   ///< Blue primary.
    mi::Float32_2_struct white_point            = {};   ///< White point.
    mi::Float32 gamma                           = 0.0f; ///< Gamma.
    mi::Float32 linear_bias                     = 0.0f; ///< Non-linear transfer-curve bias.
    mi::Float32_2_struct adaptation_white_point = {};   ///< Adaptation white point.
    std::string origin_identifier;                      ///< Origin identifier.

    //@}
    /// \name Factories
    //@{

    /// Creates the canonical \c cs_lin_rec709 color space.
    static Color_space create_lin_rec709();

    /// Creates the canonical \c cs_srgb_rec709 color space.
    static Color_space create_srgb_rec709();

    /// Creates the canonical \c cs_g22_rec709 color space.
    static Color_space create_g22_rec709();

    /// Creates the canonical \c cs_data color space.
    static Color_space create_data();

    /// Creates the canonical \c cs_metadata color space.
    static Color_space create_metadata();

    /// Creates the canonical \c cs_legacy color space.
    static Color_space create_legacy();

    /// Creates the color space corresponding to a gamma-only representation.
    ///
    /// \see #mi::neuraylib::IImage_api::create_color_space(mi::Float32).
    static Color_space create_from_gamma( mi::Float32 gamma);

    /// Creates a lossless value-type copy of a color-space interface.
    ///
    /// Returns no value if \p color_space is \c nullptr.
    static std::optional<Color_space> create_from_interface(
        const mi::neuraylib::IColor_space* color_space);

    /// Creates a lossless interface copy of this color space.
    mi::neuraylib::IColor_space* create_interface() const;

    //@}
    /// \name Projection to gamma-only representation
    //@{

    /// Projects this color space onto the gamma-only representation.
    ///
    /// \see #mi::neuraylib::IImage_api::project_to_gamma().
    mi::Float32 project_to_gamma() const;

    //@}
    /// \name Detection of well-known color spaces
    //@{

    /// Indicates whether this color space represents \c cs_lin_rec709.
    bool is_lin_rec709() const;

    /// Indicates whether this color space represents \c cs_srgb_rec709.
    bool is_srgb_rec709() const;

    /// Indicates whether this color space represents \c cs_g22_rec709.
    bool is_g22_rec709() const;

    /// Indicates whether this color space represents \c cs_data.
    bool is_data() const;

    /// Indicates whether this color space represents \c cs_metadata.
    bool is_metadata() const;

    /// Indicates whether this color space represents \c cs_legacy.
    bool is_legacy() const;

    //@}
    /// \name Equality, hashes, DB names, dumping
    //@{

    /// The origin identifier does not matter for equality.
    bool operator==( const Color_space& other) const;

    /// The origin identifier does not matter for inequality.
    bool operator!=( const Color_space& other) const;

    /// The origin identifier is not included in the hash.
    size_t hash() const;

    /// Returns a string suitable for DB elements to indicate the color space.
    ///
    /// Returns the name of the color space for a few common color spaces, and a hash of the values
    /// otherwise.
    ///
    /// Note that it is \em not feasible just to return the color space identifier (if present) as
    /// this would lead to different results for color spaces that are considered equal. This breaks
    /// resource-tag mapping.
    std::string get_db_name_component() const;

    /// Returns all members separated by forward slashes.
    std::string dump() const;
};

inline Color_space::Color_space()
  : gamma( IMAGE::COLOR_SPACE_GAMMA_DATA),
    origin_identifier( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA)
{
}

inline std::optional<Color_space> Color_space::create_from_interface(
    const mi::neuraylib::IColor_space* color_space)
{
    if( !color_space)
        return std::nullopt;

    Color_space result;
    result.origin_identifier.clear();
    result.red_primary            = color_space->get_red_primary();
    result.green_primary          = color_space->get_green_primary();
    result.blue_primary           = color_space->get_blue_primary();
    result.white_point            = color_space->get_white_point();
    result.gamma                  = color_space->get_gamma();
    result.linear_bias            = color_space->get_linear_bias();
    result.adaptation_white_point = color_space->get_adaptation_white_point();
    const char* origin_identifier = color_space->get_origin_identifier();
    if( origin_identifier)
        result.origin_identifier = origin_identifier;
    return result;
}

inline bool Color_space::is_lin_rec709() const
{
    static const Color_space cs_lin_rec709 = create_lin_rec709();
    return *this == cs_lin_rec709;
}

inline bool Color_space::is_srgb_rec709() const
{
    static const Color_space cs_srgb_rec709 = create_srgb_rec709();
    return *this == cs_srgb_rec709;
}

inline bool Color_space::is_g22_rec709() const
{
    static const Color_space cs_g22_rec709 = create_g22_rec709();
    return *this == cs_g22_rec709;
}

inline bool Color_space::is_data() const
{
    static const Color_space cs_data = create_data();
    return *this == cs_data;
}

inline bool Color_space::is_metadata() const
{
    static const Color_space cs_metadata = create_metadata();
    return *this == cs_metadata;
}

inline bool Color_space::is_legacy() const
{
    static const Color_space cs_legacy = create_legacy();
    return *this == cs_legacy;
}

inline bool Color_space::operator==( const Color_space& other) const
{
    return red_primary.x            == other.red_primary.x
        && red_primary.y            == other.red_primary.y
        && green_primary.x          == other.green_primary.x
        && green_primary.y          == other.green_primary.y
        && blue_primary.x           == other.blue_primary.x
        && blue_primary.y           == other.blue_primary.y
        && white_point.x            == other.white_point.x
        && white_point.y            == other.white_point.y
        && gamma                    == other.gamma
        && linear_bias              == other.linear_bias
        && adaptation_white_point.x == other.adaptation_white_point.x
        && adaptation_white_point.y == other.adaptation_white_point.y;
}

inline bool Color_space::operator!=( const Color_space& other) const
{
    return !( *this == other);
}

inline size_t Color_space::hash() const
{
    size_t result = 0;
    boost::hash_combine( result, red_primary.x);
    boost::hash_combine( result, red_primary.y);
    boost::hash_combine( result, green_primary.x);
    boost::hash_combine( result, green_primary.y);
    boost::hash_combine( result, blue_primary.x);
    boost::hash_combine( result, blue_primary.y);
    boost::hash_combine( result, white_point.x);
    boost::hash_combine( result, white_point.y);
    boost::hash_combine( result, gamma);
    boost::hash_combine( result, linear_bias);
    boost::hash_combine( result, adaptation_white_point.x);
    boost::hash_combine( result, adaptation_white_point.y);
    return result;
}

inline std::string Color_space::get_db_name_component() const
{
    if( is_lin_rec709())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709;
    if( is_srgb_rec709())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709;
    if( is_g22_rec709())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709;
    if( is_data())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA;
    if( is_metadata())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA;
    if( is_legacy())
        return IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY;
    return std::to_string( hash());
}

inline std::string Color_space::dump() const
{
    std::ostringstream s;
    s << red_primary.x   << '/' << red_primary.y   << '/'
      << green_primary.x << '/' << green_primary.y << '/'
      << blue_primary.x  << '/' << blue_primary.y  << '/'
      << white_point.x   << '/' << white_point.y   << '/'
      << gamma << '/'
      << linear_bias << '/'
      << adaptation_white_point.x << '/' << adaptation_white_point.y << '/'
      << origin_identifier;
    return s.str();
}

inline void write( SERIAL::Serializer* serializer, const Color_space& color_space)
{
    SERIAL::write( serializer, color_space.red_primary);
    SERIAL::write( serializer, color_space.green_primary);
    SERIAL::write( serializer, color_space.blue_primary);
    SERIAL::write( serializer, color_space.white_point);
    SERIAL::write( serializer, color_space.gamma);
    SERIAL::write( serializer, color_space.linear_bias);
    SERIAL::write( serializer, color_space.adaptation_white_point);
    SERIAL::write( serializer, color_space.origin_identifier);
}

inline void read( SERIAL::Deserializer* deserializer, Color_space* color_space)
{
    SERIAL::read( deserializer, &color_space->red_primary);
    SERIAL::read( deserializer, &color_space->green_primary);
    SERIAL::read( deserializer, &color_space->blue_primary);
    SERIAL::read( deserializer, &color_space->white_point);
    SERIAL::read( deserializer, &color_space->gamma);
    SERIAL::read( deserializer, &color_space->linear_bias);
    SERIAL::read( deserializer, &color_space->adaptation_white_point);
    SERIAL::read( deserializer, &color_space->origin_identifier);
}

inline bool has_dynamic_memory_consumption( const Color_space&) { return true; }

inline size_t dynamic_memory_consumption( const Color_space& color_space)
{
    return dynamic_memory_consumption( color_space.origin_identifier);
}

} // namespace TEXTURE

} // namespace MI

#endif // IO_SCENE_TEXTURE_I_TEXTURE_COLOR_SPACE_H
