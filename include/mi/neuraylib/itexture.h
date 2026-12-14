/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief      Scene element Texture

#ifndef MI_NEURAYLIB_ITEXTURE_H
#define MI_NEURAYLIB_ITEXTURE_H

#include <mi/neuraylib/iscene_element.h>
#include <mi/neuraylib/typedefs.h>
#include <mi/neuraylib/version.h>

namespace mi {

namespace neuraylib {

class IColor_space;
class IImage;

/** \addtogroup mi_neuray_misc
@{
*/

/// Texture compression method.
enum Texture_compression : Uint32
{
    TEXTURE_NO_COMPRESSION     = 0, ///< no compression
    TEXTURE_MEDIUM_COMPRESSION = 1, ///< medium compression ratio
    TEXTURE_HIGH_COMPRESSION   = 2  ///< high compression ratio
    MI_NEURAYLIB_DEPRECATED_ENUM_VALUE(TEXTURE_COMPRESSION_FORCE_32_BIT, 0xffffffffU)
};

/// Supported filter types.
///
/// The filter type (or filter kernel) specifies how multiple samples are to be combined into
/// a single pixel value.
///
/// \if IRAY_API \see attribute \c filter on #mi::neuraylib::IOptions \endif
enum Filter_type : Uint32
{
    FILTER_BOX          = 0,    ///< box filter
    FILTER_TRIANGLE     = 1,    ///< triangle filter
    FILTER_GAUSS        = 2,    ///< Gaussian filter
    FILTER_CMITCHELL    = 3,    ///< clipped Mitchell filter
    FILTER_CLANCZOS     = 4,    ///< clipped Lanczos filter
    FILTER_FAST         = 5     ///< a fast filter, could be GPU anti-aliasing, or any
    MI_NEURAYLIB_DEPRECATED_ENUM_VALUE(FILTER_FORCE_32_BIT, 0xffffffffU)
};

/// Textures add image processing options to images.
///
/// A texture appears in the scene as an argument of an MDL function call (see
/// #mi::neuraylib::IFunction_call) or default argument of an MDL function definition (see
/// #mi::neuraylib::IFunction_definition). The type of such an argument is
/// #mi::neuraylib::IType_texture or an alias of it.
///
/// \if IRAY_API Textures may also serve as references to volume data. Note that
/// compression options are not available for volume data. \endif
///
/// \see #mi::neuraylib::IImage
/// \if IRAY_API \see #mi::neuraylib::IVolume_data \endif
class ITexture :
    public base::Interface_declare<0x012c847c,0xaf47,0x4338,0xb7,0xc4,0x78,0x67,0xa3,0x55,0x47,0x18,
                                   neuraylib::IScene_element>
{
public:
    /// \name Methods related to the referenced image
    //@{

    /// Sets the referenced image.
    ///
    /// \return
    ///           -  0: Success.
    ///           - -1: Invalid parameters (\c nullptr).
    ///           - -2: There is no element with that name.
    ///           - -3: The element can not be referenced because it is in a more private scope
    ///                 than the texture.
    ///           - -4: The element is not an image.
    virtual Sint32 set_image( const char* name) = 0;

    /// Returns the referenced image.
    ///
    /// \return   The referenced image, or \c nullptr if no image is referenced.
    virtual const char* get_image() const = 0;

    //@}
    /// \if IRAY_API
    /// \name Methods related to the referenced volume instead of an image.
    /// \endif
    //@{

    /// \if IRAY_API
    /// Sets the referenced volume.
    ///
    /// \return
    ///           -  0: Success.
    ///           - -1: Invalid parameters (\c nullptr).
    ///           - -2: There is no element with that name.
    ///           - -3: The element can not be referenced because it is in a more private scope
    ///                 than the texture.
    ///           - -4: The element is not a volume.
    /// \endif
    virtual Sint32 set_volume( const char* name) = 0;

    /// \if IRAY_API
    /// Returns the referenced volume data.
    ///
    /// \return   The referenced volume, or \c nullptr if no volume is referenced.
    /// \endif
    virtual const char* get_volume() const = 0;

    //@}
    /// \name Methods related to the color space
    //@{

    /// Sets the color space of this texture.
    ///
    /// The color space of the texture is an override for the color space of the underlying image,
    /// unless it is \c cs_metadata or \c cs_legacy which effectively disable this override.
    ///
    /// \return
    ///           -  0: Success.
    ///           - -1: Invalid parameters (\c nullptr).
    ///
    /// \see #get_color_space(), #get_effective_color_space()
    virtual Sint32 set_color_space( const IColor_space* color_space) = 0;

    /// Returns the color space of this texture.
    ///
    /// The returned color space is never \c nullptr.
    ///
    /// \see #set_color_space(), #get_effective_color_space()
    virtual const IColor_space* get_color_space() const = 0;

    /// Returns the effective color space.
    ///
    /// For \c cs_metadata, this is the complete color-space metadata of the underlying image. For
    /// \c cs_legacy, it is the gamma-only color space reconstructed from the legacy gamma value of
    /// the underlying image.
    ///
    /// The returned color space is never \c nullptr.
    ///
    /// \param frame_id    The frame ID of the mipmap the color space is requested for.
    /// \param uvtile_id   The uv-tile id of the mipmap the color space is requested for.
    ///
    /// \see #set_color_space(), #get_color_space()
    virtual const IColor_space* get_effective_color_space(
        Size frame_id, Size uvtile_id) const = 0;

    //@}
    /// \name Miscellaneous methods
    //@{

    /// Returns the selector (or \c nullptr).
    virtual const char* get_selector() const = 0;

    /// Sets the texture compression method.
    ///
    /// \note This setting does not affect the referenced image itself, it only affects image data
    ///       that has been processed by the render modes. For example, in order to save GPU memory
    ///       processed image data can be compressed before being uploaded to the GPU.
    ///
    /// \see #mi::neuraylib::Texture_compression
    virtual void set_compression( Texture_compression compression) = 0;

    /// Returns the texture compression method.
    ///
    /// \note This setting does not affect the referenced image itself, it only affects image data
    ///       that has been processed by the render modes. For example, in order to save GPU memory
    ///       processed image data can be compressed before being uploaded to the GPU.
    ///
    /// \see #mi::neuraylib::Texture_compression
    virtual Texture_compression get_compression() const = 0;

    //@}

    // This method constructs a color space as described by
    // #mi::neuraylib::IImage_api::create_color_space(mi::Float32)const and passes it to
    // #set_color_space().
    virtual void MI_NEURAYLIB_DEPRECATED_METHOD_17_1(set_gamma)( Float32 gamma) = 0;

    // This method projects the color space returned by #get_color_space() onto a
    // gamma-only representation as described by
    // #mi::neuraylib::IImage_api::project_to_gamma().
    virtual Float32 MI_NEURAYLIB_DEPRECATED_METHOD_17_1(get_gamma)() const = 0;

    // This method projects the color space returned by #get_effective_color_space() onto a
    // gamma-only representation as described by
    // #mi::neuraylib::IImage_api::project_to_gamma().
    virtual Float32 MI_NEURAYLIB_DEPRECATED_METHOD_17_1(get_effective_gamma)(
        Size frame_id, Size uvtile_id) const = 0;
};

/**@}*/ // end group mi_neuray_misc

} // namespace neuraylib

} // namespace mi

#endif // MI_NEURAYLIB_ITEXTURE_H
