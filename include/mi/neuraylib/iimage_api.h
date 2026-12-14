/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief API component for various image-related functions.

#ifndef MI_NEURAYLIB_IIMAGE_API_H
#define MI_NEURAYLIB_IIMAGE_API_H

#include <mi/base/interface_declare.h>
#include <mi/neuraylib/vector_typedefs.h>
#include <mi/neuraylib/version.h>

namespace mi {

class IArray;
class IMap;
class IString;

namespace neuraylib {

class IBuffer;
class ICanvas;
class ICanvas_cuda;
class IColor_space;
class IReader;
class ITile;

/**
\if MDL_SDK_API
    \defgroup mi_neuray_mdl_sdk_misc Miscellaneous Interfaces
    \ingroup mi_neuray

    \brief Various utility classes.
\endif
*/

/** \if IRAY_API \addtogroup mi_neuray_rendering
    \elseif MDL_SDK_API \addtogroup mi_neuray_mdl_sdk_misc
    \elseif DICE_API \addtogroup mi_neuray_rtmp
    \endif
@{
*/


/// This interface provides various utilities related to canvases and buffers.
///
/// Note that #create_buffer_from_canvas() and #create_canvas_from_buffer() encode and decode pixel
/// data to/from memory buffers. \if IRAY_API To import images from disk use
/// #mi::neuraylib::IImport_api::import_canvas(). To export images to disk use
/// #mi::neuraylib::IExport_api::export_canvas(). \endif
///
/// \section mi_image_export_options Image export options
///
/// Various methods for image export support options to control details of the export process. The
/// following general options are currently supported:
///
/// - \c bool "force_default_color_space": If enabled, converts the exported pixel data to the
///   default color space for the pixel type chosen for export (\c cs_lin_rec709 for HDR pixel
///   types and \c cs_srgb_rec709 for LDR pixel types). Default: \c false.
/// - \c bool "force_default_gamma": If enabled, and "force_default_color_space" is not enabled,
///   adjusts the gamma value of the exported pixel data according to the pixel type chosen for
///   export (1.0 for HDR pixel types, 2.2 for LDR pixel types). This option is deprecated.
///   Default: \c false.
///
/// The following format-specific options are currently supported:
///
/// - \c #mi::Uint32 "jpg:quality": The quality of JPG compression in the range from 0 to 100, where
///   0 is the lowest quality, and 100 is the highest. Default: 100.
/// - \c std::string "exr:data_type": Indicates the desired data type of the channels. Possible
///   values: \c "Float16" and \c "Float32". Default: \c "Float32".
/// - \c bool "exr:create_multipart_for_alpha": If enabled, and if the pixel type has an alpha
///   channel, creates an OpenEXR multipart image where the RGB and alpha channels are split into
///   two subimages named "rgb" and "alpha". The advantage is that with a separate subimage the
///   alpha channel can be kept unassociated without violating the OpenEXR specification.
///   \if MDL_SOURCE_RELEASE This option requires OpenImageIO >= 2.5.12. \endif Default: \c false.
class IImage_api : public
    mi::base::Interface_declare<0x4c25a4f0,0x2bac,0x4ce6,0xb0,0xab,0x4d,0x94,0xbf,0xfd,0x97,0xa5>
{
public:
    /// \name Factory methods for color spaces
    //@{

    /// Creates a color space with the given properties.
    ///
    /// \param red_primary             The red primary chromaticity.
    /// \param green_primary           The green primary chromaticity.
    /// \param blue_primary            The blue primary chromaticity.
    /// \param white_point             The normalization white point chromaticity.
    /// \param gamma                   The gamma value.
    /// \param linear_bias             The additive bias of the non-linear transfer-curve section.
    /// \param adaptation_white_point  The white point chromaticity for chromatic adaptation.
    /// \param origin_identifier       The optional origin identifier. The string is copied.
    /// \return                        The requested color space.
    virtual IColor_space* create_color_space(
        const Float32_2_struct& red_primary,
        const Float32_2_struct& green_primary,
        const Float32_2_struct& blue_primary,
        const Float32_2_struct& white_point,
        Float32 gamma,
        Float32 linear_bias,
        const Float32_2_struct& adaptation_white_point,
        const char* origin_identifier = nullptr) const = 0;

    /// Creates a predefined color space identified by its origin identifier.
    ///
    /// Supported origin identifiers are the names of all exported constants in the standard MDL
    /// color space module, including the \c "::color_space::" prefix.
    ///
    /// \param origin_identifier  The origin identifier of the predefined color space.
    /// \return                   The requested color space, or \c nullptr if
    ///                           \p origin_identifier is invalid or unsupported.
    virtual IColor_space* create_color_space( const char* origin_identifier) const = 0;

    /// Creates a color space corresponding to a gamma-only representation.
    ///
    /// The gamma-only representation is converted as follows:
    /// - 0.0f is mapped to \c cs_legacy,
    /// - 1.0f is mapped to \c cs_lin_rec709,
    /// - 2.2f is mapped to \c cs_g22_rec709, and
    /// - any other value is mapped to a color space with that gamma value and the same
    ///   primaries/whitepoint as \c cs_lin_rec709, without any linear bias.
    ///
    /// \param gamma   The gamma-only representation.
    /// \return        The requested color space.
    ///
    /// \see #project_to_gamma()
    virtual IColor_space* create_color_space( Float32 gamma) const = 0;

    /// Projects a color space onto a gamma-only representation.
    ///
    /// The color space is projected as follows:
    /// - \c nullptr, \c cs_metadata, and \c cs_legacy are mapped to 0.0f,
    /// - color spaces with a non-zero linear bias are mapped to 2.2f, and
    /// - any other color space is mapped to its embedded gamma value.
    ///
    /// \param color_space  The color space to project. May be \c nullptr.
    /// \return             The gamma-only representation.
    ///
    /// \see #create_color_space(mi::Float32)const
    virtual Float32 project_to_gamma( const IColor_space* color_space) const = 0;

    /// Creates a clone of a color space.
    ///
    /// \param source   The color space to clone.
    /// \return         The clone, or \c nullptr if \p source is \c nullptr.
    virtual IColor_space* clone_color_space( const IColor_space* source) const = 0;

    /// Assigns the properties of one color space to another one.
    ///
    /// \param source   The color space to assign from.
    /// \param target   The color space to assign to.
    /// \return         0 on success, or -1 if \p source or \p target is \c nullptr.
    virtual Sint32 assign_color_space_from_to(
        const IColor_space* source, IColor_space* target) const = 0;

    /// Compares two color spaces.
    ///
    /// The numeric properties are compared lexicographically. The origin identifier is ignored.
    /// If one argument is \c nullptr, it is ordered before the non-\c nullptr argument.
    ///
    /// \param lhs       The left-hand side operand for the comparison.
    /// \param rhs       The right-hand side operand for the comparison.
    /// \param epsilon   Maximum difference for numeric properties to consider them as equal.
    /// \return          -1 if \p lhs < \p rhs, 0 if \p lhs == \p rhs, and +1 if \p lhs > \p rhs.
    virtual Sint32 compare_color_spaces(
        const IColor_space* lhs, const IColor_space* rhs, Float32 epsilon = 0.0f) const = 0;

    /// Returns a textual representation of a color space.
    ///
    /// \note The exact format of the textual representation is unspecified and might change in
    ///       future releases. The textual representation is primarily meant as a debugging aid. Do
    ///       \em not base application logic on it.
    ///
    /// \param color_space  The color space to dump.
    /// \param name         An optional name for the color space.
    /// \param depth        The indentation depth.
    /// \return             The textual representation, or \c nullptr if \p color_space is
    ///                     \c nullptr.
    virtual const IString* dump_color_space(
        const IColor_space* color_space, const char* name = nullptr, Size depth = 0) const = 0;

    //@}
    /// \name Factory methods for tiles, canvases, and mipmaps
    //@{

    /// Creates a tile with given pixel type, width, and height.
    ///
    /// This factory function allows to create instances of the abstract interface
    /// #mi::neuraylib::ITile based on an internal default implementation. However, you are not
    /// obligated to use this factory function and the internal default implementation. It is
    /// absolutely fine to use your own (correct) implementation of the #mi::neuraylib::ITile
    /// interface.
    ///
    /// \param pixel_type   The desired pixel type. See \ref mi_neuray_types for a list of supported
    ///                     pixel types.
    /// \param width        The desired width.
    /// \param height       The desired height.
    /// \return             The requested tile, or \c nullptr in case of invalid pixel type, width,
    ///                     or height, or memory allocation failures.
    virtual ITile* create_tile(
        const char* pixel_type,
        Uint32 width,
        Uint32 height) const = 0;

    /// Creates a copy of the passed tile.
    virtual ITile* clone_tile( const ITile* tile) const = 0;

    /// Creates a canvas with given pixel type, resolution, layers, and color space.
    ///
    /// This overload preserves the complete supplied color space without projection to a gamma
    /// value.
    ///
    /// \param pixel_type   The desired pixel type. See \ref mi_neuray_types for a list of
    ///                     supported pixel types.
    /// \param width        The desired width.
    /// \param height       The desired height.
    /// \param layers       The desired number of layers (depth). Must be 6 for cubemaps.
    /// \param is_cubemap   Flag that indicates whether this canvas represents a cubemap.
    /// \param color_space  The desired color space. A null pointer selects the default color space,
    ///                     which is \c cs_lin_rec709 for HDR pixel types and \c cs_g22_rec709 for
    ///                     LDR pixel types.
    /// \return             The requested canvas, or \c nullptr in case of invalid pixel type,
    ///                     width, height, layers, or cubemap flag, or memory allocation failures.
    virtual ICanvas* create_canvas(
        const char* pixel_type,
        Uint32 width,
        Uint32 height,
        Uint32 layers = 1,
        bool is_cubemap = false,
        const IColor_space* color_space = nullptr) const = 0;

    /// Creates a (deep) copy of the passed canvas.
    virtual ICanvas* clone_canvas( const ICanvas* canvas) const = 0;

    /// Creates a mipmap from the given canvas.
    ///
    /// \note The base level (the canvas that is passed in) is not included in the returned
    /// canvas array.
    ///
    /// \param canvas           The canvas to create the mipmap from.
    /// \param gamma_override   If this parameter is different from zero, it is used for filtering.
    ///                         Otherwise, the canvas color space is projected to a gamma value for
    ///                         filtering. This gamma-based projection is a limitation of the
    ///                         current filtering algorithm. The complete canvas color space is
    ///                         preserved on all generated levels, also when an override is used.
    /// \return                 An array of type #mi::IPointer containing pointers to
    ///                         the miplevels of type #mi::neuraylib::ICanvas.
    ///                         If no mipmap could be created, \c nullptr is returned.
    virtual IArray* create_mipmap(
        const ICanvas* canvas, Float32 gamma_override = 0.0f) const = 0;

    //@}
    /// \name Conversion between canvases and raw memory buffers
    //@{

    /// Reads raw pixel data from a canvas.
    ///
    /// Reads a rectangular area of pixels from a canvas (possibly spanning multiple tiles),
    /// converts the pixel type if needed, and writes the pixel data to buffer in memory.
    /// Management of the buffer memory is the responsibility of the caller.
    ///
    /// \param width               The width of the rectangular pixel area.
    /// \param height              The height of the rectangular pixel area.
    /// \param canvas              The canvas to read the pixel data from.
    /// \param canvas_x            The x-coordinate of the lower-left corner of the rectangle.
    /// \param canvas_y            The y-coordinate of the lower-left corner of the rectangle.
    /// \param canvas_layer        The layer of the canvas that holds the rectangular area.
    /// \param buffer              The buffer to write the pixel data to.
    /// \param buffer_topdown      Indicates whether the buffer stores the rows in top-down order.
    /// \param buffer_pixel_type   The pixel type of the buffer. See \ref mi_neuray_types for a
    ///                            list of supported pixel types.
    /// \param buffer_padding      The padding between subsequent rows of the buffer in bytes.
    /// \return
    ///                            -  0: Success.
    ///                            - -1: Invalid parameters (\c nullptr).
    ///                            - -2: \p width or \p height is zero.
    ///                            - -3: Invalid pixel type of the buffer.
    ///                            - -4: The rectangular area [\p canvas_x, \p canvas_x + \p width)
    ///                                  x [\p canvas_y, \p canvas_y + \p height) exceeds the size
    ///                                  of the canvas, or \p canvas_layer is invalid.
    virtual Sint32 read_raw_pixels(
        Uint32 width,
        Uint32 height,
        const ICanvas* canvas,
        Uint32 canvas_x,
        Uint32 canvas_y,
        Uint32 canvas_layer,
        void* buffer,
        bool buffer_topdown,
        const char* buffer_pixel_type,
        Uint32 buffer_padding = 0) const = 0;

    /// Writes raw pixel data to a canvas.
    ///
    /// Reads a rectangular area of pixels from a buffer in memory, converts the pixel type if
    /// needed, and writes the pixel data to a canvas (possibly spanning multiple tiles).
    /// Management of the buffer memory is the responsibility of the caller.
    ///
    /// \param width               The width of the rectangular pixel area.
    /// \param height              The height of the rectangular pixel area.
    /// \param canvas              The canvas to write the pixel data to.
    /// \param canvas_x            The x-coordinate of the lower-left corner of the rectangle.
    /// \param canvas_y            The y-coordinate of the lower-left corner of the rectangle.
    /// \param canvas_layer        The layer of the canvas that holds the rectangular area.
    /// \param buffer              The buffer to read the pixel data from.
    /// \param buffer_topdown      Indicates whether the buffer stores the rows in top-down order.
    /// \param buffer_pixel_type   The pixel type of the buffer. See \ref mi_neuray_types for a
    ///                            list of supported pixel types.
    /// \param buffer_padding      The padding between subsequent rows of the buffer in bytes.
    /// \return
    ///                            -  0: Success.
    ///                            - -1: Invalid parameters (\c nullptr).
    ///                            - -2: \p width or \p height is zero.
    ///                            - -3: Invalid pixel type of the buffer.
    ///                            - -4: The rectangular area [\p canvas_x, \p canvas_x + \p width)
    ///                                  x [\p canvas_y, \p canvas_y + \p height) exceeds the size
    ///                                  of the canvas, or \p canvas_layer is invalid.
    virtual Sint32 write_raw_pixels(
        Uint32 width,
        Uint32 height,
        ICanvas* canvas,
        Uint32 canvas_x,
        Uint32 canvas_y,
        Uint32 canvas_layer,
        const void* buffer,
        bool buffer_topdown,
        const char* buffer_pixel_type,
        Uint32 buffer_padding = 0) const = 0;

    //@}
    /// \name Conversion between canvases and encoded images
    //@{

    /// Encodes the pixel data of a canvas into a memory buffer.
    ///
    /// \param canvas                The canvas whose contents are to be used.
    /// \param image_format          The desired image format of the image, e.g., \c "jpg". Note
    ///                              that support for a given image format requires an image plugin
    ///                              capable of handling that format.
    /// \param pixel_type            The desired pixel type. See \ref mi_neuray_types for a list of
    ///                              supported pixel types. Not every image plugin supports every
    ///                              pixel type. If the requested pixel type is not supported, the
    ///                              argument is ignored and one of the supported formats is chosen
    ///                              instead.
    /// \param export_options        See \ref mi_image_export_options for supported options.
    /// \return                      The created buffer, or \c nullptr in case of failure.
    virtual IBuffer* create_buffer_from_canvas(
        const ICanvas* canvas,
        const char* image_format,
        const char* pixel_type,
        const IMap* export_options = nullptr) const = 0;

    /// Decodes the pixel data of a memory buffer into a canvas.
    ///
    /// \param buffer        The buffer that holds the encoded pixel data.
    /// \param image_format  The image format of the buffer, e.g., \c "jpg". Note that support for
    ///                      a given image format requires an image plugin capable of handling that
    ///                      format.
    /// \param selector      The selector, or \c nullptr. \ifnot DICE_API See section 2.3.1 in
    ///                      [\ref MDLLS] for details. \endif
    /// \return              The canvas with the decoded pixel data, or \c nullptr in case of
    ///                      failure.
    virtual ICanvas* create_canvas_from_buffer(
        const IBuffer* buffer, const char* image_format, const char* selector = nullptr) const = 0;

    /// Decodes the pixel data from a reader into a canvas.
    ///
    /// \param reader        The reader that provides the data for the image. The reader needs to
    ///                      support absolute access.
    /// \param image_format  The image format of the buffer, e.g., \c "jpg". Note that support for
    ///                      a given image format requires an image plugin capable of handling that
    ///                      format.
    /// \param selector      The selector, or \c nullptr. \ifnot DICE_API See section 2.3.1 in
    ///                      [\ref MDLLS] for details. \endif
    /// \return              The canvas with the decoded pixel data, or \c nullptr in case of
    ///                      failure.
    virtual ICanvas* create_canvas_from_reader(
        IReader* reader, const char* image_format, const char* selector = nullptr) const = 0;

    /// Indicates whether a particular image format is supported for decoding.
    ///
    /// Support for a given image format requires an image plugin capable of handling that format.
    /// This method allows to check whether such a plugin has been loaded for a particular format.
    ///
    /// Decoding is used when the image is converted into a canvas from a \if DICE_API memory
    /// buffer. \else memory buffer or a file \endif. Note that even if this method returns \c true,
    /// #create_canvas_from_buffer() \if IRAY_API or
    /// #mi::neuraylib::IImport_api::import_canvas() \endif can still fail for a particular image if
    /// that image uses an unsupported feature.
    ///
    /// \param image_format   The image format in question, e.g., \c "jpg".
    /// \param reader         An optional reader \if IRAY_API used by
    ///                       #mi::neuraylib::IImage_plugin::test(). \endif
    /// \return               \c true if the image format is supported, \c false otherwise
    virtual bool supports_format_for_decoding(
        const char* image_format, IReader* reader = nullptr) const = 0;

    /// Indicates whether a particular image format is supported for encoding.
    ///
    /// Support for a given image format requires an image plugin capable of handling that format.
    /// This method allows to check whether such a plugin has been loaded for a particular format.
    ///
    /// Encoding is used when the image is converted from a canvas into a \if DICE_API memory
    /// buffer. \else memory buffer or a file. \endif. Note that even if this method returns
    /// \c true, #create_buffer_from_canvas() \if IRAY_API or
    /// #mi::neuraylib::IExport_api::export_canvas \endif can still fail if the given canvas
    /// uses an unsupported feature, e.g., multiple layers.
    ///
    /// \param image_format   The image format in question, e.g., \c "jpg".
    /// \return               \c true if the image format is supported, \c false otherwise
    virtual bool supports_format_for_encoding( const char* image_format) const = 0;

    //@}
    /// \name Conversion methods for canvases and tiles
    //@{

    /// Converts a tile to a different pixel type.
    ///
    /// \note This method creates a copy if the passed-in tiles already has the desired pixel type.
    /// (It cannot return the passed-in tile since this would require a const cast.) If
    /// performance is critical, you should compare pixel types yourself and skip the method call if
    /// pixel type conversion is not needed.)
    ///
    /// See #convert_pixel_type(const ICanvas*,const char*)const for details of the conversion
    /// process.
    ///
    /// \param tile         The tile to convert (or to copy).
    /// \param pixel_type   The desired pixel type. See \ref mi_neuray_types for a list of supported
    ///                     pixel types. If this pixel type is the same as the pixel type of \p
    ///                     tile, then a copy of the tile is returned.
    /// \return             A tile with the requested pixel type, or \c nullptr in case of errors
    ///                     (\p tile is \c nullptr, or \p pixel_type is not valid).
    virtual ITile* convert_pixel_type( const ITile* tile, const char* pixel_type) const = 0;

    /// Converts a canvas to a different pixel type.
    ///
    /// \note This method creates a copy if the passed-in canvas already has the desired pixel type.
    /// (It cannot return the passed-in canvas since this would require a const cast.) If
    /// performance is critical, you should compare pixel types yourself and skip the method call if
    /// pixel type conversion is not needed.)
    ///
    /// The conversion converts a given pixel as follows:
    ///
    /// - Floating-point values are linearly mapped to integers as follows: 0.0f is mapped to 0 and
    ///   1.0f is mapped to 255 or 65535, respectively. Note that the pixel type \c "Sint8" is
    ///   treated as the corresponding unsigned integer type \c "Uint8" here. Floating-point values
    ///   are clamped to [0.0f, 1.0f] beforehand. The reverse conversion uses the corresponding
    ///   inverse mapping.
    /// - Single-channel formats are converted to grey-scale RGB formats by duplicating the value
    ///   in each channel.
    /// - RGB formats are converted to single-channel formats by mixing the RGB channels with
    ///   weights 0.27f for red, 0.67f for green, and 0.06f for blue.
    /// - If an alpha channel is added, the values are set to 1.0f, 255, or 65535 respectively.
    /// - The pixel type \c "Float32<4>" is treated in the same way as \c "Color", \c "Float32<3>"
    ///   in the same way as \c "Rgb_fp", and \c "Sint32" in the same way as \c "Rgba".
    /// - The pixel type \c "Rgbe" is converted via \c "Rgb_fp". Similarly, \c "Rgbea" is converted
    ///   via \c "Color".
    /// - \c "Float32<2>" is converted to single-channel formats by averaging the two channels. If
    ///   \c "Float32<2>" is converted to three- or four-channel formats, the blue channel is set to
    ///   0.0f, or 0, respectively. Conversion of single-channel formats to \c "Float32<2>"
    ///   duplicates the channel. Conversion of three- or four-channel formats to \c "Float32<2>"
    ///   drops the third and fourth channel.
    ///
    /// \param canvas       The canvas to convert (or to copy).
    /// \param pixel_type   The desired pixel type. See \ref mi_neuray_types for a list of supported
    ///                     pixel types. If this pixel type is the same as the pixel type of \p
    ///                     canvas, then a copy of the canvas is returned.
    /// \return             A canvas with the requested pixel type, or \c nullptr in case of errors
    ///                     (\p canvas is \c nullptr, or \p pixel_type is not valid).
    virtual ICanvas* convert_pixel_type( const ICanvas* canvas, const char* pixel_type) const = 0;

#ifdef MI_NEURAYLIB_DEPRECATED_17_1
    inline ITile* convert( const ITile* tile, const char* pixel_type) const
    {
        return convert_pixel_type( tile, pixel_type);
    }

    inline ICanvas* convert( const ICanvas* canvas, const char* pixel_type) const
    {
        return convert_pixel_type( canvas, pixel_type);
    }
#endif // MI_NEURAYLIB_DEPRECATED_17_1

    /// Converts a tile from one color space to another one.
    ///
    /// Alpha channels are not affected. Single- and two-channel formats only undergo transfer
    /// function conversion.
    ///
    /// \param tile                The tile whose pixel data is to be converted.
    /// \param old_color_space     The color space in which the pixel data is currently encoded.
    /// \param new_color_space     The color space in which the pixel data is to be encoded.
    /// \param adapt_white_point   Indicates whether to adapt between different white points using
    ///                            Bradford chromatic adaptation.
    /// \return
    ///           -  0: Success.
    ///           - -1: A pointer argument is \c nullptr.
    ///           - -2: An unsupported color space was specified.
    ///           - -3: An unusable color space was specified.
    ///           - -4: The tile has an invalid pixel type.
    ///
    /// \see #convert_color_space(ICanvas*,const IColor_space*,const IColor_space*,bool)const for an
    ///      explanation of unsupported and unusable color spaces.
    virtual Sint32 convert_color_space(
        ITile* tile,
        const IColor_space* old_color_space,
        const IColor_space* new_color_space,
        bool adapt_white_point = true) const = 0;

    /// Converts a canvas from one color space to another one.
    ///
    /// This overload ignores the color space of \p canvas in favor of \p old_color_space.
    /// On success, the color space of \p canvas is set to \p new_color_space.
    ///
    /// Alpha channels are not affected. Single- and two-channel formats only undergo transfer
    /// function conversion.
    ///
    /// A color space is unsupported if it is one of the special color spaces \c cs_data,
    /// \c cs_metadata, or \c cs_legacy, since these do not describe an explicit numerical color
    /// transformation. An explicit color space is unusable if its properties cannot define a
    /// valid transformation. This includes non-finite values, non-positive gamma values, invalid
    /// transfer-function parameters or chromaticities, singular RGB-to-XYZ transformations, and
    /// invalid chromatic adaptation between the white points when \p adapt_white_point is true.
    ///
    /// \param canvas              The canvas whose pixel data is to be converted.
    /// \param old_color_space     The color space in which the pixel data is currently encoded.
    /// \param new_color_space     The color space in which the pixel data is to be encoded.
    /// \param adapt_white_point   Indicates whether to adapt between different white points using
    ///                            Bradford chromatic adaptation.
    /// \return
    ///           -  0: Success.
    ///           - -1: A pointer argument is \c nullptr.
    ///           - -2: An unsupported color space was specified.
    ///           - -3: An unusable color space was specified.
    ///           - -4: The canvas has an invalid pixel type.
    virtual Sint32 convert_color_space(
        ICanvas* canvas,
        const IColor_space* old_color_space,
        const IColor_space* new_color_space,
        bool adapt_white_point = true) const = 0;

    /// Converts a canvas from one color space to another one.
    ///
    /// This overload uses the color space of \p canvas instead of an explicit argument for
    /// the old color space. On success, the color space of \p canvas is set to \p new_color_space.
    ///
    /// Alpha channels are not affected. Single- and two-channel formats only undergo transfer
    /// function conversion.
    ///
    /// \param canvas              The canvas whose pixel data is to be converted.
    /// \param new_color_space     The color space in which the pixel data is to be encoded.
    /// \param adapt_white_point   Indicates whether to adapt between different white points using
    ///                            Bradford chromatic adaptation.
    /// \return
    ///           -  0: Success.
    ///           - -1: A pointer argument is \c nullptr.
    ///           - -2: An unsupported color space was specified.
    ///           - -3: An unusable color space was specified.
    ///           - -4: The canvas has an invalid pixel type.
    ///
    /// \see #convert_color_space(ICanvas*,const IColor_space*,const IColor_space*,bool)const for an
    ///      explanation of unsupported and unusable color spaces.
    virtual Sint32 convert_color_space(
        ICanvas* canvas,
        const IColor_space* new_color_space,
        bool adapt_white_point = true) const = 0;

    /// Converts raw floating-point pixel data from one color space to another one.
    ///
    /// One- and two-channel data only undergo transfer function conversion. Components beyond
    /// \p channels (such as alpha or padding) are not affected.
    ///
    /// \param data                The pixel data to convert. Must contain at least
    ///                            \c count*stride elements.
    /// \param count               The number of pixels in \p data.
    /// \param channels            The number of channels per pixel to convert (between 1 and 3).
    /// \param stride              The distance between consecutive pixels in #mi::Float32 elements.
    ///                            Must be at least \p channels.
    /// \param old_color_space     The color space in which the pixel data is currently encoded.
    /// \param new_color_space     The color space in which the pixel data is to be encoded.
    /// \param adapt_white_point   Indicates whether to adapt between different white points using
    ///                            Bradford chromatic adaptation.
    /// \return
    ///           -  0: Success.
    ///           - -1: A pointer argument is \c nullptr.
    ///           - -2: An unsupported color space was specified.
    ///           - -3: An unusable color space was specified.
    ///           - -5: Invalid channel count or stride.
    ///
    /// \see #convert_color_space(ICanvas*,const IColor_space*,const IColor_space*,bool)const for an
    ///      explanation of unsupported and unusable color spaces.
    virtual Sint32 convert_color_space(
        Float32* data,
        Size count,
        Size channels,
        Size stride,
        const IColor_space* old_color_space,
        const IColor_space* new_color_space,
        bool adapt_white_point = true) const = 0;

    //@}
    /// \name Utility methods for pixel type characteristics
    //@{

    /// Returns the number of components per pixel type.
    ///
    /// For example, for the pixel type "Color" the method returns 4 because it consists of four
    /// components R, G, B, and A. Returns 0 in case of invalid pixel types.
    ///
    /// \see #get_bytes_per_component()
    virtual Uint32 get_components_per_pixel( const char* pixel_type) const = 0;

    /// Returns the number of bytes used per pixel component.
    ///
    /// For example, for the pixel type "Color" the method returns 4 because its components are of
    /// type #mi::Float32 which needs 4 bytes. Returns 0 in case of invalid pixel types.
    ///
    /// \see #get_components_per_pixel()
    virtual Uint32 get_bytes_per_component( const char* pixel_type) const = 0;

    //@}
    /// \name Utility methods for RGBA channels
    //@{

    /// Returns the pixel type of an RGBA channel.
    ///
    /// Invalid pixel type/selector combinations are:
    /// - \p pixel_type is not an RGB or RGBA pixel type
    /// - \p selector is not an RGBA channel selector
    /// - \p selector is \c "A", but \p pixel_type has no alpha channel
    ///
    /// \param pixel_type   The pixel type of the mipmap/canvas/tile.
    /// \param selector     The RGBA channel selector.
    /// \return             Returns \c nullptr for invalid pixel type/selector combinations.
    ///                     Otherwise, returns \c "Sint8" or \c "Float32", depending on
    ///                     \p pixel_type.
    virtual const char* get_pixel_type_for_channel(
        const char* pixel_type, const char* selector) const = 0;

    /// Extracts an RGBA channel from a canvas.
    ///
    /// \param canvas           The canvas to extract a channel from.
    /// \param selector         The RGBA channel selector.
    /// \return                 The extracted channel, or \c nullptr in case of invalid pixel type/
    ///                         channel selector combinations (see #get_pixel_type_for_channel()).
    virtual ICanvas* extract_channel( const ICanvas* canvas, const char* selector) const = 0;

    /// Extracts an RGBA channel from a tile.
    ///
    /// \param tile             The tile to extract a channel from.
    /// \param selector         The RGBA channel selector.
    /// \return                 The extracted channel, or \c nullptr in case of invalid pixel type/
    ///                         channel selector combinations (see #get_pixel_type_for_channel()).
    virtual ITile* extract_channel( const ITile* tile, const char* selector) const = 0;

    //@}

#ifndef MI_SKIP_WITH_MDL_SDK_DOXYGEN
    /// Creates a CUDA canvas with given pixel type, width, height, and layers.
    ///
    /// \see #create_canvas()
    /// \see #mi::neuraylib::IGpu_description::get_cuda_device_id()
    ///
    /// \param cuda_device_id The CUDA ID of the device on which the canvas will reside.
    ///                     Note that this is the CUDA device ID, not the 1-based GPU index
    ///                     used in \if IRAY_API #mi::neuraylib::IRendering_configuration.
    ///                     \else #mi::neuraylib::IDice_configuration. \endif
    /// \param pixel_type   The desired pixel type. See \ref mi_neuray_types for a list of
    ///                     supported pixel types.
    /// \param width        The desired width.
    /// \param height       The desired height.
    /// \param layers       The desired number of layers.
    /// \param gamma        The desired gamma value. The special value 0.0 represents the default
    ///                     gamma which is 1.0 for HDR pixel types and 2.2 for LDR pixel types.
    /// \return             The requested canvas, or \c nullptr in case of invalid parameters or
    ///                     CUDA errors.
#else // MI_SKIP_WITH_MDL_SDK_DOXYGEN
    // Unused.
    //
    // This method exists only for technical reasons (ABI compatibility). Calling it results in
    // unspecified behavior.
#endif // MI_SKIP_WITH_MDL_SDK_DOXYGEN
    virtual ICanvas_cuda* create_canvas_cuda(
        Sint32 cuda_device_id,
        const char* pixel_type,
        Uint32 width,
        Uint32 height,
        Uint32 layers = 1,
        Float32 gamma = 0.0f) const = 0;

    // This method constructs a color space as described by
    // #mi::neuraylib::IImage_api::create_color_space(mi::Float32)const and passes it to
    // the color space-based overload of this method here.
    virtual ICanvas* deprecated_create_canvas(
        const char* pixel_type,
        Uint32 width,
        Uint32 height,
        Uint32 layers,
        bool is_cubemap,
        Float32 gamma) const = 0;

#ifdef MI_NEURAYLIB_DEPRECATED_17_1
    inline ICanvas* create_canvas(
        const char* pixel_type,
        Uint32 width,
        Uint32 height,
        Uint32 layers,
        bool is_cubemap,
        Float32 gamma) const
    {
        return deprecated_create_canvas( pixel_type, width, height, layers, is_cubemap, gamma);
    }
#endif // MI_NEURAYLIB_DEPRECATED_17_1

    // This method constructs color spaces as described by
    // #mi::neuraylib::IImage_api::create_color_space(mi::Float32)const and passes them to
    // the color space-based overload of this method here.
    virtual void MI_NEURAYLIB_DEPRECATED_METHOD_17_1(adjust_gamma)(
        ITile* tile, Float32 old_gamma, Float32 new_gamma) const = 0;

    // This method constructs a color space as described by
    // #mi::neuraylib::IImage_api::create_color_space(mi::Float32)const and passes it to
    // the color space-based overload of this method here.
    virtual void MI_NEURAYLIB_DEPRECATED_METHOD_17_1(adjust_gamma)(
        ICanvas* canvas, Float32 new_gamma) const = 0;
};

/**@}*/ // end group mi_neuray_rendering / mi_neuray_rtmp

} // namespace neuraylib

} // namespace mi

#endif // MI_NEURAYLIB_IIMAGE_API_H

