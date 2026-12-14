/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief Color space interface.

#ifndef MI_NEURAYLIB_ICOLOR_SPACE_H
#define MI_NEURAYLIB_ICOLOR_SPACE_H

#include <mi/base/interface_declare.h>
#include <mi/neuraylib/vector_typedefs.h>

namespace mi {

namespace neuraylib {

/** \if IRAY_API \addtogroup mi_neuray_rendering
    \elseif MDL_SDK_API \addtogroup mi_neuray_mdl_sdk_misc
    \elseif DICE_API \addtogroup mi_neuray_rtmp
    \endif
@{
*/

/// This interface represents a color space.
///
/// See [\ref ASWFCI] for the recommended color spaces, transfer functions, chromatic adaptation,
/// and further references. See [\ref ICC122] for the linearized Bradford transformation.
///
/// \ifnot DICE_API See [\ref MDLLS] for color space support in MDL, and the list of color spaces
/// from the builtin \c "::color_space" module. There are three special color spaces that are
/// encoded in \neurayProductName as follows:
/// - \c cs_data: all properties, including gamma, are set to 0.0f,
/// - \c cs_metadata: all properties are set to 0.0f, except for gamma which is set to -1.0f, and
/// - \c cs_legacy: all properties are set to 0.0f, except for gamma which is set to -2.0f.
/// \endif
class IColor_space : public
    base::Interface_declare<0x4db0f991,0x9e00,0x4b6a,0xb8,0x53,0x40,0x9b,0x8a,0x17,0x33,0x90>
{
public:
    /// Returns the red primary chromaticity.
    virtual Float32_2_struct get_red_primary() const = 0;

    /// Sets the red primary chromaticity.
    virtual void set_red_primary( const Float32_2_struct& value) = 0;

    /// Returns the green primary chromaticity.
    virtual Float32_2_struct get_green_primary() const = 0;

    /// Sets the green primary chromaticity.
    virtual void set_green_primary( const Float32_2_struct& value) = 0;

    /// Returns the blue primary chromaticity.
    virtual Float32_2_struct get_blue_primary() const = 0;

    /// Sets the blue primary chromaticity.
    virtual void set_blue_primary( const Float32_2_struct& value) = 0;

    /// Returns the normalization white point chromaticity used for the RGB-to-XYZ matrix.
    virtual Float32_2_struct get_white_point() const = 0;

    /// Sets the normalization white point chromaticity.
    ///
    /// This does not change the adaptation white point.
    virtual void set_white_point( const Float32_2_struct& value) = 0;

    /// Returns the gamma value.
    virtual Float32 get_gamma() const = 0;

    /// Sets the gamma value.
    virtual void set_gamma( Float32 value) = 0;

    /// Returns the additive bias of the non-linear transfer-curve section.
    ///
    /// For sRGB this value is 0.055f. A value of 0.0f selects a pure power curve.
    virtual Float32 get_linear_bias() const = 0;

    /// Sets the additive bias of the non-linear transfer-curve section.
    ///
    /// For sRGB this value is 0.055f. A value of 0.0f selects a pure power curve.
    virtual void set_linear_bias( Float32 value) = 0;

    /// Returns the adaptation white point chromaticity used for chromatic adaptation.
    ///
    /// For most color spaces, the adaptation white point is equal to the normalization white point.
    /// A notable exception is \c cs_lin_ciexyzd65.
    virtual Float32_2_struct get_adaptation_white_point() const = 0;

    /// Sets the adaptation white point chromaticity.
    ///
    /// This does not change the normalization white point.
    virtual void set_adaptation_white_point( const Float32_2_struct& value) = 0;

    /// Returns the optional origin identifier, or \c nullptr if it is not set.
    ///
    /// \note The origin identifier serves as a human readable hint. It is not a property of
    ///       the color space and the interface does not guarantee that the origin identifier
    ///       matches the properties. The origin identifier is ignored for comparisons and hashing.
    virtual const char* get_origin_identifier() const = 0;

    /// Sets the optional origin identifier.
    ///
    /// \ifnot DICE_API If the interface is used in the context of MDL, then it is strongly
    /// recommended to use only fully-qualified MDL names of actual color space constants. \endif
    ///
    /// Passing \c nullptr clears the origin identifier.
    virtual void set_origin_identifier( const char* value) = 0;
};

/**@}*/

} // namespace neuraylib

} // namespace mi

#endif // MI_NEURAYLIB_ICOLOR_SPACE_H
