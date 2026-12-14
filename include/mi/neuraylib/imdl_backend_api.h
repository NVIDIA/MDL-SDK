/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief API component for MDL backend related operations.

#ifndef MI_NEURAYLIB_IMDL_BACKEND_API_H
#define MI_NEURAYLIB_IMDL_BACKEND_API_H

#include <mi/base/interface_declare.h>
#include <mi/neuraylib/version.h> // for MI_NEURAYLIB_DEPRECATED_ENUM_VALUE

namespace mi {

namespace neuraylib {

class IMdl_backend;

/** \defgroup mi_neuray_mdl_compiler MDL compiler
    \ingroup mi_neuray

    This module contains the \neurayAdjectiveName API components representing the MDL compiler,
    its backends and the generated target code.

    \if MDL_SDK_API
      The MDL compiler can be obtained from #mi::neuraylib::INeuray::get_api_component().
    \endif
    The backends can be obtained via the MDL backend API from
    #mi::neuraylib::IMdl_backend_api::get_backend().
*/

/** \addtogroup mi_neuray_mdl_misc
@{
*/


/// Possible kinds of distribution function data.
enum Df_data_kind : Uint32 {
    DFK_NONE,
    DFK_INVALID,
    DFK_SIMPLE_GLOSSY_MULTISCATTER,
    DFK_BACKSCATTERING_GLOSSY_MULTISCATTER,
    DFK_BECKMANN_SMITH_MULTISCATTER,
    DFK_BECKMANN_VC_MULTISCATTER,
    DFK_GGX_SMITH_MULTISCATTER,
    DFK_GGX_VC_MULTISCATTER,
    DFK_WARD_GEISLER_MORODER_MULTISCATTER,
    DFK_SHEEN_MULTISCATTER,
    DFK_MICROFLAKE_SHEEN_GENERAL,
    DFK_MICROFLAKE_SHEEN_MULTISCATTER
    MI_NEURAYLIB_DEPRECATED_ENUM_VALUE(DFK_FORCE_32_BIT, 0xffffffffU)
};

/// This interface can be used to obtain the MDL backends.
class IMdl_backend_api : public
    mi::base::Interface_declare<0x425559dd,0xbf91,0x459a,0xaa,0xaf,0xc3,0x14,0x8a,0x5a,0x2f,0x99>
{
public:

    /// Currently available MDL backends.
    enum Mdl_backend_kind : Uint32 {
        MB_CUDA_PTX,   ///< Generate CUDA PTX code.
        MB_LLVM_IR,    ///< Generate LLVM IR (LLVM 12.0 compatible).
        MB_GLSL,       ///< Generate GLSL code.
        MB_NATIVE,     ///< Generate native code.
        MB_HLSL        ///< Generate HLSL code.
        MI_NEURAYLIB_DEPRECATED_ENUM_VALUE(MB_FORCE_32_BIT, 0xffffffffU)
    };

    /// Returns an MDL backend generator.
    ///
    /// \param kind              The desired backend generator.
    /// \return                  The backend generator, or \c nullptr if the requested backend is
    ///                          not available.
    virtual IMdl_backend* get_backend(Mdl_backend_kind kind) = 0;

    //@}

    /// Returns the distribution function data of the texture identified by \p kind.
    ///
    /// \param kind             The kind of the distribution function data texture.
    /// \param [out] rx         The resolution of the texture in x.
    /// \param [out] ry         The resolution of the texture in y.
    /// \param [out] rz         The resolution of the texture in z.
    /// \param [out] pixel_type The pixel type of the data elements. Possible values are
    ///                         \c "Float32" and \c "Float32<3>". See \ref mi_neuray_types for a
    ///                         list of pixel types in general.
    /// \return                 A pointer to the texture data or \c nullptr, if \p kind does not
    ///                         correspond to a distribution function data texture.
    virtual const Float32* get_df_data_texture(
        Df_data_kind kind,
        Size& rx,
        Size& ry,
        Size& rz,
        const char*& pixel_type) const = 0;
};

/**@}*/ // end group mi_neuray_mdl_misc

} // namespace neuraylib

} // namespace mi

#endif // MI_NEURAYLIB_IMDL_BACKEND_API_H
