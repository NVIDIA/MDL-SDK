/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the ILightprofile implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_LIGHTPROFILE_IMPL_H
#define API_API_NEURAY_NEURAY_LIGHTPROFILE_IMPL_H

#include <mi/neuraylib/ilightprofile.h>

#include <string>

#include <base/data/idata/i_idata_string_cache.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

namespace MI {

namespace LIGHTPROFILE { class Lightprofile; }

namespace NEURAY {

class Lightprofile_impl
  : public Attribute_set_impl<Db_element_impl<mi::neuraylib::ILightprofile,
                                              LIGHTPROFILE::Lightprofile> >
{
public:

    static DB::Element_base* create_db_element(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    static mi::base::IInterface* create_api_class(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    // public API methods

    mi::neuraylib::Element_type get_element_type() const;

    mi::Sint32 reset_file(
        const char* filename,
        mi::Uint32 resolution_phi,
        mi::Uint32 resolution_theta,
        mi::neuraylib::Lightprofile_degree degree,
        mi::Uint32 flags);

    mi::Sint32 reset_reader(
        mi::neuraylib::IReader* reader,
        mi::Uint32 resolution_phi,
        mi::Uint32 resolution_theta,
        mi::neuraylib::Lightprofile_degree degree,
        mi::Uint32 flags);

    const char* get_filename() const;

    const char* get_original_filename() const;

    bool is_loaded() const;

    mi::Uint32 get_resolution_phi() const;

    mi::Uint32 get_resolution_theta() const;

    mi::neuraylib::Lightprofile_degree get_degree() const;

    mi::Uint32 get_flags() const;

    mi::Float32 get_phi( mi::Uint32 index) const;

    mi::Float32 get_theta( mi::Uint32 index) const;

    mi::Float32 get_data( mi::Uint32 index_phi, mi::Uint32 index_theta) const;

    const mi::Float32* get_data() const;

    mi::Float64 get_candela_multiplier() const;

    mi::Float32 sample( mi::Float32 phi, mi::Float32 theta, bool candela) const;

private:

    mutable IDATA::String_cache m_string_cache;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_LIGHTPROFILE_IMPL_H
