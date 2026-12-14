/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IBsdf_measurement implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_BSDF_MEASUREMENT_IMPL_H
#define API_API_NEURAY_NEURAY_BSDF_MEASUREMENT_IMPL_H

#include <mi/neuraylib/ibsdf_measurement.h>

#include <string>

#include <base/data/idata/i_idata_string_cache.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

namespace MI {

namespace BSDFM { class Bsdf_measurement; }

namespace NEURAY {

class Bsdf_measurement_impl
  : public Attribute_set_impl<Db_element_impl<mi::neuraylib::IBsdf_measurement,
                                              BSDFM::Bsdf_measurement> >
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

    mi::Sint32 reset_file( const char* filename);

    mi::Sint32 reset_reader( mi::neuraylib::IReader* reader);

    const char* get_filename() const;

    const char* get_original_filename() const;

    bool is_loaded() const;

    mi::Sint32 set_reflection( const mi::neuraylib::IBsdf_isotropic_data* bsdf_data);

    const mi::base::IInterface* get_reflection() const;

    mi::Sint32 set_transmission( const mi::neuraylib::IBsdf_isotropic_data* bsdf_data);

    const mi::base::IInterface* get_transmission() const;

private:

    mutable IDATA::String_cache m_string_cache;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_BSDF_MEASUREMENT_IMPL_H
