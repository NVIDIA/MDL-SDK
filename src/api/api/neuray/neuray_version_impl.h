/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IVersion
 **
 ** Implements the IVersion interface
 **/

#ifndef API_API_NEURAY_NEURAY_VERSION_IMPL_H
#define API_API_NEURAY_NEURAY_VERSION_IMPL_H

#include <mi/neuraylib/iversion.h>
#include <mi/base/interface_implement.h>

#include <string>

namespace MI {

namespace NEURAY {

class Version_impl
  : public mi::base::Interface_implement<mi::neuraylib::IVersion>
{
public:
    /// Constructor of Version_impl
    ///
    Version_impl();

    // public API methods

    const char* get_product_name() const;

    const char* get_product_version() const;

    const char* get_build_number() const;

    const char* get_build_date() const;

    const char* get_build_platform() const;

    const char* get_string() const;

    mi::base::Uuid get_neuray_iid() const;

private:

    std::string m_version;
    std::string m_stripped_platform;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_VERSION_IMPL_H
