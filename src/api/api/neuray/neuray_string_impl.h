/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IString implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_STRING_IMPL_H
#define API_API_NEURAY_NEURAY_STRING_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/istring.h>

#include <string>

#include <boost/core/noncopyable.hpp>

namespace MI {

namespace NEURAY {

/// Convenience implementation of IString.
///
/// Exists for code that wants to do "return new String_impl(...)" without invoking the class
/// factory.
class String_impl : public mi::base::Interface_implement<mi::IString>, public boost::noncopyable
{
public:
    String_impl( const char* str = nullptr) {  set_c_str( str); }
    const char* get_type_name() const { return "String"; }
    const char* get_c_str() const { return m_storage.c_str(); }
    void set_c_str( const char* str) { m_storage = str ? str : ""; }

private:
    std::string m_storage;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_STRING_IMPL_H
