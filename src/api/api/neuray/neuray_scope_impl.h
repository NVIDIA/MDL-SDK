/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IScope
 **
 ** Implementation of IScope
 **/

#ifndef API_API_NEURAY_NEURAY_SCOPE_IMPL_H
#define API_API_NEURAY_NEURAY_SCOPE_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/lock.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/iscope.h>

#include <string>
#include <base/data/db/i_db_scope.h>
#include <boost/core/noncopyable.hpp>

namespace MI {

namespace DB { class Transaction; }

namespace NEURAY {

class Class_factory;

class Scope_impl
  : public mi::base::Interface_implement<mi::neuraylib::IScope>,
    public boost::noncopyable
{
public:
    /// Constructs a Scope_impl
    Scope_impl( DB::Scope* scope, const Class_factory* class_factory);

    /// Destructs a Scope_impl
    ~Scope_impl();

    // public API methods

    mi::neuraylib::ITransaction* create_transaction();

    const char* get_id() const;

    const char* get_name() const;

    mi::Uint8 get_privacy_level() const;

    DB::Scope* get_scope() const;

    mi::neuraylib::IScope* get_parent() const;

    // internal methods

private:
    /// The wrapped scope.
    DB::Scope* m_scope;

    /// The scope name. Cached here for methods with const char* return value.
    std::string m_name;

    /// The scope ID. Cached here for methods with const char* return value.
    std::string m_id;

    /// Pointer to the class factory.
    const Class_factory* m_class_factory;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_SCOPE_IMPL_H
