/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IDatabase
 **
 ** Implements the IDatabase interface
 **/

#ifndef API_API_NEURAY_NEURAY_DATABASE_IMPL_H
#define API_API_NEURAY_NEURAY_DATABASE_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/ineuray.h>

#include <boost/core/noncopyable.hpp>

namespace MI {

namespace DB { class Database; }

namespace NEURAY {

class Class_factory;

/// This API component is shared between Neuray_impl and Cluster_impl. It must not use
/// Access_module<DATA::Data_module> or DATA::mod_data directly.
class Database_impl
  : public mi::base::Interface_implement<mi::neuraylib::IDatabase>,
    public boost::noncopyable
{
public:
    /// Constructor of Database_impl
    ///
    /// \param status           The status of the interface this API component belongs to.
    Database_impl( mi::neuraylib::INeuray::Status& status);

    // public API methods

    mi::neuraylib::IScope* get_global_scope() const;

    mi::neuraylib::IScope* create_scope( mi::neuraylib::IScope* parent, mi::Uint8 level, bool temp);

    mi::neuraylib::IScope* create_or_get_named_scope(
        const char* name, mi::neuraylib::IScope* parent, mi::Uint8 privacy_level);

    mi::neuraylib::IScope* get_scope( const char* id) const;

    mi::neuraylib::IScope* get_named_scope( const char* name) const;

    mi::Sint32 remove_scope( const char* id) const;

    void garbage_collection( mi::neuraylib::IDatabase::Garbage_collection_priority priority);

    void lock( mi::Uint32 lock_id);

    mi::Sint32 unlock( mi::Uint32 lock_id);

    // internal methods

    /// Starts this API component.
    ///
    /// The implementation of INeuray::start() calls the #start() method of each API component.
    /// This method performs the API component's specific part of the library start.
    ///
    /// \param database    The database to be used by this API component.
    /// \return            0, in case of success, -1 in case of failure.
    mi::Sint32 start( DB::Database* database);

    /// Shuts down this API component.
    ///
    /// The implementation of INeuray::shutdown() calls the #shutdown() method of each API
    /// component. This method performs the API component's specific part of the library shutdown.
    ///
    /// \return           0, in case of success, -1 in case of failure
    mi::Sint32 shutdown();

private:
    /// The status of the interface this API component belongs to (INeuray/ICluster).
    mi::neuraylib::INeuray::Status& m_status;

    /// The database to be used by this API component.
    DB::Database* m_database;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_DATABASE_IMPL_H
