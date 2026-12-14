/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the Db_element_tracker.
 **/

#ifndef API_API_NEURAY_NEURAY_DB_ELEMENT_TRACKER_H
#define API_API_NEURAY_NEURAY_DB_ELEMENT_TRACKER_H

#include "i_neuray_db_element.h"

#include <mi/base/lock.h>

#include <set>
#include <string>


namespace MI { namespace HTTP { class Connection; } }

namespace MI {

namespace NEURAY {

class Db_element_impl_base;

/// The tracker can be used to monitor DB elements in use by the API. The constructor and
/// destructor of Db_element_impl record these events with the tracker. The tracker installs a
/// callback for the admin HTTP server to dump all DB elements currently in use by the API.
class Db_element_tracker {

public:
    /// Constructor.
    Db_element_tracker();

    /// Destructor.
    ~Db_element_tracker();

    /// Record the construction of (an API class for) a DB element.
    ///
    /// The first invocation of this method also installs the callback handler for the admin HTTP
    /// server.
    void add_element( const Db_element_impl_base* db_element);

    /// Record the destruction of (an API class for) a DB element.
    void remove_element( const Db_element_impl_base* db_element);

    /// Returns a string representation of the element state.
    static std::string state_to_string( Db_element_state state);

    /// Returns a string representation of the journal flags.
    static std::string flags_to_string( DB::Journal_type flags);

private:


    /// Indicates whether the callback has already been installed.
    bool m_initialized;

    /// Contains the DB elements currently in use by the API.
    std::set<const Db_element_impl_base*> m_elements;

    /// Lock for the set above.
    mi::base::Lock m_lock;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_DB_ELEMENT_TRACKER_H

