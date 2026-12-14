/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DBLIGHT_I_DBLIGHT_H
#define BASE_DATA_DBLIGHT_I_DBLIGHT_H

#include <mi/base/types.h>

namespace MI {

namespace DB { class Database; }
namespace SERIAL { class Deserialization_manager; }
namespace THREAD_POOL { class Thread_pool; }

namespace DBLIGHT {

// External interface.

/// Creates an instance of the database.
///
/// The instances are independent, except for the statistics which are shared by all instances
/// (but statistics are disabled by default, see DBLIGHT_ENABLE_STATISTICS).
///
/// \param thread_pool               The thread pool to use, or \c nullptr to use an independent
///                                  thread pool instance.
/// \param deserialization_manager   The deserialization manager to use, or \c nullptr to use an
///                                  independent deserialization manager.
/// \param enable_journal            Indicates whether to enable the journal. Maintaining the
///                                  journal requires memory and time.
/// \param initial_tag               The first tag to allocate (configurable for testing purposes).
/// \param initial_transaction_id    The first transaction ID to allocate (configurable for testing
///                                  purposes).
DB::Database* factory(
    THREAD_POOL::Thread_pool* thread_pool,
    SERIAL::Deserialization_manager* deserialization_manager,
    bool enable_journal,
    mi::Uint32 initial_tag = 1,
    mi::Uint32 initial_transaction_id = 0);

} // namespace DBLIGHT

} // namespace MI

#endif // BASE_DATA_DBLIGHT_I_DBLIGHT_H
