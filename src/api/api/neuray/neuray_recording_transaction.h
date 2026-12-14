/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the Recording_transaction implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_RECORDING_TRANSACTION_H
#define API_API_NEURAY_NEURAY_RECORDING_TRANSACTION_H

#include <base/data/db/i_db_transaction_wrapper.h>

#include <vector>

namespace MI {

namespace NEURAY {

/// Wraps a DB::Transaction to record the tags of all stored elements.
///
/// All store() methods are intercepted to record the tag of the stored element. The vector
/// of all tags stored so far can be obtained via #get_stored_tags().
class Recording_transaction : public DB::Transaction_wrapper
{
public:

    // public API methods

    // (none)

    // internal methods

    /// Constructor
    ///
    /// \param db_transaction   The wrapped transaction
    Recording_transaction( DB::Transaction* db_transaction);

    /// Obtains the stored tags
    const std::vector<DB::Tag>& get_stored_tags() const;

    // re-implemented methods from DB::Transaction_wrapper

    DB::Info* edit_element( DB::Tag tag);

    DB::Tag store(
        DB::Element_base* element,
        const char* name,
        DB::Privacy_level privacy_level,
        DB::Privacy_level store_level);

    void store(
        DB::Tag tag,
        DB::Element_base* element,
        const char* name,
        DB::Privacy_level privacy_level,
        DB::Journal_type journal_type,
        DB::Privacy_level store_level);

    DB::Tag store_for_reference_counting(
        DB::Element_base* element,
        const char* name,
        DB::Privacy_level privacy_level,
        DB::Privacy_level store_level);

    void store_for_reference_counting(
        DB::Tag tag,
        DB::Element_base* element,
        const char* name,
        DB::Privacy_level privacy_level,
        DB::Journal_type journal_type,
        DB::Privacy_level store_level);

    bool remove(
        DB::Tag tag,
        bool remove_local_copy = false);

private:
    /// Stores the recorded tags
    std::vector<DB::Tag> m_tags;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_RECORDING_TRANSACTION_H
