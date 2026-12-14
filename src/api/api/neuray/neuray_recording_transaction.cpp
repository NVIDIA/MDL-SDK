/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the Recording_transaction implementation.
 **/

#include "pch.h"

#include "neuray_recording_transaction.h"

namespace MI {

namespace NEURAY {

Recording_transaction::Recording_transaction( DB::Transaction* db_transaction)
  : Transaction_wrapper( db_transaction)
{
}

const std::vector<DB::Tag>& Recording_transaction::get_stored_tags() const
{
    return m_tags;
}

DB::Info* Recording_transaction::edit_element( DB::Tag tag)
{
    m_tags.push_back( tag);
    return m_transaction->edit_element( tag);
}

DB::Tag Recording_transaction::store(
    DB::Element_base* element,
    const char* name,
    DB::Privacy_level privacy_level,
    DB::Privacy_level store_level)
{
    DB::Tag tag = m_transaction->store( element, name, privacy_level, store_level);
    m_tags.push_back( tag);
    return tag;
}

void Recording_transaction::store(
    DB::Tag tag,
    DB::Element_base* element,
    const char* name,
    DB::Privacy_level privacy_level,
    DB::Journal_type journal_type,
    DB::Privacy_level store_level)
{
    m_transaction->store( tag, element, name, privacy_level, journal_type, store_level);
    m_tags.push_back( tag);
}

DB::Tag Recording_transaction::store_for_reference_counting(
    DB::Element_base* element,
    const char* name,
    DB::Privacy_level privacy_level,
    DB::Privacy_level store_level)
{
    DB::Tag tag = m_transaction->store_for_reference_counting(
        element, name, privacy_level, store_level);
    m_tags.push_back( tag);
    return tag;
}

void Recording_transaction::store_for_reference_counting(
    DB::Tag tag,
    DB::Element_base* element,
    const char* name,
    DB::Privacy_level privacy_level,
    DB::Journal_type journal_type,
    DB::Privacy_level store_level)
{
    m_transaction->store_for_reference_counting(
        tag, element, name, privacy_level, journal_type, store_level);
    m_tags.push_back( tag);
}

bool Recording_transaction::remove(
    DB::Tag tag,
    bool remove_local_copy)
{
    bool result = m_transaction->remove( tag, remove_local_copy);
    if( !result || remove_local_copy)
        return result;

    for( auto it = m_tags.begin(); it != m_tags.end(); ) {
        if( tag == *it)
          it = m_tags.erase( it);
        else
          ++it;
    }

    return result;
}

} // namespace NEURAY

} // namespace MI
