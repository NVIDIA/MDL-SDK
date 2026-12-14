/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the Db_element_tracker.
 **/

#include "pch.h"

#include "neuray_db_element_tracker.h"

#include "neuray_class_factory.h"
#include "neuray_db_element_impl.h"

#include <sstream>
#include <mi/base/handle.h>
#include <base/data/db/i_db_element.h>
#include <base/data/db/i_db_info.h>
#include <base/data/db/i_db_transaction.h>
#include <base/lib/log/i_log_assert.h>


using namespace std::string_literals;

namespace MI {

namespace NEURAY {

Db_element_tracker::Db_element_tracker()
  : m_initialized( false)
{
}

Db_element_tracker::~Db_element_tracker()
{
    ASSERT( M_NEURAY_API, m_elements.empty());
}

void Db_element_tracker::add_element( const Db_element_impl_base* db_element)
{
    mi::base::Lock::Block block(&m_lock);

    // Note: we store a pointer to a reference-counted object without calling retain() here.
    // This is not a problem since this method will only be called from the constructor of that
    // object (and the corresponding method from the destructor of that object).
    //
    // Reference counting as usual is not possible since that would increase the reference count,
    // and the object would never go out of scope.
    m_elements.insert( db_element);
}

void Db_element_tracker::remove_element( const Db_element_impl_base* db_element)
{
    // Note: we remove a pointer to reference-counted object without calling release() here.
    // This is not a problem since this method will only be called from the destructor of that
    // object (and the corresponding method from the constructor of that object).
    //
    // Reference counting as usual is not possible since that would increase the reference count,
    // and the object would never go out of scope.
    mi::base::Lock::Block block( &m_lock);
    m_elements.erase( db_element);
}


} // namespace NEURAY

} // namespace MI

