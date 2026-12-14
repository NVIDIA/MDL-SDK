/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DB_I_DB_INFO_H
#define BASE_DATA_DB_I_DB_INFO_H

#include <boost/core/noncopyable.hpp>

#include "i_db_scope.h"
#include "i_db_tag.h"
#include "i_db_transaction_id.h"

namespace MI {

namespace SCHED { class Job_base; }

namespace DB {

class Element_base;

/// Metadata that the database stores with each element or job.
class Info : private boost::noncopyable
{
public:
    /// Pins the info, i.e., increments its reference count.
    virtual void pin() = 0;

    /// Unpins the info, i.e., decrements its reference count.
    virtual void unpin() = 0;

    /// Indicates whether this info holds a job or an element.
    virtual bool get_is_job() const = 0;

    /// Returns the element held by this info.
    ///
    /// Returns \c nullptr if the info holds a job that has not yet been executed, or if the element
    /// is still serialized.
    virtual Element_base* get_element() const = 0;

    /// Returns the job held by this info.
    ///
    /// Returns \c nullptr if the info does not hold a job, or if the job is still serialized.
    virtual SCHED::Job_base* get_job() const = 0;

    /// Returns the tag.
    virtual Tag get_tag() const = 0;

    /// Returns the ID of the corresponding scope.
    virtual Scope_id get_scope_id() const = 0;

    /// Returns the ID of the creating transaction.
    virtual Transaction_id get_transaction_id() const = 0;

    /// Returns the version of the tag in the creating transaction.
    virtual mi::Uint32 get_version() const = 0;

    /// Returns the privacy level.
    virtual Privacy_level get_privacy_level() const = 0;

    /// Returns the name associated with the tag (or \c nullptr).
    virtual const char* get_name() const = 0;
};

/// Used by the Boost intrusive pointer to Info.
inline void intrusive_ptr_add_ref( Info* info)
{
    info->pin();
}

/// Used by the Boost intrusive pointer to Info.
inline void intrusive_ptr_release( Info* info)
{
    info->unpin();
}

} // namespace DB

} // namespace MI

#endif // BASE_DATA_DB_I_DB_INFO_H
