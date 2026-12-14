/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Header for an implementations of mi::neuraylib::IStream_position.

#ifndef BASE_HAL_DISKDISK_STREAM_POSITION_IMPL_H
#define BASE_HAL_DISKDISK_STREAM_POSITION_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/istream_position.h>

#include <boost/core/noncopyable.hpp>

namespace MI {

namespace DISK {

/// This implementation of mi::neuraylib::IStream_position is used by File_reader_writer_base_impl
/// and Memory_reader_writer_base_impl.
class Stream_position_impl
  : public mi::base::Interface_implement<mi::neuraylib::IStream_position>,
    public boost::noncopyable
{
public:

    /// Constructor
    Stream_position_impl( mi::Sint64 position, bool valid)
      : m_position( position), m_valid( valid) { }

    // public API methods

    bool is_valid() const { return m_valid; }

    // internal methods

    /// Returns the stream position.
    mi::Sint64 get_stream_position() const { return m_position; }

private:

    /// The stream position
    mi::Sint64 m_position;

    /// Indicates whether the stream position is valid
    bool m_valid;
};

} // namespace DISK

} // namespace MI

#endif // BASE_HAL_DISKDISK_STREAM_POSITION_IMPL_H
