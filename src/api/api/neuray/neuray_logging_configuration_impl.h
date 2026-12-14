/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the ILogging_configuration implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_LOGGING_CONFIGURATION_IMPL_H
#define API_API_NEURAY_NEURAY_LOGGING_CONFIGURATION_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/base/lock.h>
#include <mi/neuraylib/ilogging_configuration.h>

#include <boost/core/noncopyable.hpp>
#include <base/system/main/access_module.h>

namespace mi { namespace base { class ILogger; } }

namespace MI {

namespace LOG { class Log_module; }
namespace MEM { class Mem_module; }

namespace NEURAY {

class Neuray_impl;
class Receiving_logger;

class Logging_configuration_impl
  : public mi::base::Interface_implement<mi::neuraylib::ILogging_configuration>,
    public boost::noncopyable
{
public:
    /// Construction of Logging_configuration_impl
    ///
    /// \param neuray_impl      The neuray instance which contains this Logging_configuration_impl
    Logging_configuration_impl( Neuray_impl* neuray_impl);

    /// Destructor of Logging_configuration_impl
    ~Logging_configuration_impl();

    // public API methods

    void set_receiving_logger( mi::base::ILogger* logger);

    mi::base::ILogger* get_receiving_logger() const;

    mi::base::ILogger* get_forwarding_logger() const;

    mi::Sint32 set_log_level( mi::base::Message_severity level);

    mi::base::Message_severity get_log_level() const;

    mi::Sint32 set_log_level_by_category( const char* category, mi::base::Message_severity level);

    mi::base::Message_severity get_log_level_by_category( const char* category) const;

    void set_log_prefix( mi::Uint32 prefix);

    mi::Uint32 get_log_prefix() const;

    mi::Sint32 set_log_priority( mi::Sint32 priority);

    mi::Sint32 get_log_priority() const;

    mi::Sint32 set_log_locally( bool value);

    bool get_log_locally() const;

    // internal methods

private:

    /// Pointer to Neuray_impl.
    Neuray_impl* m_neuray_impl;

    /// The LOG module.
    SYSTEM::Access_module<LOG::Log_module> m_log_module;

    /// The MEM module.
    ///
    /// Not really used here, just to make sure it remains initialized.
    SYSTEM::Access_module<MEM::Mem_module> m_mem_module;

    /// The lock for m_forwarding_logger, m_receiving_logger, and m_internal_receiving_logger.
    mutable mi::base::Lock m_lock;

    /// The (external) forwarding logger. Needs to be protected by m_lock.
    mi::base::Handle<mi::base::ILogger> m_forwarding_logger;

    /// The (external) receiving logger. Needs to be protected by m_lock.
    mi::base::Handle<mi::base::ILogger> m_receiving_logger;

    /// The (internal) receiving logger (Log_target adaptor). Needs to be protected by m_lock.
    Receiving_logger* m_internal_receiving_logger;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_LOGGING_CONFIGURATION_IMPL_H
