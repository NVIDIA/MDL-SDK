/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief      STL ostream interface for neuray's logging facilities

#ifndef BASE_LIB_LOG_I_LOG_STREAM_H
#define BASE_LIB_LOG_I_LOG_STREAM_H

#include "i_log_logger.h"

#include <base/system/main/i_module_id.h>

namespace MI {

namespace LOG {

namespace MESSAGE {

namespace DETAIL {

class Base : public mi::base::Log_stream
{
public:
    Base(
            SYSTEM::Module_id mid,
            LOG::ILogger::Category cid,
            mi::base::Message_severity sev,
            const mi::base::Message_details& det)
    : Log_stream(nullptr,"",sev,det)
    , m_module{mid}
    , m_category{cid}
    {}

    ~Base()
    {
        flush();
    }

private:
    SYSTEM::Module_id           m_module;
    LOG::ILogger::Category      m_category;

    void message(
            mi::base::Message_severity level,
            const char*,
            const mi::base::Message_details& details,
            const char* message) const override
    {
        switch (level) {
            case mi::base::MESSAGE_SEVERITY_FATAL:
                return LOG::mod_log->fatal(m_module,m_category,details,"%s",message);
            case mi::base::MESSAGE_SEVERITY_ERROR:
                return LOG::mod_log->error(m_module,m_category,details,"%s",message);
            case mi::base::MESSAGE_SEVERITY_WARNING:
                return LOG::mod_log->warning(m_module,m_category,details,"%s",message);
            case mi::base::MESSAGE_SEVERITY_INFO:
                return LOG::mod_log->info(m_module,m_category,details,"%s",message);
            case mi::base::MESSAGE_SEVERITY_VERBOSE:
                return LOG::mod_log->vstat(m_module,m_category,details,"%s",message);
            case mi::base::MESSAGE_SEVERITY_DEBUG:
            default:
                return LOG::mod_log->debug(m_module,m_category,details,"%s",message);
        }
    }
};


template <mi::base::Message_severity S>
struct Base_t : public Base
{
    using Stream = Base_t<S>;

    Base_t(
            SYSTEM::Module_id mid,
            LOG::ILogger::Category cid,
            const mi::base::Message_details& det={})
    : Base(mid,cid,S,det)
    {}
};

}

// mapping as per log_utilities.cpp
using Fatal = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_FATAL>;
using Error = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_ERROR>;
using Warning = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_WARNING>;
using Info = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_INFO>;
using Progress = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_INFO>;
using Debug = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_DEBUG>;
using Stat = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_VERBOSE>;
using Vdebug = DETAIL::Base_t<mi::base::MESSAGE_SEVERITY_DEBUG>;


} // namespace MESSAGE

} // namespace LOG

} // namespace MI

#endif // BASE_LIB_LOG_I_LOG_STREAM_H
