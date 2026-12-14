/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Declare the log target interface for the logging.
///
/// This declares the interface for implementors of log targets in neuray.

#ifndef BASE_LIB_LOG_I_LOG_TARGET_H
#define BASE_LIB_LOG_I_LOG_TARGET_H

#include "i_log_logger.h"

namespace MI {

namespace LOG {

/// Abstract interface for log targets.
///
/// Different log targets can be used to output log messages to stderr, or to forward them to remote
/// hosts.
class ILog_target
{
public:
    /// Destructor
    virtual ~ILog_target() { }

    /// Log a message to the log target.
    ///
    /// The decision that the log message must be forwarded to that target has already been taken by
    /// the log module. The return value indicates, if the target could forward the message or not.
    /// Note that in some cases this does not imply that the log message reached its final
    /// destination, though.
    ///
    /// \param mod       The module ID string.
    /// \param cat       The category of the log message.
    /// \param sev       The severity of the log messsage.
    /// \param pfx       The prefix of the log messsage including a final colon and space (if not
    ///                  empty).
    /// \param msg       The log message itself.
    /// \param handled   Indicates whether the message was already handled.
    /// \return          \c true iff the message was handled
    virtual bool message(
        const char* mod,
        ILogger::Category cat,
        ILogger::Severity sev,
        const mi::base::Message_details&,
        const char* pfx,
        const char* msg) = 0;
};

} // namespace LOG

} // namespace MI

#endif // BASE_LIB_LOG_I_LOG_TARGET_H
