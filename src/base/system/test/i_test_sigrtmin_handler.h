/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief Exposes MI::TEST::install_sigrtmin_handler() which (on Linux) installs a signal handler
///        that ignores RTMIN signals.
   
#ifndef BASE_SYSTEM_TEST_SIGRTMIN_HANDLER_H
#define BASE_SYSTEM_TEST_SIGRTMIN_HANDLER_H

#include <mi/base/config.h>
#ifdef MI_PLATFORM_LINUX
#define MI_INSTALL_RTMIN_HANDLER
#endif

#ifdef MI_INSTALL_RTMIN_HANDLER
#include <stdio.h>
#include <signal.h>
#include <sys/types.h>
#include <unistd.h>
#endif // MI_INSTALL_RTMIN_HANDLER

namespace MI {

namespace TEST {

#ifdef MI_INSTALL_RTMIN_HANDLER
void sigrtmin_handler (int /*id*/, siginfo_t* info, void* /*context*/)
{
    fprintf (stderr, "Received signal %d from process %d (own PID is %d).\n",
        info->si_signo, info->si_pid, getpid());
}
#endif // MI_INSTALL_RTMIN_HANDLER

void install_sigrtmin_handler()
{
#ifdef MI_INSTALL_RTMIN_HANDLER
    struct sigaction sa;  
    sa.sa_sigaction = sigrtmin_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset (&sa.sa_mask);
    sa.sa_restorer = 0;
    sigaction (SIGRTMIN, &sa, 0);
#endif // MI_INSTALL_RTMIN_HANDLER
}

} // namespace TEST

} // namespace MI

#endif // BASE_SYSTEM_TEST_SIGRTMIN_HANDLER_H
