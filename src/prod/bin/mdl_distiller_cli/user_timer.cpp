/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "user_timer.h"

// Use getrusage if available and std::clock() otherwise.
#include <climits>
#ifdef _POSIX_ARG_MAX // defined for POSIX
#include <unistd.h>
#ifdef _POSIX_VERSION
#ifdef _XOPEN_UNIX // XSI: X/Open System Interfaces Extension
#define GETRUSAGE 1
#endif
#endif
#endif

#ifdef GETRUSAGE
// types, function prototype and constants for the POSIX function
// int getrusage (int who, struct rusage *usage);
#include <sys/resource.h>
#else //  GETRUSAGE //
// used for clock()
#include <ctime>
#endif //  GETRUSAGE //

// For the numerical limits
#include <float.h>


bool User_timer::m_failed = false;

double User_timer::user_process_time() const {
#ifdef GETRUSAGE
    struct rusage usage;
    int ret = getrusage( RUSAGE_SELF, &usage);
    if ( ret == 0) {
        return double( usage.ru_utime.tv_sec)               // seconds
             + double( usage.ru_utime.tv_usec) / 1000000.0; // microseconds
    }
#else // __GETRUSAGE //
    std::clock_t clk = std::clock();
    if ( clk != (std::clock_t)-1) {
        return double(clk) / CLOCKS_PER_SEC;
    }
#endif // __GETRUSAGE //
    m_failed = true;
    return 0.0;
}

double User_timer::compute_precision() const {
    double min_res = DBL_MAX;
    for ( int i = 0; i < 5; ++i) {
        double current = user_process_time();
        if ( m_failed)
            return -1.0;
        double next    = user_process_time();
        while ( current >= next) { // poll timer until it increases
            next = user_process_time();
            if ( m_failed)
                return -1.0;
        }
        // minimum timing of all runs.
        if ( min_res > next - current)
            min_res = next - current;
    }
    return min_res;
}

double User_timer::precision() const {
    static double prec = compute_precision();
    return prec;
}

double User_timer::max_time() const {
#ifdef __GETRUSAGE
    return DBL_MAX;
#else // __GETRUSAGE //
    return 2146.0;
#endif // __GETRUSAGE //
}
