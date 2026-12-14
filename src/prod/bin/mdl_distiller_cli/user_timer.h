/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file user_timer.h
/// \brief User process timer class.

#pragma once

/// User process timer.
///
class User_timer {
private:
    double      m_elapsed;  // in seconds
    double      m_started;  // in seconds
    int         m_count;    // start-stop cycles
    bool        m_running;

    static bool m_failed;

    /// Returns the user process time in seconds. In case of a failure
    /// of the underlying OS call, it returns 0 and sets m_failed to true.
    double user_process_time() const;

    /// Returns the precision of the timer as the smallest time in seconds
    /// that the timer can measure by dynamically detecting it through polling.
    double compute_precision() const;

public:
    /// Default timer in stopped state.
    User_timer() :
        m_elapsed(0.0), m_started(0.0), m_count(0), m_running(false) {}

    /// Start the timer.
    void   start() {
        m_started = user_process_time();
        m_running = true;
        ++ m_count;
    }

    /// Stop the timer.
    void   stop () {
        double t = user_process_time();
        m_elapsed += (t - m_started);
        m_started = 0.0;
        m_running = false;
    }

    /// Reset the timer to zero time.
    void   reset() {
        m_count  = 0;
        m_elapsed = 0.0;
        if (m_running) {
            m_started = user_process_time();
            ++ m_count;
        } else {
            m_started = 0.0;
        }
    }

    /// Returns if the timer is currently running.
    bool   is_running() const { return m_running; }

    /// Returns time in seconds.
    double time() const {
        if (m_running) {
            double t = user_process_time();
            return m_elapsed + (t - m_started);
        }
        return m_elapsed;
    }

    /// Returns the number of iterations measured, e.g., start-stop cycles.
    int    count() const { return m_count; }

    /// Returns the precision of the timer as the smallest time in seconds
    /// that the timer can measure. Returns -1 is the underlying OS timer fails.
    double precision()  const;

    /// Returns maximum time measurable in seconds.
    double max_time() const;
};

