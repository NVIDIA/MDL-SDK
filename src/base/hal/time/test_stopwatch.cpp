/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

/// \file
/// \brief Stopwatch test

#include "pch.h"

#include "time_stopwatch.h"

#include <base/system/test/i_test_auto_case.h>

using namespace MI::TIME;

void spend_time()
{
    // Use volatile here to avoid optimizing out the loop.
    volatile mi::Sint32 count = 0;
    for( int i = 0; i < 500'000'000; ++i)
        count = 2 * (count - 1) - count + 3;
}

MI_TEST_AUTO_FUNCTION( test_stopwatch )
{
    Stopwatch sw0;
    sw0.start();
    spend_time();
    sw0.stop();
    MI_CHECK( sw0.elapsed() > 0.0);

    Stopwatch sw1;
    {
        Stopwatch::Scoped_run timer(sw1);
        spend_time();
    }
    MI_CHECK( sw1.elapsed() > 0.0);
}
