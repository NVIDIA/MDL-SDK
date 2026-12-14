/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief regression test public/mi/base components
///
/// See \ref mi_base_threads.
///

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>

#include <mi/base/lock.h>

using mi::base::Lock;
using mi::base::Recursive_lock;

#if 0 // methods on Lock are not public
MI_TEST_AUTO_FUNCTION( test_lock )
{
    {
        // lock() on unlocked lock
        Lock lock;
        lock.lock();
        lock.unlock();
    }

#if 0 // causes dead lock / aborts the process
    {
        // lock() on locked lock
        Lock lock;
        lock.lock();
        lock.lock();
    }
#endif

    {
        // try_lock() on unlocked lock
        Lock lock;
        bool success = lock.try_lock();
        MI_CHECK( success);
        lock.unlock();
    }

    {
        // try_lock() on locked lock
        Lock lock;
        lock.lock();
        bool success = lock.try_lock();
        MI_CHECK( !success);
        lock.unlock();
    }
}
#endif

MI_TEST_AUTO_FUNCTION( test_lock_block )
{
    {
        // lock() on unlocked lock
        Lock lock;
        Lock::Block block( &lock);
    }

#if 0 // causes dead lock / aborts the process
    {
        // lock() on locked lock
        Lock lock;
        Lock::Block block1( &lock);
        Lock::Block block2( &lock);
    }
#endif

    {
        // try_lock() on unlocked lock
        Lock lock;
        Lock::Block block;
        bool success = block.try_set( &lock);
        MI_CHECK( success);
    }

    {
        // try_lock() on locked lock
        Lock lock;
        Lock::Block block1( &lock);
        Lock::Block block2;
        bool success = block2.try_set( &lock);
        MI_CHECK( !success);
    }
}

#if 0 // methods on Recursive_lock are not public
MI_TEST_AUTO_FUNCTION( test_recursive_lock )
{
    {
        // lock() on unlocked lock
        Recursive_lock lock;
        lock.lock();
        lock.unlock();
    }

    {
        // lock() on locked lock
        Recursive_lock lock;
        lock.lock();
        lock.lock();
        lock.unlock();
        lock.unlock();
    }

    {
        // try_lock() on unlocked lock
        Recursive_lock lock;
        bool success = lock.try_lock();
        MI_CHECK( success);
        lock.unlock();
    }

    {
        // try_lock() on locked lock
        Recursive_lock lock;
        lock.lock();
        bool success = lock.try_lock();
        MI_CHECK( success);
        lock.unlock();
        lock.unlock();
    }
}
#endif

MI_TEST_AUTO_FUNCTION( test_recursive_lock_block )
{
    {
        // lock() on unlocked lock
        Recursive_lock lock;
        Recursive_lock::Block block( &lock);
    }

    {
        // lock() on locked lock
        Recursive_lock lock;
        Recursive_lock::Block block1( &lock);
        Recursive_lock::Block block2( &lock);
    }

    {
        // try_lock() on unlocked lock
        Recursive_lock lock;
        Recursive_lock::Block block;
        bool success = block.try_set( &lock);
        MI_CHECK( success);
    }

    {
        // try_lock() on locked lock
        Recursive_lock lock;
        Recursive_lock::Block block1( &lock);
        Recursive_lock::Block block2;
        bool success = block2.try_set( &lock);
        MI_CHECK( success);
    }
}
