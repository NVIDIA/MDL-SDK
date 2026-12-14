/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

#include "pch.h"

#include <mi/base/assert.h>
#include <base/system/test/i_test_auto_case.h>
#include <base/lib/log/i_log_assert.h>
#include <base/lib/mem/i_mem_aligned.h>
#include <vector>

MI_TEST_AUTO_FUNCTION(test_alignment)
{
    using namespace MI;

    for (size_t a = sizeof(size_t); a <= 8*sizeof(size_t); a += sizeof(size_t))
    {
        std::vector<STLEXT::Shared_array<float> > v;

        for (size_t i = 0; i < 100; ++i)
        {
            const STLEXT::Shared_array<float> p(
                MEM::alloc_aligned_POD<float>(i, a));

            mi_static_assert(sizeof(float*) == sizeof(size_t));
            const size_t address = reinterpret_cast<size_t>(p.get());
            MI_CHECK(!(address % a));

            for (size_t j = 0; j < i; ++j)
                p[j] = float(j);

            v.push_back(p);
        }
    }
}

