/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief regression test public/mi/base components
///
/// See \ref mi_base_iinterface
///

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>

#include <mi/base/atom.h>

using mi::Uint32;

MI_TEST_AUTO_FUNCTION( test_atom )
{
    mi::base::Atom32 a;
    mi::base::Atom32 a0(Uint32(0));
    mi::base::Atom32 a1(Uint32(1));
    mi::base::Atom32 a2(Uint32(2));

    MI_CHECK_EQUAL( Uint32(a),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(a0), Uint32(0));
    MI_CHECK_EQUAL( Uint32(a1), Uint32(1));
    MI_CHECK_EQUAL( Uint32(a2), Uint32(2));

    a = Uint32(1);
    MI_CHECK_EQUAL( Uint32(a),  Uint32(1));

    mi::base::Atom32 b(1);
    b = (a = a0);
    MI_CHECK_EQUAL( Uint32(a),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(b),  Uint32(0));

    b = ( a += 2);
    MI_CHECK_EQUAL( Uint32(a),  Uint32(2));
    MI_CHECK_EQUAL( Uint32(b),  Uint32(2));

    b = ( a -= 2);
    MI_CHECK_EQUAL( Uint32(a),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(b),  Uint32(0));

    MI_CHECK_EQUAL( Uint32(a++),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(a),  Uint32(1));

    MI_CHECK_EQUAL( Uint32(a--),  Uint32(1));
    MI_CHECK_EQUAL( Uint32(a),  Uint32(0));

    MI_CHECK_EQUAL( Uint32(++a),  Uint32(1));
    MI_CHECK_EQUAL( Uint32(a),  Uint32(1));

    MI_CHECK_EQUAL( Uint32(--a),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(a),  Uint32(0));

    MI_CHECK_EQUAL( Uint32(a.swap(42)),  Uint32(0));
    MI_CHECK_EQUAL( Uint32(a),  Uint32(42));
}

