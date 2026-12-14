/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief regression test public/mi/base components
///
/// See \ref mi_base_uuid.
///

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>

#include <mi/base/uuid.h>

mi_static_assert(sizeof(mi::base::Uuid) == 16);

namespace mi { namespace base {
std::ostringstream& operator<<( std::ostringstream& out, const mi::base::Uuid& id) {
    out << "Uuid(" << id.m_id1 << ','
                   << id.m_id2 << ','
                   << id.m_id3 << ','
                   << id.m_id4 << ')';
    return out;
}
}}

using ID1 = mi::base::Uuid_t<858017199, 53553, 20265, 152, 207, 131, 225, 220, 124, 223, 224>;
using ID2 = mi::base::Uuid_t<2215977648U, 57199, 19844, 151, 162, 11, 221, 96, 151, 54, 155>;

mi::Uint32 uuid_switch_test( const mi::base::Uuid& id) {
    switch ( uuid_hash32( id)) {
    case ID1::hash32:
        return 1;
    case ID2::hash32:
        return 2;
    default:
        ;
    }
    return 0;
}

MI_TEST_AUTO_FUNCTION( test_uuid )
{
    mi::base::Uuid id1 = ID1();
    mi::base::Uuid id2 = ID2();

    MI_CHECK_EQUAL( id1, id1);
    MI_CHECK(  !(id1 == id2));
    MI_CHECK_NOT_EQUAL( id1, id2);
    MI_CHECK( ! (id1 != id1));
    MI_CHECK_LESS( id1, id2);
    MI_CHECK( ! (id2 < id1));
    MI_CHECK( ! (id1 < id1));
    MI_CHECK_GREATER( id2, id1);
    MI_CHECK( ! (id1 > id2));
    MI_CHECK( ! (id1 > id1));
    MI_CHECK_LESS_OR_EQUAL( id1, id2);
    MI_CHECK_LESS_OR_EQUAL( id1, id1);
    MI_CHECK( ! (id2 <= id1));
    MI_CHECK_GREATER_OR_EQUAL( id2, id1);
    MI_CHECK_GREATER_OR_EQUAL( id1, id1);
    MI_CHECK( ! (id1 >= id2));

    MI_CHECK_EQUAL( 1, uuid_switch_test(id1));
    MI_CHECK_EQUAL( 2, uuid_switch_test(id2));
}

