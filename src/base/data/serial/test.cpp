/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief Test serialization.

#include "pch.h"


#define MI_TEST_AUTO_SUITE_NAME "base/data/serial Test Suite"

#include <base/system/test/i_test_auto_driver.h>

#include "test_serializable.h"
#include "test_function.h"

using namespace MI;

MI_TEST_AUTO_FUNCTION( test_verify_serializer_module )
{
    Deserialization_manager_holder deserialization_manager_holder;

    {
        deserialization_manager_holder.get()->register_class(
            ID_TEST_TYPE_0_CLASS_ID, test_type_0_factory);
        deserialization_manager_holder.get()->register_class(
            ID_TEST_TYPE_1_CLASS_ID, test_type_1_factory);

        test_buffer_serializer();
    }
}

Deserialization_manager_holder::Deserialization_manager_holder()
{
    m_log_module.set();
    m_deserialization_manager = SERIAL::Deserialization_manager::create();
    g_deserialization_manager = m_deserialization_manager;
}

Deserialization_manager_holder::~Deserialization_manager_holder()
{
    g_deserialization_manager = nullptr;
    SERIAL::Deserialization_manager::release(m_deserialization_manager);
    m_log_module.reset();
}

MI::SERIAL::Deserialization_manager* g_deserialization_manager;

