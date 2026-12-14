/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief Test functions list

#ifndef BASE_DATA_SERIAL_TEST_FUNCTION_H
#define BASE_DATA_SERIAL_TEST_FUNCTION_H

#include <boost/core/noncopyable.hpp>

#include <base/system/main/access_module.h>
#include <base/lib/log/i_log_module.h>

namespace MI::SERIAL { class Deserialization_manager; }

class Deserialization_manager_holder : public boost::noncopyable
{
public:
    Deserialization_manager_holder();
    ~Deserialization_manager_holder();
    MI::SERIAL::Deserialization_manager* get() { return m_deserialization_manager; }
private:
    MI::SYSTEM::Access_module<MI::LOG::Log_module> m_log_module;
    MI::SERIAL::Deserialization_manager* m_deserialization_manager;
};

extern MI::SERIAL::Deserialization_manager* g_deserialization_manager;

// test_buffer_serializer.cpp
extern void test_buffer_serializer();

// test_file_serializer.cpp
extern void test_file_serializer();

#endif // #ifndef BASE_DATA_SERIAL_TEST_FUNCTION_H

