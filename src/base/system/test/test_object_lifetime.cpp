/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>
#include <fstream>

class Test_object_lifetime : public MI::TEST::Test_suite
{
public:
  Test_object_lifetime() : MI::TEST::Test_suite("")
  {
    ++_instances;
    add( MI_TEST_METHOD(Test_object_lifetime, verify_test_case_object_lifetime) );
  }

  ~Test_object_lifetime()
  {
    --_instances;
  }

  void verify_test_case_object_lifetime()
  {
    MI_REQUIRE_EQUAL(_instances, 1u);
  }

private:
  static unsigned int _instances;
};

unsigned int Test_object_lifetime::_instances = 0u;

MI_TEST_AUTO_CASE( new Test_object_lifetime );
MI_TEST_AUTO_CASE( new Test_object_lifetime );
MI_TEST_AUTO_CASE( new Test_object_lifetime );
MI_TEST_AUTO_CASE( new Test_object_lifetime );
MI_TEST_AUTO_CASE( new Test_object_lifetime );
