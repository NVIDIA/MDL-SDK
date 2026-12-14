#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-system-test)

# add dummy-source to create a dummy-lib
set(DUMMY_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/empty.cpp)
if(NOT EXISTS ${DUMMY_CPP})
    file(WRITE ${DUMMY_CPP} "")
endif()

# collect sources
set(PROJECT_HEADERS
    "i_test_auto_case.h"
    "i_test_auto_driver.h"
    "i_test_auto_suite.h"
    "i_test_case.h"
    "i_test_current_location.h"
    "i_test_driver.h"
    "i_test_environment.h"
    "i_test_pretty_print.h"
    "i_test_sigrtmin_handler.h"
    "i_test_suite.h"
    )

set(PROJECT_SOURCES
    ${DUMMY_CPP}
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )

# add unit tests
add_unit_tests(POST)
