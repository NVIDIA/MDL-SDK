#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-system-main)

# add unit tests
create_unit_test(
    NAME
        test_main
    SOURCES
        ../test.cpp
        ../test_module_api.cpp
        ../test_module_impl_1.cpp
    HEADERS
        ../test_module_api.h
    DEPENDS
        ${PROJECT_NAME}
    )
create_unit_test(
    NAME
        test_impl1_only
    SOURCES
        ../test_impl1_only.cpp
        ../test_module_api.cpp
        ../test_module_impl_1.cpp
    HEADERS
        ../test_module_api.h
    DEPENDS
        ${PROJECT_NAME}
    )
