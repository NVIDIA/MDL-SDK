#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-lib-mdl_core)

# The test loads libmdl_core dynamically at runtime (see load_mdl_compiler() in the test).
create_unit_test(
    NAME
        test_mdl_core_factory
    SOURCES
        ../test_mdl_core_factory.cpp
        ../test_mdl_core_utils.cpp
        ../test_mdl_core_utils.h
    DEPENDS
        boost
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
    RUNTIME_DEPENDS
        prod-lib-mdl_core
    LIBRARY_PATHS
        ${CMAKE_CURRENT_BINARY_DIR}/..
    )

create_unit_test(
    NAME
        test_mdl_core_color_space
    SOURCES
        ../test_mdl_core_color_space.cpp
    DEPENDS
        boost
    RUNTIME_DEPENDS
        prod-lib-mdl_core
    LIBRARY_PATHS
        ${CMAKE_CURRENT_BINARY_DIR}/..
    )
