#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-hal-thread)

# collect sources
set(PROJECT_HEADERS
    "i_thread_attr.h"
    "i_thread_block.h"
    "i_thread_condition.h"
    "i_thread_lock.h"
    "i_thread_thread.h"
    )

set(PROJECT_SOURCES
    "thread_thread.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
    )

# add unit tests
add_unit_tests(POST)
