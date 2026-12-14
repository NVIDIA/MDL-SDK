#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-data-thread_pool)

# collect sources
set(PROJECT_HEADERS
    i_thread_pool_ijob.h
    i_thread_pool_thread_pool.h
    thread_pool_jobs.h
    thread_pool_worker_thread.h
    )

set(PROJECT_SOURCES
    thread_pool_thread_pool.cpp
    thread_pool_worker_thread.cpp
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
