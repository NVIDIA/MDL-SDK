#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-hal-disk)

# collect sources
set(PROJECT_HEADERS
    "disk_file_reader_writer_impl.h"
    "disk_memory_reader_writer_impl.h"
    "disk_stream_position_impl.h"
    "disk_utils.h"
    )

set(PROJECT_SOURCES
    "disk_file_reader_writer_impl.cpp"
    "disk_memory_reader_writer_impl.cpp"
    "disk_utils.cpp"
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
