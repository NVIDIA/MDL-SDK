#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-system-version)

# collect sources
set(PROJECT_HEADERS
    "i_version.h"
    "version.h"
    )

set(PROJECT_SOURCES
    "version.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )

# additional definitions
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        "MI_PLATFORM=\"${MI_PLATFORM_NAME}\""
    )

