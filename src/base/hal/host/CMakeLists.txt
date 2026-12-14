#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-hal-host)

# collect sources
set(PROJECT_HEADERS
    "i_host.h"
    )

set(PROJECT_SOURCES
    "host.cpp"
    "host_module_reg.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )
