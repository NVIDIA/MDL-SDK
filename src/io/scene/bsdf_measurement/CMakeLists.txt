#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-scene-bsdf_measurement)

# collect sources
set(PROJECT_HEADERS
    "i_bsdf_measurement.h"
    )

set(PROJECT_SOURCES
    "bsdf_measurement.cpp"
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
