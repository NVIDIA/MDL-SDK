#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-data-idata)

# collect sources
set(PROJECT_HEADERS
    "i_idata_factory.h"
    "i_idata_string_cache.h"
    "idata_array_impl.h"
    "idata_compound_impl.h"
    "idata_interfaces.h"
    "idata_map_impl.h"
    "idata_simple_impl.h"
    "idata_structure_impl.h"
    )

set(PROJECT_SOURCES
    "idata_array_impl.cpp"
    "idata_compound_impl.cpp"
    "idata_factory.cpp"
    "idata_map_impl.cpp"
    "idata_simple_impl.cpp"
    "idata_structure_impl.cpp"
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
