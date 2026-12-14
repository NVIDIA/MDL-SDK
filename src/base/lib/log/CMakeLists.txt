#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-lib-log)

# collect sources
set(PROJECT_HEADERS
    "i_log_assert.h"
    "i_log_friendly.h"
    "i_log_logger.h"
    "i_log_macros.h"
    "i_log_module.h"
    "i_log_stream.h"
    "i_log_target.h"
    "i_log_utilities.h"
    )

set(PROJECT_SOURCES
    "log_assertion_failure.cpp"
    "log_module_impl.cpp"
    "log_targets.cpp"
    "log_utilities.cpp"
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
