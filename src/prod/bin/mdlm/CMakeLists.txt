#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting example
set(PROJECT_NAME prod-bin-mdlm)

# collect sources
set(PROJECT_HEADERS
    "application.h"
    "archive.h"
    "command.h"
    "errors.h"
    "logger.h"
    "options.h"
    "search_path.h"
    "util.h"
    "version_helper.h"
    )

set(PROJECT_SOURCES
    "application.cpp"
    "archive.cpp"
    "command.cpp"
    "errors.cpp"
    "logger.cpp"
    "main.cpp"
    "options.cpp"
    "search_path.cpp"
    "util.cpp"
    "version_helper.cpp"

    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "mdlm"
    EMBED_RC "../../../base/system/main/mdl_core_sdk.rc"
    SOURCES ${PROJECT_SOURCES}
)

# add include directory for utils/loading.cpp explicitly to avoid a dependency on the entire
# mdl_sdk::shared target
target_include_directories(
    ${PROJECT_NAME}
    PRIVATE ${MDL_EXAMPLES_FOLDER}/mdl_sdk/shared
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA}
        ${LINKER_END_GROUP}
        mdl::mdl_sdk
        boost
    )

# creates a user settings file to setup the debugger (visual studio only, otherwise this is a no-op)
target_create_vs_user_settings(TARGET ${PROJECT_NAME})

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )
