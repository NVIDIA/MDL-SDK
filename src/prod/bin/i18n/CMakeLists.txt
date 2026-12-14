#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-bin-i18n)

# collect sources
set(PROJECT_HEADERS
    "application.h"
    "command.h"
    "errors.h"
    "logger.h"
    "options.h"
    "search_path.h"
    "traversal.h"
    "util.h"
    "version_helper.h"
    "xliff.h"
    )

set(PROJECT_SOURCES
    "main.cpp"
    "application.cpp"
    "command.cpp"
    "errors.cpp"
    "logger.cpp"
    "options.cpp"
    "search_path.cpp"
    "traversal.cpp"
    "util.cpp"
    "version_helper.cpp"
    "xliff.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "i18n"
    EMBED_RC "../../../base/system/main/mdl_core_sdk.rc"
    SOURCES ${PROJECT_SOURCES}
)

# add include directory for utils/loading.cpp explicitly to avoid a dependency on the entire
# mdl_sdk::shared target
target_include_directories(
    ${PROJECT_NAME}
    PRIVATE ${MDL_EXAMPLES_FOLDER}/mdl_sdk/shared
    )
# add mdl and other dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA}
        ${LINKER_END_GROUP}
        mdl::mdl_sdk
        boost
    )

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )
